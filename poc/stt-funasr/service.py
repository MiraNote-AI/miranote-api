"""Self-hosted Fun-ASR-Nano speech-to-text service with per-request personalisation.

    POST /transcribe  multipart: file, [hotwords], [use_default_hotwords], [language]
    GET  /health

Runs on this Mac (same host as the beta backend) and is called by the
miranote-api voice-to-text backend over loopback (TRANSCRIBE_ENGINE=funasr).
It does transcription only; the LLM correction pass stays in the caller.

Method (SOLUTION.md, debug/stt-eval/rep1_ctc_retrieval/RESULT_final.md -- ported,
not re-derived; see retrieval.py and hallucination_guard.py for the ported pieces):

    When the request carries hotwords (the caller's per-user lexicon, up to
    ~200 terms):
      1. Pass 1: Fun-ASR-Nano, no hotwords. Plus SenseVoice-Small, run on the
         same audio -- a second, non-autoregressive hypothesis source (the
         public Nano checkpoint ships without usable CTC weights, so this
         replaces the CTC branch the papers retrieve against).
      2. Retrieval: keep up to RETRIEVAL_K candidates from the request's
         hotwords whose phonetic distance (toneless pinyin / ARPAbet, see
         retrieval.py) to the union of pass 1's two hypotheses is at most
         RETRIEVAL_THRESHOLD.
      3. Pass 2: Fun-ASR-Nano again, hotwords = the retrieved terms only
         (never merged with the shared default list -- that would reintroduce
         the distractors retrieval exists to filter out). Greedy decoding,
         no repetition_penalty (ablated in RESULT_v4.md: it damages Chinese
         ASR), max_length bounded by audio duration.
      4. Fallback: if pass 2 fails the Whisper-style hallucination check
         (hallucination_guard.py), pass 1's text is returned instead.
    When the request carries no hotwords: one pass, Nano with the shared
    default list only -- unchanged from before this method existed.

Config (environment):
    STT_FUNASR_TOKEN     required; bearer token every /transcribe call must send
    STT_FUNASR_HOST      bind address, default 127.0.0.1. Only loopback is
                         accepted -- this service is local-only on this Mac.
    STT_FUNASR_PORT      default 8790
    STT_FUNASR_DEVICE    "auto" (default: MPS, falling back to CPU if MPS is
                         unavailable or fails to load/run), or an explicit
                         torch device string ("mps", "cpu").
    STT_FUNASR_HOTWORDS_FILE  default hotwords.json next to this file (the
                         shared default list, used only when a request has
                         no per-user hotwords)
    STT_FUNASR_MAX_HOTWORDS      cap on the shared default list, default 80
    STT_FUNASR_MAX_REQUEST_HOTWORDS  cap on a request's own hotwords before
                         retrieval, default 200 (matches the API's contract)
    STT_FUNASR_RETRIEVAL_K          default 20 (RESULT_final.md)
    STT_FUNASR_RETRIEVAL_THRESHOLD  default 0.3 (RESULT_final.md)
    STT_FUNASR_MAX_BYTES upload ceiling, default 33554432
    FFMPEG_BIN           optional; default is the binary bundled by imageio-ffmpeg
"""
from __future__ import annotations

import hmac
import json
import math
import os
import resource
import subprocess
import tempfile
import threading
import wave
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from hallucination_guard import check_hallucination
from retrieval import retrieve

load_dotenv()

HERE = Path(__file__).resolve().parent
NANO_MODEL_ID = "FunAudioLLM/Fun-ASR-Nano-2512"
SENSEVOICE_MODEL_ID = "FunAudioLLM/SenseVoiceSmall"
ENGINE_NAME = "funasr-nano-2512"
TOKENS_PER_SEC = 25  # AudioMarathon (arXiv:2510.07293), Qwen-family audio LLM rate
GEN_KWARGS = {"do_sample": False}

TOKEN = os.getenv("STT_FUNASR_TOKEN", "")
HOST = os.getenv("STT_FUNASR_HOST", "127.0.0.1")
PORT = int(os.getenv("STT_FUNASR_PORT", "8790"))
DEVICE_PREFERENCE = os.getenv("STT_FUNASR_DEVICE", "auto")
HOTWORDS_FILE = Path(os.getenv("STT_FUNASR_HOTWORDS_FILE", str(HERE / "hotwords.json")))
MAX_BYTES = int(os.getenv("STT_FUNASR_MAX_BYTES", str(32 * 1024 * 1024)))
# Shared default list, used only when a request has no per-user hotwords
# (the "no context" path, unchanged from before per-request retrieval).
MAX_HOTWORDS = int(os.getenv("STT_FUNASR_MAX_HOTWORDS", "80"))
# Defensive cap on a request's own hotwords before they become retrieval
# candidates; the API caps its lexicon at 200 (see user_context.py), this
# just refuses to do unbounded retrieval work for an unexpected caller.
MAX_REQUEST_HOTWORDS = int(os.getenv("STT_FUNASR_MAX_REQUEST_HOTWORDS", "200"))
# RESULT_final.md: K=20, threshold=0.3, tuned on ASCEND dev only.
RETRIEVAL_K = int(os.getenv("STT_FUNASR_RETRIEVAL_K", "20"))
RETRIEVAL_THRESHOLD = float(os.getenv("STT_FUNASR_RETRIEVAL_THRESHOLD", "0.3"))

_bearer = HTTPBearer(auto_error=False)
_nano = None
_sensevoice = None
_device = None
_model_lock = threading.Lock()   # one heavy job at a time
_default_hotwords: List[str] = []


def load_default_hotwords(path: Path) -> List[str]:
    """Read the shared hotword list. A missing file means no defaults."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    return [w.strip() for w in data.get("hotwords", []) if w and w.strip()]


def parse_hotwords(values: Optional[List[str]]) -> List[str]:
    """Flatten form values into a word list.

    Each value may be a word, a comma/newline separated list, or a JSON array.
    """
    out: List[str] = []
    for value in values or []:
        value = value.strip()
        if value.startswith("["):
            try:
                out.extend(str(x) for x in json.loads(value))
                continue
            except ValueError:
                pass
        out.extend(value.replace("\n", ",").split(","))
    return [w.strip() for w in out if w.strip()][:MAX_REQUEST_HOTWORDS]


def merge_hotwords(defaults: List[str], extra: List[str]) -> List[str]:
    """The caller's words first (they are the user's), then the shared
    defaults, case-insensitive de-duplication, capped at MAX_HOTWORDS."""
    seen, merged = set(), []
    for word in list(extra) + list(defaults):
        if len(merged) >= MAX_HOTWORDS:
            break
        key = word.lower()
        if key not in seen:
            seen.add(key)
            merged.append(word)
    return merged


def dur_bound(duration: Optional[float]) -> int:
    """max_length for the Nano decode, bounded by audio duration (RESULT_v4.md:
    ~25 tok/s for Qwen-family audio LLMs, AudioMarathon arXiv:2510.07293)."""
    return min(512, max(20, math.ceil((duration or 0) * TOKENS_PER_SEC) + 20))


def _ffmpeg() -> str:
    explicit = os.getenv("FFMPEG_BIN")
    if explicit:
        return explicit
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def to_wav16k(src: str, dst: str) -> None:
    """Decode any container (m4a from iOS, webm, mp3...) to 16 kHz mono wav."""
    proc = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", src,
         "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", dst],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise ValueError((proc.stderr or b"").decode("utf-8", "replace")[-300:])


def to_wav16k_silence(path: str, seconds: int = 1) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * seconds)


def _load_pair(device: str):
    """Load both models on `device`. Raises if either fails to load or the
    warm-up decode fails on it -- the caller decides whether to retry
    elsewhere."""
    from funasr import AutoModel
    nano = AutoModel(model=NANO_MODEL_ID, trust_remote_code=True, device=device,
                     disable_update=True, hub="hf")
    sensevoice = AutoModel(model=SENSEVOICE_MODEL_ID, hub="hf", device=device,
                           disable_update=True)
    with tempfile.TemporaryDirectory() as tmp:
        silence = os.path.join(tmp, "warm.wav")
        to_wav16k_silence(silence)
        nano.generate(input=[silence], cache={}, batch_size=1,
                      llm_kwargs=GEN_KWARGS, max_length=dur_bound(1.0))
        sensevoice.generate(input=silence, language="auto", use_itn=True, batch_size_s=60)
    return nano, sensevoice


def load_models() -> Tuple[str, object, object]:
    """Pick MPS when available and working, CPU otherwise; log the choice."""
    import torch

    if DEVICE_PREFERENCE != "auto":
        candidates = [DEVICE_PREFERENCE]
    elif torch.backends.mps.is_available():
        candidates = ["mps", "cpu"]
    else:
        candidates = ["cpu"]

    last_error: Optional[Exception] = None
    for device in candidates:
        try:
            nano, sensevoice = _load_pair(device)
            print(f"[stt] device selected: {device}")
            return device, nano, sensevoice
        except Exception as error:  # noqa: BLE001 -- try the next candidate
            last_error = error
            print(f"[stt] device {device} failed to load/warm up "
                  f"({type(error).__name__}: {error}); trying next")
    raise RuntimeError(f"no usable device for {NANO_MODEL_ID}: {last_error}")


def run_nano(wav_path: str, hotwords: Optional[List[str]], duration: Optional[float],
             language: Optional[str]) -> Tuple[str, float]:
    kwargs = {"input": [wav_path], "cache": {}, "batch_size": 1,
             "llm_kwargs": GEN_KWARGS, "max_length": dur_bound(duration)}
    if hotwords:
        kwargs["hotwords"] = hotwords
    if language:
        kwargs["language"] = language
    t0 = time.perf_counter()
    text = _nano.generate(**kwargs)[0]["text"]
    return text, time.perf_counter() - t0


def run_sensevoice(wav_path: str) -> Tuple[str, float]:
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    t0 = time.perf_counter()
    res = _sensevoice.generate(input=wav_path, language="auto", use_itn=True, batch_size_s=60)
    text = rich_transcription_postprocess(res[0]["text"])
    return text, time.perf_counter() - t0


def transcribe_pipeline(
    wav_path: str, duration: Optional[float], request_hotwords: List[str],
    use_default_hotwords: bool, language: Optional[str],
) -> Dict[str, object]:
    """Run the method above under `_model_lock` (one heavy job at a time) and
    return the fields /transcribe adds on top of text/engine/duration_s."""
    latencies: Dict[str, float] = {}
    with _model_lock:
        if not request_hotwords:
            words = _default_hotwords if use_default_hotwords else []
            text, latency = run_nano(wav_path, words, duration, language)
            latencies["pass1"] = round(latency, 3)
            return {"text": text, "latencies": latencies, "retrieved_terms": [],
                   "fallback": False}

        pass1_text, pass1_latency = run_nano(wav_path, None, duration, language)
        latencies["pass1"] = round(pass1_latency, 3)
        sv_text, sv_latency = run_sensevoice(wav_path)
        latencies["sensevoice"] = round(sv_latency, 3)

        hyp_text = f"{pass1_text or ''} {sv_text or ''}"
        retrieved = retrieve(hyp_text, request_hotwords, k=RETRIEVAL_K,
                             threshold=RETRIEVAL_THRESHOLD)
        top_k = [term for term, _ in retrieved]

        pass2_text, pass2_latency = run_nano(wav_path, top_k, duration, language)
        latencies["pass2"] = round(pass2_latency, 3)

        fell_back, reason, value = check_hallucination(pass1_text, pass2_text)
        if fell_back:
            print(f"[stt] hallucination fallback: {reason}={value:.2f}")
            return {"text": pass1_text, "latencies": latencies,
                   "retrieved_terms": top_k, "fallback": True}
        return {"text": pass2_text, "latencies": latencies,
               "retrieved_terms": top_k, "fallback": False}


def require_token(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
    supplied = creds.credentials if creds else ""
    if not TOKEN or not hmac.compare_digest(supplied.encode(), TOKEN.encode()):
        raise HTTPException(status_code=401, detail="invalid_token",
                            headers={"WWW-Authenticate": "Bearer"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _nano, _sensevoice, _device, _default_hotwords
    if not TOKEN:
        raise RuntimeError("STT_FUNASR_TOKEN is not set; refusing to start unauthenticated.")
    _default_hotwords = load_default_hotwords(HOTWORDS_FILE)
    _device, _nano, _sensevoice = load_models()
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"[stt] ready: {NANO_MODEL_ID} + {SENSEVOICE_MODEL_ID} on {_device}, "
          f"{len(_default_hotwords)} default hotwords, peak RSS {peak_mb:.0f} MB")
    yield


app = FastAPI(title="MiraNote Fun-ASR STT", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health():
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {"status": "ok" if _nano is not None else "loading",
            "engine": ENGINE_NAME, "device": _device, "peak_rss_mb": round(peak_mb, 1)}


@app.post("/transcribe", dependencies=[Depends(require_token)])
def transcribe(
    file: UploadFile = File(...),
    hotwords: Optional[List[str]] = Form(None),
    use_default_hotwords: bool = Form(True),
    language: Optional[str] = Form(None),
    debug: bool = Form(False),
):
    """Transcribe one recording.

    `hotwords` is the caller's per-user lexicon for this request (a word, a
    comma/newline list, or a JSON array; may repeat) -- up to
    STT_FUNASR_MAX_REQUEST_HOTWORDS terms. When present, retrieval picks the
    terms relevant to this clip (see the module docstring); when absent, the
    shared default list is used instead unless use_default_hotwords=false.
    The request's words are used for this decode only and never logged.
    `language` is a hint passed to the model (for example "zh" or "en");
    omit it for the code-switch default.
    `debug=true` adds `retrieved_terms` (the actual retrieved words, not just
    their count) to the response -- for the eval harness, never set by the
    production API client.
    """
    started = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="audio_too_large")
    if len(data) < 256:
        raise HTTPException(status_code=422, detail="audio_too_small")

    suffix = os.path.splitext(file.filename or "")[1][:8] or ".bin"
    request_hotwords = parse_hotwords(hotwords)
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in" + suffix)
        wav = os.path.join(tmp, "audio.wav")
        with open(src, "wb") as handle:
            handle.write(data)
        try:
            to_wav16k(src, wav)
        except ValueError:
            raise HTTPException(status_code=422, detail="undecodable_audio")
        with wave.open(wav, "rb") as w:
            duration = w.getnframes() / float(w.getframerate())
        try:
            result = transcribe_pipeline(wav, duration, request_hotwords,
                                         use_default_hotwords, (language or "").strip() or None)
        except Exception as error:  # noqa: BLE001 -- log detail, return a code
            print(f"[stt] decode failed: {type(error).__name__}: {error}")
            raise HTTPException(status_code=500, detail="transcribe_failed")
    response = {
        "text": result["text"],
        "engine": ENGINE_NAME,
        "duration_s": round(duration, 2),
        "latency_s": round(time.perf_counter() - started, 3),
        "retrieved": len(result["retrieved_terms"]),
        "fallback": result["fallback"],
        "latencies": result["latencies"],
    }
    if debug:
        response["retrieved_terms"] = result["retrieved_terms"]
    return response


def main() -> None:
    import ipaddress
    import uvicorn
    try:
        is_loopback = ipaddress.ip_address(HOST).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise SystemExit(
            f"Refusing to bind {HOST!r}: this service is loopback-only on this Mac. "
            "Set STT_FUNASR_HOST to 127.0.0.1 (or leave it unset)."
        )
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
