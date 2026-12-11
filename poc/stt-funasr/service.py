"""Self-hosted speech-to-text service: D_new (Qwen3-ASR + context + phonetic
gate), with per-request personalisation.

    POST /transcribe  multipart: file, [hotwords], [history], ...
    GET  /health

Runs on this Mac (same host as the beta backend) and is called by the
miranote-api voice-to-text backend over loopback (TRANSCRIBE_ENGINE=funasr; the
engine name, env names and launchd label predate the switch to Qwen3-ASR and
are kept so the deployed contract does not change).

Method (ported, not re-derived; debug/stt-eval/loop2/RESULT.md, design in
debug/stt-eval/CLOSE_LOOP.md):

    1. h0: Qwen3-ASR-1.7B (arXiv 2601.21337), no context.
    2. Retrieval: up to RETRIEVAL_K of the request's hotwords (the user's
       profile) within phonetic distance RETRIEVAL_THRESHOLD of h0
       (retrieval.py; Fun-ASR RAG hotwords 2509.12508, 2411.06437).
    3. h1: Qwen3-ASR again with the context "<terms label> t1, t2...\n
       <history label> <last 300 chars of history>" in the system prompt.
    4. Gate (gate.py): take h1's span over h0 only for a replacement of 6
       tokens or fewer with phone distance <= 0.7 that keeps every negation,
       number and pronoun and is not a tone-only change.
    Clips shorter than 1.5 s skip steps 3-4 and keep h0. The result is D_new.
    5. Cleanup (disfluency.py): pure fillers dropped and immediate stutter
       repeats collapsed, by rule, returned as `clean`; `text` stays D_new.

The ASR model loads once at startup and stays warm.

Config (environment):
    STT_FUNASR_TOKEN     required; bearer token every /transcribe call must send
    STT_FUNASR_HOST      bind address, default 127.0.0.1 (loopback only)
    STT_FUNASR_PORT      default 8790
    STT_FUNASR_DEVICE    "auto" (default: MPS, falling back to CPU if MPS is
                         unavailable or fails to load/warm up), or "mps"/"cpu"
    STT_FUNASR_HOTWORDS_FILE  default hotwords.json next to this file: the
                         retrieval candidates when a request has no hotwords
    STT_FUNASR_MAX_HOTWORDS          cap on the shared default list, default 80
    STT_FUNASR_MAX_REQUEST_HOTWORDS  cap on a request's hotwords, default 500
    STT_FUNASR_RETRIEVAL_K           default 20 (loop2)
    STT_FUNASR_RETRIEVAL_THRESHOLD   default 0.3 (loop2)
    STT_FUNASR_MAX_BYTES upload ceiling, default 33554432
    STT_FUNASR_MAX_SECONDS  longest audio accepted, default 180 (413 above)
    STT_FUNASR_QUEUE_TIMEOUT  seconds a request waits for the model before
                         answering 503 {"error": "busy"}, default 20 (below
                         voice-to-text's STT_FUNASR_TIMEOUT of 25)
    FFMPEG_BIN           optional; default is the binary bundled by imageio-ffmpeg
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import hmac  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import wave  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Dict, List, Optional  # noqa: E402

import numpy as np  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer  # noqa: E402

from disfluency import clean  # noqa: E402
from gate import merge  # noqa: E402
from retrieval import retrieve  # noqa: E402

load_dotenv()

HERE = Path(__file__).resolve().parent
ASR_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
ENGINE_NAME = "qwen3-asr-1.7b+ctx"
MIN_CTX_DUR = 1.5   # loop2 step 5: shorter clips keep h0
GATE_THR = 0.7      # loop2 final config
GATE_MAXLEN = 6
HISTORY_CHARS = 300
TERMS_LABEL = "\u70ed\u8bcd\uff1a"     # "hotwords:", as in loop2 ctx_decode.py
HISTORY_LABEL = "\u4e0a\u6587\uff1a"   # "preceding text:"

TOKEN = os.getenv("STT_FUNASR_TOKEN", "")
HOST = os.getenv("STT_FUNASR_HOST", "127.0.0.1")
PORT = int(os.getenv("STT_FUNASR_PORT", "8790"))
DEVICE_PREFERENCE = os.getenv("STT_FUNASR_DEVICE", "auto")
HOTWORDS_FILE = Path(os.getenv("STT_FUNASR_HOTWORDS_FILE", str(HERE / "hotwords.json")))
MAX_BYTES = int(os.getenv("STT_FUNASR_MAX_BYTES", str(32 * 1024 * 1024)))
MAX_HOTWORDS = int(os.getenv("STT_FUNASR_MAX_HOTWORDS", "80"))
MAX_REQUEST_HOTWORDS = int(os.getenv("STT_FUNASR_MAX_REQUEST_HOTWORDS", "500"))
RETRIEVAL_K = int(os.getenv("STT_FUNASR_RETRIEVAL_K", "20"))
RETRIEVAL_THRESHOLD = float(os.getenv("STT_FUNASR_RETRIEVAL_THRESHOLD", "0.3"))
MAX_SECONDS = float(os.getenv("STT_FUNASR_MAX_SECONDS", "180"))
QUEUE_TIMEOUT = float(os.getenv("STT_FUNASR_QUEUE_TIMEOUT", "20"))
_bearer = HTTPBearer(auto_error=False)
_asr = None
_device = None
_model_lock = threading.Lock()   # one heavy job at a time
_default_hotwords: List[str] = []


class Busy(Exception):
    """The model stayed taken for QUEUE_TIMEOUT seconds."""


def load_default_hotwords(path: Path) -> List[str]:
    """Read the shared hotword list. A missing file means no defaults."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    return [w.strip() for w in data.get("hotwords", []) if w and w.strip()][:MAX_HOTWORDS]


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



def context_string(retrieved: List[str], history: str) -> str:
    """loop2 ctx_decode.py, variant "both"."""
    parts = []
    if retrieved:
        parts.append(TERMS_LABEL + ", ".join(retrieved))
    if history:
        parts.append(HISTORY_LABEL + history[-HISTORY_CHARS:])
    return "\n".join(parts)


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


def read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _load_asr(device: str):
    import torch
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(ASR_MODEL_ID, dtype=torch.bfloat16,
                                          device_map=device, max_new_tokens=512)
    model.transcribe(audio=(np.zeros(16000, dtype=np.float32), 16000), language=None)
    return model


def load_models():
    """Qwen3-ASR on MPS when available and working, CPU otherwise (logged)."""
    import torch

    if DEVICE_PREFERENCE != "auto":
        candidates = [DEVICE_PREFERENCE]
    elif torch.backends.mps.is_available():
        candidates = ["mps", "cpu"]
    else:
        candidates = ["cpu"]
    model, last_error = None, None
    for device in candidates:
        try:
            model = _load_asr(device)
            print(f"[stt] device selected: {device}")
            break
        except Exception as error:  # noqa: BLE001 -- try the next candidate
            last_error = error
            print(f"[stt] device {device} failed to load/warm up "
                  f"({type(error).__name__}: {error}); trying next")
    if model is None:
        raise RuntimeError(f"no usable device for {ASR_MODEL_ID}: {last_error}")
    return device, model


def run_asr(audio: np.ndarray, context: str) -> str:
    return _asr.transcribe(audio=(audio, 16000), context=context, language=None)[0].text


def _timed(latencies: Dict[str, float], key: str, fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    latencies[key] = round(time.perf_counter() - t0, 3)
    return out


def transcribe_pipeline(audio: np.ndarray, duration: float, request_hotwords: List[str],
                        use_default_hotwords: bool, history: str) -> Dict[str, object]:
    """Run the method above under `_model_lock` (one heavy job at a time).

    Raises Busy when the lock is not free within QUEUE_TIMEOUT: by then the
    caller is about to give up and fall back, so the decode would be wasted.
    """
    latencies: Dict[str, float] = {}
    candidates = request_hotwords or (_default_hotwords if use_default_hotwords else [])
    if not _model_lock.acquire(timeout=QUEUE_TIMEOUT):
        raise Busy()
    try:
        h0 = _timed(latencies, "h0", run_asr, audio, "")
        retrieved = [t for t, _ in _timed(latencies, "retrieval", retrieve, h0, candidates,
                                          RETRIEVAL_K, RETRIEVAL_THRESHOLD)]
        h1, text = "", h0
        if duration >= MIN_CTX_DUR:
            ctx = context_string(retrieved, history)
            # An empty context is the h0 call again; skip the identical decode.
            h1 = _timed(latencies, "h1", run_asr, audio, ctx) if ctx else h0
            text, _ = _timed(latencies, "gate", merge, h0, h1, GATE_THR, GATE_MAXLEN)
    finally:
        _model_lock.release()
    return {"text": text, "clean": clean(text, candidates), "retrieved_terms": retrieved,
            "latencies": latencies, "h0": h0, "h1": h1}


def rss_mb(pid: Optional[int]) -> Optional[float]:
    """Current resident set size of a process, in MB (None if not running)."""
    if pid is None:
        return None
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return round(int(out.stdout.strip()) / 1024, 1) if out.stdout.strip() else None


NLTK_SETUP = ("python3 -m nltk.downloader cmudict averaged_perceptron_tagger "
              "averaged_perceptron_tagger_eng")


def check_phonetics() -> None:
    """Run retrieval (g2p_en and its NLTK data, pypinyin) once, before the
    model loads, so missing data stops startup with a clear message.

    g2p_en's import-time download fetches cmudict and the old
    averaged_perceptron_tagger, but nltk >= 3.9 reads
    averaged_perceptron_tagger_eng. Without it every request raised
    LookupError in retrieval and answered 500, and voice-to-text quietly
    answered from Whisper while /health said ok.
    """
    try:
        retrieve("MiraNote \u7b14\u8bb0", ["MiraNote"], 1, 1.0)
    except LookupError as error:
        lines = [line.strip() for line in str(error).splitlines() if "Resource" in line]
        raise RuntimeError(
            f"NLTK data for phonetic matching is missing ({(lines or [''])[0][:120]}). "
            f"Run `.venv/bin/{NLTK_SETUP}` in this directory; see README.md Setup."
        ) from error


def require_token(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
    supplied = creds.credentials if creds else ""
    if not TOKEN or not hmac.compare_digest(supplied.encode(), TOKEN.encode()):
        raise HTTPException(status_code=401, detail="invalid_token",
                            headers={"WWW-Authenticate": "Bearer"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _asr, _device, _default_hotwords
    if not TOKEN:
        raise RuntimeError("STT_FUNASR_TOKEN is not set; refusing to start unauthenticated.")
    check_phonetics()   # seconds, so before the model's minute-long load
    _default_hotwords = load_default_hotwords(HOTWORDS_FILE)
    _device, _asr = load_models()
    print(f"[stt] ready: {ASR_MODEL_ID} on {_device}, {len(_default_hotwords)} default "
          f"hotwords, RSS {rss_mb(os.getpid())} MB")
    yield


app = FastAPI(title="MiraNote STT", version="0.3.0", lifespan=lifespan)


@app.get("/health")
def health():
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {"status": "ok" if _asr is not None else "loading",
            "engine": ENGINE_NAME, "device": _device,
            "rss_mb": rss_mb(os.getpid()), "peak_rss_mb": round(peak_mb, 1)}


@app.post("/transcribe", dependencies=[Depends(require_token)])
def transcribe(
    file: UploadFile = File(...),
    hotwords: Optional[List[str]] = Form(None),
    use_default_hotwords: bool = Form(True),
    history: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    debug: bool = Form(False),
):
    """Transcribe one recording.

    `hotwords`: the caller's per-user lexicon (a word, a comma/newline list,
    or a JSON array; may repeat), up to STT_FUNASR_MAX_REQUEST_HOTWORDS terms.
    Retrieval picks the terms relevant to this clip. Without it the shared
    default list is the candidate set, unless use_default_hotwords=false.
    `history`: the text before this recording on the page; the last 300
    characters are used.
    Hotwords and history are used for this request only and never logged.
    `language` is accepted for compatibility and ignored: D_new was measured
    with Qwen3-ASR's own language detection.
    `debug=true` adds the retrieved terms and both decodes (h0, h1) --
    for the eval harness, never set by the production API client.
    """
    del language
    started = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="audio_too_large")
    if len(data) < 256:
        raise HTTPException(status_code=422, detail="audio_too_small")

    suffix = os.path.splitext(file.filename or "")[1][:8] or ".bin"
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in" + suffix)
        wav = os.path.join(tmp, "audio.wav")
        with open(src, "wb") as handle:
            handle.write(data)
        try:
            to_wav16k(src, wav)
        except ValueError:
            raise HTTPException(status_code=422, detail="undecodable_audio")
        audio = read_wav(wav)
    duration = len(audio) / 16000.0
    if duration > MAX_SECONDS:
        # The model caps its output per chunk, so a long dictation would come
        # back cut off with no signal; refuse it before the decode instead.
        raise HTTPException(status_code=413, detail="audio_too_long")
    try:
        result = transcribe_pipeline(audio, duration, parse_hotwords(hotwords),
                                     use_default_hotwords, (history or "")[-HISTORY_CHARS:])
    except Busy:
        return JSONResponse(status_code=503, content={"error": "busy"})
    except Exception as error:  # noqa: BLE001 -- log detail, return a code
        print(f"[stt] decode failed: {type(error).__name__}: {error}")
        raise HTTPException(status_code=500, detail="transcribe_failed")
    response = {
        "text": result["text"],
        "clean": result["clean"],
        "engine": ENGINE_NAME,
        "duration_s": round(duration, 2),
        "latency_s": round(time.perf_counter() - started, 3),
        "retrieved": len(result["retrieved_terms"]),
        "latencies": result["latencies"],
    }
    if debug:
        response["retrieved_terms"] = result["retrieved_terms"]
        response["h0"], response["h1"] = result["h0"], result["h1"]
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
