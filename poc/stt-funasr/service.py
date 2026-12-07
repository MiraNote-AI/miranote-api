"""Self-hosted Fun-ASR-Nano speech-to-text service.

    POST /transcribe  multipart: file, [hotwords], [use_default_hotwords], [language]
    GET  /health

Runs on a GPU host and is called by the miranote-api voice-to-text backend over
the tailnet (TRANSCRIBE_ENGINE=funasr). It does transcription only; the LLM
correction pass stays in the caller.

Config (environment):
    STT_FUNASR_TOKEN     required; bearer token every /transcribe call must send
    STT_FUNASR_HOST      bind address, default 100.90.84.34 (the Tailscale IP).
                         0.0.0.0 / :: are refused on purpose.
    STT_FUNASR_PORT      default 8790
    STT_FUNASR_DEVICE    default cuda:0
    STT_FUNASR_HOTWORDS_FILE  default hotwords.json next to this file
    STT_FUNASR_MAX_BYTES upload ceiling, default 33554432
    FFMPEG_BIN           optional; default is the binary bundled by imageio-ffmpeg
"""
from __future__ import annotations

import hmac
import json
import os
import subprocess
import tempfile
import threading
import wave
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

HERE = Path(__file__).resolve().parent
MODEL_ID = "FunAudioLLM/Fun-ASR-Nano-2512"
ENGINE_NAME = "funasr-nano-2512"

TOKEN = os.getenv("STT_FUNASR_TOKEN", "")
HOST = os.getenv("STT_FUNASR_HOST", "100.90.84.34")
PORT = int(os.getenv("STT_FUNASR_PORT", "8790"))
DEVICE = os.getenv("STT_FUNASR_DEVICE", "cuda:0")
HOTWORDS_FILE = Path(os.getenv("STT_FUNASR_HOTWORDS_FILE", str(HERE / "hotwords.json")))
MAX_BYTES = int(os.getenv("STT_FUNASR_MAX_BYTES", str(32 * 1024 * 1024)))
# Total hotwords per decode (user's + shared defaults). Every word is prompt
# tokens in front of the audio, so it is bounded. Measured on the RTX 4060 with
# 24 s clips: about 90 words decoded in 8 s, 80 in 3.0 s (same as defaults only).
# The backend sends at most 50 user words; the user's words come first and the
# defaults fill the room up to this cap.
MAX_HOTWORDS = int(os.getenv("STT_FUNASR_MAX_HOTWORDS", "80"))

_bearer = HTTPBearer(auto_error=False)
_model = None
_model_lock = threading.Lock()   # one GPU, one decode at a time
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
    return [w.strip() for w in out if w.strip()]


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


def load_model():
    from funasr import AutoModel
    return AutoModel(model=MODEL_ID, trust_remote_code=True, device=DEVICE,
                     disable_update=True, hub="hf")


def run_model(wav_path: str, hotwords: List[str], language: Optional[str]) -> str:
    kwargs = {"input": [wav_path], "cache": {}, "batch_size": 1}
    if hotwords:
        kwargs["hotwords"] = hotwords
    if language:
        kwargs["language"] = language
    with _model_lock:
        return _model.generate(**kwargs)[0]["text"]


def require_token(creds: Optional[HTTPAuthorizationCredentials] = Depends(_bearer)):
    supplied = creds.credentials if creds else ""
    if not TOKEN or not hmac.compare_digest(supplied.encode(), TOKEN.encode()):
        raise HTTPException(status_code=401, detail="invalid_token",
                            headers={"WWW-Authenticate": "Bearer"})


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _default_hotwords
    if not TOKEN:
        raise RuntimeError("STT_FUNASR_TOKEN is not set; refusing to start unauthenticated.")
    _default_hotwords = load_default_hotwords(HOTWORDS_FILE)
    _model = load_model()
    # Warm-up decode so the first real request does not pay CUDA init.
    with tempfile.TemporaryDirectory() as tmp:
        silence = os.path.join(tmp, "warm.wav")
        to_wav16k_silence(silence)
        try:
            run_model(silence, [], None)
        except Exception as error:  # noqa: BLE001 -- warm-up is best effort
            print(f"[stt] warm-up decode failed: {error}")
    print(f"[stt] ready: {MODEL_ID} on {DEVICE}, {len(_default_hotwords)} default hotwords")
    yield


def to_wav16k_silence(path: str, seconds: int = 1) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * seconds)


app = FastAPI(title="MiraNote Fun-ASR STT", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok" if _model is not None else "loading",
            "engine": ENGINE_NAME, "device": DEVICE}


@app.post("/transcribe", dependencies=[Depends(require_token)])
def transcribe(
    file: UploadFile = File(...),
    hotwords: Optional[List[str]] = Form(None),
    use_default_hotwords: bool = Form(True),
    language: Optional[str] = Form(None),
):
    """Transcribe one recording.

    `hotwords` may repeat, or hold a comma/newline list or a JSON array; they
    go ahead of the shared defaults unless use_default_hotwords=false.
    The request's words are used for this decode only and never logged.
    `language` is a hint passed to the model (for example "zh" or "en");
    omit it for the code-switch default.
    """
    started = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="audio_too_large")
    if len(data) < 256:
        raise HTTPException(status_code=422, detail="audio_too_small")

    suffix = os.path.splitext(file.filename or "")[1][:8] or ".bin"
    words = merge_hotwords(_default_hotwords if use_default_hotwords else [],
                           parse_hotwords(hotwords))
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
            text = run_model(wav, words, (language or "").strip() or None)
        except Exception as error:  # noqa: BLE001 -- log detail, return a code
            print(f"[stt] decode failed: {type(error).__name__}: {error}")
            raise HTTPException(status_code=500, detail="transcribe_failed")
    return {
        "text": text,
        "engine": ENGINE_NAME,
        "duration_s": round(duration, 2),
        "latency_s": round(time.perf_counter() - started, 3),
    }


def main() -> None:
    import uvicorn
    if HOST in ("0.0.0.0", "::", ""):
        raise SystemExit("Refusing to bind all interfaces; set STT_FUNASR_HOST to the tailnet IP.")
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")


if __name__ == "__main__":
    main()
