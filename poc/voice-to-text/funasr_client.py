"""Client for the self-hosted STT service (poc/stt-funasr, Qwen3-ASR-1.7B).

One of the engines behind /transcribe (TRANSCRIBE_ENGINE=funasr). The service
runs on this same Mac, reached over loopback, so unlike YanYi it can simply be
off. Every failure here is raised as FunAsrError and the caller falls back to
local Whisper; nothing in this module should ever reach the user as an error.

Wire contract (see poc/stt-funasr/service.py):

    POST <base_url>/transcribe
    Authorization: Bearer <token>
    multipart/form-data: file=<audio>, [hotwords=<word> ...], [history=<text>],
                         [language=<hint>]

    `hotwords` is the caller's per-user lexicon; the service runs retrieval
    over it and only this module's caller needs to know that -- this client
    just forwards whatever list it is given. `history` is the text already on
    the page before this recording (the service keeps its last 300 chars).

    200 -> {"text": str, "clean": str, "engine": str, "duration_s": float,
            "latency_s": float, "retrieved": int, "latencies": {...}}
    `text` is the transcript; `clean` is the same with fillers and stutter
    repeats removed by rule (passed through as `clean_text`).
    non-200 -> {"detail": "<machine readable code>"}, except
    503 -> {"error": "busy"} (the model stayed taken; see the service's
    STT_FUNASR_QUEUE_TIMEOUT). 413 also covers audio over its duration cap.

Stdlib only, like yanyi_client.py. The service decodes any container itself,
so the recording is sent as it arrived.

Every call names this client in User-Agent. Behind a Cloudflare tunnel
(beta-stt.miranote.app), urllib's default "Python-urllib/3.x" is answered
403 before the request reaches the service, so every call would fall back to
Whisper.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, Iterable, Optional


USER_AGENT = "MiraNote-voice-to-text/1.0"


class FunAsrError(Exception):
    """A call to the Fun-ASR service that did not return a transcript."""

    def __init__(self, detail: str, status: Optional[int] = None, code: Optional[str] = None):
        super().__init__(detail)
        self.detail = detail
        self.status = status
        self.code = code


def _multipart(fields: Iterable[tuple], filename: str, audio: bytes) -> tuple:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            .encode("utf-8")
        )
    safe_name = filename.replace('"', "").replace("\r", "").replace("\n", "")
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{safe_name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode("utf-8")
    )
    parts.append(audio)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def transcribe(
    audio_path: str,
    *,
    base_url: str,
    token: str,
    timeout: float = 25.0,
    hotwords: Optional[Iterable[str]] = None,
    language: Optional[str] = None,
    history: str = "",
) -> Dict[str, Any]:
    """POST one recording to the Fun-ASR service and return its JSON body."""
    with open(audio_path, "rb") as handle:
        audio = handle.read()
    fields = [("hotwords", w) for w in (hotwords or [])]
    if history:
        fields.append(("history", history))
    if language:
        fields.append(("language", language))
    body, content_type = _multipart(fields, os.path.basename(audio_path), audio)
    request = urllib.request.Request(
        base_url.rstrip("/") + "/transcribe",
        data=body,
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": content_type,
                 "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        code = None
        try:
            body = json.loads(error.read().decode("utf-8"))
            code = body.get("detail") or body.get("error")
        except Exception:  # noqa: BLE001 -- an unreadable body must not mask the status
            pass
        raise FunAsrError(f"Fun-ASR service answered HTTP {error.code} {code}",
                          status=error.code, code=code)
    except (TimeoutError, urllib.error.URLError, OSError) as error:
        # socket.timeout is a TimeoutError; URLError wraps refused/unreachable.
        reason = getattr(error, "reason", error)
        raise FunAsrError(f"Fun-ASR service unreachable: {reason}", code="network_error")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise FunAsrError("Fun-ASR service returned a body that is not JSON.",
                          code="malformed_response")
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise FunAsrError("Fun-ASR service returned no text.", code="malformed_response")
    return payload


def health(*, base_url: str, timeout: float = 5.0) -> bool:
    """True when the service answers /health with status ok."""
    request = urllib.request.Request(base_url.rstrip("/") + "/health", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8")).get("status") == "ok"
