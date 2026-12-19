"""TRANSCRIBE_ENGINE=funasr: /transcribe asks the self-hosted Fun-ASR service,
and falls back to local Whisper whenever that service cannot answer."""
from __future__ import annotations
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

import funasr_client
from tests.conftest import load_voice_main


def _files():
    return {"file": ("clip.m4a", io.BytesIO(b"\x00\x01" * 2048), "audio/m4a")}


class _FunAsrStub:
    def __init__(self, payload=None, error=None):
        self.payload = payload or {"text": "ni hao um from funasr", "clean": "ni hao from funasr",
                                   "engine": "qwen3-asr-1.7b+ctx"}
        self.error = error
        self.calls = []

    def __call__(self, audio_path, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.payload


@pytest.fixture
def funasr_app(stub_whisper, stub_emotion, monkeypatch):
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "funasr")
    monkeypatch.setenv("STT_FUNASR_URL", "http://pc.example:8790")
    monkeypatch.setenv("STT_FUNASR_TOKEN", "pc-token")

    main = load_voice_main()
    stub = _FunAsrStub()
    monkeypatch.setattr(main, "funasr_transcribe", stub)
    monkeypatch.setattr(main, "get_whisper_model", lambda: stub_whisper)
    monkeypatch.setattr(main, "analyze_emotion", stub_emotion, raising=False)

    async def fake_correct(text, context_block=""):
        return "corrected: " + text, "ok"

    monkeypatch.setattr(main, "correct_with_ai", fake_correct)
    client = TestClient(main.app, headers={"Authorization": "Bearer test-token"})
    return client, main, stub


def _post(client, **params):
    return client.post("/transcribe", files=_files(),
                       params={"with_emotion": "false", **params})


def test_funasr_text_is_returned_unchanged_with_clean(funasr_app):
    client, _, stub = funasr_app
    r = _post(client)          # correct defaults to true; the service text still skips it
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["engine"] == "funasr"
    assert body["fallback_from"] is None
    assert body["raw_text"] == "ni hao um from funasr"
    assert body["clean_text"] == "ni hao from funasr"
    assert body["corrected_text"] is None
    assert body["correction_status"] == "skipped"
    assert stub.calls[0]["base_url"] == "http://pc.example:8790"
    assert stub.calls[0]["token"] == "pc-token"


def test_correct_false_skips_the_correction_pass(funasr_app):
    client, _, _ = funasr_app
    body = _post(client, correct="false").json()
    assert body["corrected_text"] is None
    assert body["correction_status"] == "skipped"


@pytest.mark.parametrize("error", [
    funasr_client.FunAsrError("timed out", code="network_error"),
    funasr_client.FunAsrError("HTTP 401", status=401, code="invalid_token"),
    funasr_client.FunAsrError("HTTP 500", status=500, code="transcribe_failed"),
    RuntimeError("something unexpected"),
])
def test_any_failure_falls_back_to_whisper(funasr_app, error):
    client, _, stub = funasr_app
    stub.error = error
    r = _post(client, correct="false")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["engine"] == "whisper"
    assert body["fallback_from"] == "funasr"
    assert body["raw_text"] == "hello world"
    assert body["clean_text"] is None


def test_whisper_fallback_is_still_corrected(funasr_app):
    client, _, stub = funasr_app
    stub.error = RuntimeError("service down")
    body = _post(client).json()
    assert body["engine"] == "whisper"
    assert body["corrected_text"] == "corrected: hello world"


def test_funasr_needs_url_and_token(monkeypatch):
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "funasr")
    monkeypatch.delenv("STT_FUNASR_URL", raising=False)
    monkeypatch.delenv("STT_FUNASR_TOKEN", raising=False)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    with pytest.raises(ValueError, match="STT_FUNASR_URL"):
        load_voice_main()


# ---- the real client against a throwaway HTTP server (no PC involved) ----

class _Handler(BaseHTTPRequestHandler):
    mode = "ok"
    seen = {}

    def log_message(self, *a):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        type(self).seen = {"auth": self.headers.get("Authorization"), "body": body,
                           "agent": self.headers.get("User-Agent")}
        if self.mode == "slow":
            time.sleep(1.5)
        if self.mode == "401":
            self._send(401, {"detail": "invalid_token"})
        elif self.mode == "busy":
            self._send(503, {"error": "busy"})
        elif self.mode == "too_long":
            self._send(413, {"detail": "audio_too_long"})
        elif self.mode == "html":
            self._send(200, None)
        else:
            self._send(200, {"text": "hi there", "engine": "x", "duration_s": 1, "latency_s": 0.1})

    def do_GET(self):
        type(self).seen = {"agent": self.headers.get("User-Agent")}
        self._send(200, {"status": "ok"})

    def _send(self, status, obj):
        data = b"<html>oops</html>" if obj is None else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except OSError:
            pass


@pytest.fixture
def server(tmp_path):
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"abc" * 500)
    yield f"http://127.0.0.1:{httpd.server_port}", str(audio)
    _Handler.mode = "ok"
    httpd.shutdown()


def test_client_success_sends_bearer_and_multipart(server):
    url, audio = server
    out = funasr_client.transcribe(audio, base_url=url, token="tok", hotwords=["MiraNote"],
                                   history="earlier text")
    assert out["text"] == "hi there"
    assert _Handler.seen["auth"] == "Bearer tok"
    assert b'name="hotwords"' in _Handler.seen["body"] and b"MiraNote" in _Handler.seen["body"]
    assert b'name="history"\r\n\r\nearlier text\r\n' in _Handler.seen["body"]
    assert b'name="file"' in _Handler.seen["body"]


def test_client_names_itself_instead_of_python_urllib(server):
    # Cloudflare in front of the tunneled service answers 403 to urllib's
    # default "Python-urllib/3.x" User-Agent, so every call fell back to
    # Whisper. Both calls must send the client's own name.
    url, audio = server
    funasr_client.transcribe(audio, base_url=url, token="t")
    assert _Handler.seen["agent"] == funasr_client.USER_AGENT
    assert funasr_client.health(base_url=url) is True
    assert _Handler.seen["agent"] == funasr_client.USER_AGENT
    assert not funasr_client.USER_AGENT.lower().startswith("python")


def test_client_bad_token_raises(server):
    url, audio = server
    _Handler.mode = "401"
    with pytest.raises(funasr_client.FunAsrError) as info:
        funasr_client.transcribe(audio, base_url=url, token="bad")
    assert info.value.status == 401 and info.value.code == "invalid_token"


def test_client_timeout_raises(server):
    url, audio = server
    _Handler.mode = "slow"
    with pytest.raises(funasr_client.FunAsrError) as info:
        funasr_client.transcribe(audio, base_url=url, token="t", timeout=0.3)
    assert info.value.code == "network_error"


def test_client_refused_raises(tmp_path):
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"abc" * 500)
    with pytest.raises(funasr_client.FunAsrError):
        funasr_client.transcribe(str(audio), base_url="http://127.0.0.1:9", token="t", timeout=1)


def test_client_non_json_body_raises(server):
    url, audio = server
    _Handler.mode = "html"
    with pytest.raises(funasr_client.FunAsrError) as info:
        funasr_client.transcribe(audio, base_url=url, token="t")
    assert info.value.code == "malformed_response"


@pytest.mark.parametrize("mode, status, code", [
    ("busy", 503, "busy"),
    ("too_long", 413, "audio_too_long"),
])
def test_busy_and_too_long_fall_back_to_whisper(funasr_app, server, monkeypatch,
                                                mode, status, code):
    # The real client against a service answering busy / over the cap.
    client, main, _ = funasr_app
    url, audio = server
    _Handler.mode = mode
    with pytest.raises(funasr_client.FunAsrError) as info:
        funasr_client.transcribe(audio, base_url=url, token="t")
    assert (info.value.status, info.value.code) == (status, code)
    monkeypatch.setattr(main, "funasr_transcribe", funasr_client.transcribe)
    monkeypatch.setattr(main, "STT_FUNASR_URL", url)
    body = _post(client, correct="false").json()
    assert body["engine"] == "whisper" and body["fallback_from"] == "funasr"
    assert body["raw_text"] == "hello world"
