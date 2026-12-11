"""Pure-logic tests for service.py: form parsing, the context string and which
stages transcribe_pipeline runs for a clip. No model loading -- the ASR model is
faked. Equivalence of gate.merge with the eval code is checked against the eval
caches (debug/stt-eval/step2/equiv.py), not here."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import service as svc  # noqa: E402


class FakeASR:
    """h0 without context, h1 with it; records the contexts it was given."""

    def __init__(self, h0, h1):
        self.h0, self.h1, self.contexts = h0, h1, []

    def transcribe(self, audio, context="", language=None):
        self.contexts.append(context)
        text = self.h1 if context else self.h0
        return [type("R", (), {"text": text})()]


@pytest.fixture
def fake_asr(monkeypatch):
    def install(h0, h1):
        asr = FakeASR(h0, h1)
        monkeypatch.setattr(svc, "_asr", asr)
        return asr
    return install


def run(duration, hotwords=(), history="", use_default=True):
    audio = np.zeros(int(duration * 16000), dtype=np.float32)
    return svc.transcribe_pipeline(audio, duration, list(hotwords), use_default, history)


def test_parse_hotwords_accepts_word_csv_and_json():
    assert svc.parse_hotwords(["alpha"]) == ["alpha"]
    assert svc.parse_hotwords(["alpha, beta\ngamma"]) == ["alpha", "beta", "gamma"]
    assert svc.parse_hotwords(['["alpha", "beta"]']) == ["alpha", "beta"]
    assert svc.parse_hotwords(None) == []
    assert svc.parse_hotwords(["  ", ""]) == []


def test_parse_hotwords_caps_at_max_request_hotwords(monkeypatch):
    monkeypatch.setattr(svc, "MAX_REQUEST_HOTWORDS", 3)
    assert svc.parse_hotwords(["a,b,c,d,e"]) == ["a", "b", "c"]


def test_context_string_matches_loop2_layout():
    terms, hist = svc.TERMS_LABEL, svc.HISTORY_LABEL
    assert svc.context_string(["Gemini", "Notion"], "") == terms + "Gemini, Notion"
    assert svc.context_string([], "x" * 400) == hist + "x" * 300
    assert svc.context_string(["A"], "h") == terms + "A\n" + hist + "h"
    assert svc.context_string([], "") == ""


def test_short_clip_keeps_h0_and_skips_the_context_pass(fake_asr):
    asr = fake_asr("I opened notion today", "I opened Nocean today")
    out = run(1.0, hotwords=["Notion"], history="before")
    assert out["text"] == "I opened notion today"
    assert asr.contexts == [""]
    assert set(out["latencies"]) == {"h0", "retrieval"}


def test_context_pass_is_gated_into_the_answer(fake_asr):
    asr = fake_asr("I opened notion today", "I opened Nocean today")
    out = run(2.0, hotwords=["Notion", "Kubernetes"], history="x" * 400)
    assert out["retrieved_terms"] == ["Notion"]
    assert asr.contexts[1] == svc.context_string(["Notion"], "x" * 400)
    assert out["text"] == "I opened Nocean today"
    assert set(out["latencies"]) == {"h0", "retrieval", "h1", "gate"}


def test_gate_rejects_an_unheard_rewrite(fake_asr):
    fake_asr("I opened notion today", "we went to the beach together after lunch")
    assert run(2.0, hotwords=["Notion"])["text"] == "I opened notion today"


def test_history_alone_still_runs_the_context_pass(fake_asr):
    asr = fake_asr("hello there", "hello there")
    run(2.0, history="earlier", use_default=False)
    assert asr.contexts == ["", svc.context_string([], "earlier")]


def test_empty_context_skips_the_second_decode(fake_asr):
    asr = fake_asr("hello there", "unused")
    out = run(2.0, use_default=False)
    assert asr.contexts == [""] and out["text"] == "hello there"
    assert "h1" not in out["latencies"]


def test_default_hotwords_only_without_request_hotwords(fake_asr, monkeypatch):
    fake_asr("I opened notion today", "I opened notion today")
    monkeypatch.setattr(svc, "_default_hotwords", ["Notion"])
    assert run(2.0)["retrieved_terms"] == ["Notion"]
    assert run(2.0, use_default=False)["retrieved_terms"] == []
    assert run(2.0, hotwords=["Kubernetes"])["retrieved_terms"] == []


def test_text_stays_verbatim_and_clean_is_extra(fake_asr):
    fake_asr("um I I went home", "unused")
    out = run(1.0)
    assert out["text"] == "um I I went home"
    assert out["clean"] == "I went home"


def test_main_refuses_a_non_loopback_host(monkeypatch):
    monkeypatch.setattr(svc, "HOST", "0.0.0.0")
    with pytest.raises(SystemExit):
        svc.main()


async def _start_and_stop():
    async with svc.lifespan(svc.app):
        pass


def test_startup_fails_before_the_model_load_without_phonetic_data(monkeypatch):
    # nltk >= 3.9 reads averaged_perceptron_tagger_eng, which g2p_en's own
    # import-time download never fetches. Without a startup check, every
    # request raised LookupError in retrieval and answered 500, so
    # voice-to-text quietly fell back to Whisper while /health said ok.
    def missing(*args, **kwargs):
        raise LookupError("Resource 'averaged_perceptron_tagger_eng' not found.")

    monkeypatch.setattr(svc, "TOKEN", "t")
    monkeypatch.setattr(svc, "retrieve", missing)
    monkeypatch.setattr(svc, "load_models",
                        lambda: pytest.fail("the model loaded before the phonetic check"))
    with pytest.raises(RuntimeError, match="nltk.downloader"):
        asyncio.run(_start_and_stop())


def test_startup_checks_phonetics_then_loads_the_model(monkeypatch):
    calls = []
    monkeypatch.setattr(svc, "TOKEN", "t")
    monkeypatch.setattr(svc, "retrieve", lambda *a, **k: calls.append("phonetics") or [])
    monkeypatch.setattr(svc, "load_models", lambda: calls.append("model") or ("cpu", object()))
    asyncio.run(_start_and_stop())
    assert calls == ["phonetics", "model"]


@pytest.fixture
def post_audio(monkeypatch, fake_asr):
    """POST /transcribe with the decode to wav faked: `seconds` of silence."""
    from fastapi.testclient import TestClient

    fake_asr("hello there", "hello there")
    monkeypatch.setattr(svc, "TOKEN", "t")
    monkeypatch.setattr(svc, "to_wav16k", lambda src, dst: None)

    def post(seconds):
        monkeypatch.setattr(svc, "read_wav",
                            lambda path: np.zeros(int(seconds * 16000), dtype=np.float32))
        return TestClient(svc.app).post(
            "/transcribe", headers={"Authorization": "Bearer t"},
            files={"file": ("a.m4a", b"x" * 1024)}, data={"use_default_hotwords": "false"})
    return post


def test_a_busy_model_answers_503_after_the_queue_timeout(post_audio, monkeypatch):
    monkeypatch.setattr(svc, "QUEUE_TIMEOUT", 0.05)
    assert post_audio(2.0).status_code == 200
    svc._model_lock.acquire()
    try:
        r = post_audio(2.0)
    finally:
        svc._model_lock.release()
    assert r.status_code == 503 and r.json() == {"error": "busy"}


def test_audio_over_the_duration_cap_answers_413_without_a_decode(post_audio, monkeypatch):
    monkeypatch.setattr(svc, "MAX_SECONDS", 3.0)
    monkeypatch.setattr(svc, "transcribe_pipeline",
                        lambda *a, **k: pytest.fail("decoded audio over the cap"))
    r = post_audio(3.5)
    assert r.status_code == 413 and r.json() == {"detail": "audio_too_long"}
