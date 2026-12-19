"""Per-request user context: parsing limits, and where it reaches."""
from __future__ import annotations
import io
import json
import logging

import pytest
from fastapi.testclient import TestClient

import correction
import user_context as uc
from tests.conftest import load_voice_main

SECRET = "Zorblax-Quuxington"   # stands in for a private name in the context


def _files():
    return {"file": ("clip.m4a", io.BytesIO(b"\x00\x01" * 2048), "audio/m4a")}


def _ctx(**kw):
    return json.dumps(kw)


# ---- parsing ----

def test_absent_or_blank_context_is_empty():
    assert not uc.parse_context(None)
    assert not uc.parse_context("  ")
    assert uc.parse_context(None).whisper_prompt() == ""


def test_hotword_count_and_length_limits_truncate_silently():
    words = [f"w{i}" for i in range(600)]
    words.insert(0, "x" * 41)        # too long: dropped, not an error
    words.insert(1, "   ")           # empty: dropped
    got = uc.parse_context(_ctx(hotwords=words))
    assert len(got.hotwords) == uc.MAX_HOTWORDS
    assert got.hotwords[0] == "w0"   # order kept: first items win
    assert "x" * 41 not in got.hotwords


def test_forty_chars_is_allowed():
    assert uc.parse_context(_ctx(hotwords=["y" * 40])).hotwords == ["y" * 40]


def test_correction_limits():
    pairs = [{"from": f"a{i}", "to": f"b{i}"} for i in range(150)]
    pairs.insert(0, {"from": "", "to": "x"})
    pairs.insert(1, {"from": "k" * 41, "to": "x"})
    pairs.insert(2, {"from": "same", "to": "same"})
    got = uc.parse_context(_ctx(corrections=pairs))
    assert len(got.corrections) == uc.MAX_CORRECTIONS
    assert got.corrections[0] == ("a0", "b0")


def test_total_size_is_cut_to_16kb_by_order():
    # 200 x 40 two-byte chars is far over 16 KB once encoded.
    words = [(chr(233) * 37) + str(i % 10) + chr(97 + i % 26) for i in range(200)]
    got = uc.parse_context(_ctx(hotwords=words))
    assert 0 < len(got.hotwords) < 200
    assert got.hotwords == words[:len(got.hotwords)]
    assert uc._size(got.hotwords, got.corrections) <= uc.MAX_FIELD_BYTES


@pytest.mark.parametrize("raw", [
    "not json", "[1, 2]", '"str"', '{"hotwords": "abc"}', '{"corrections": {"a": 1}}',
    '{"history": ["a"]}',
])
def test_malformed_context_raises(raw):
    with pytest.raises(uc.ContextError):
        uc.parse_context(raw)


def test_history_keeps_the_last_300_chars():
    got = uc.parse_context(_ctx(history="  " + "a" * 100 + "b" * 300 + " "))
    assert got.history == "b" * 300
    assert uc.parse_context(_ctx(history="short")).history == "short"
    assert uc.parse_context(_ctx(history="x"))           # history alone is context
    assert uc.parse_context(_ctx(hotwords=["A"])).history == ""


def test_whisper_prompt_is_short_and_deduped():
    got = uc.parse_context(_ctx(hotwords=[f"term{i}" for i in range(150)] + ["Term1"]))
    prompt = got.whisper_prompt()
    assert prompt.startswith("term0, term1")
    assert len(prompt) <= uc.WHISPER_PROMPT_MAX_CHARS
    assert prompt.count("term1,") <= 1


def test_dedupe_is_exact_and_keeps_case_variants():
    got = uc.parse_context(_ctx(hotwords=["sticker", "Sticker", "sticker"]))
    assert got.hotwords == ["sticker", "Sticker"]


def test_build_messages_is_the_original_prompt_only():
    # Measured harmful (debug/stt-eval/ctx_eval/CORRECTION.md): the context
    # block was removed from the correction prompt, so build_messages takes
    # no context_block argument any more.
    assert correction.build_messages("raw") == [
        {"role": "user", "content": correction.CORRECTION_PROMPT + "\n\n" + "raw"}]


# ---- through the endpoint ----

class _RecordingWhisper:
    def __init__(self):
        self.calls = []

    def transcribe(self, path, **kwargs):
        self.calls.append(kwargs)
        return {"text": "hello world", "language": "en",
                "segments": [{"start": 0.0, "end": 1.0, "text": "hello world"}]}


@pytest.fixture
def app(stub_emotion, monkeypatch):
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "whisper")
    monkeypatch.setenv("WHISPER_CONTEXT_PROMPT", "")   # pinned: the default, not a .env
    main = load_voice_main()
    whisper = _RecordingWhisper()
    monkeypatch.setattr(main, "get_whisper_model", lambda: whisper)
    monkeypatch.setattr(main, "analyze_emotion", stub_emotion, raising=False)
    seen = []

    async def fake_correct(text):
        seen.append(text)
        return "fixed", "ok"

    monkeypatch.setattr(main, "correct_with_ai", fake_correct)
    client = TestClient(main.app, headers={"Authorization": "Bearer test-token"})
    return client, main, whisper, seen


def _post(client, ctx=None, **params):
    data = {} if ctx is None else {"context": ctx}
    return client.post("/transcribe", files=_files(), data=data,
                       params={"with_emotion": "false", **params})


def test_absent_context_behaves_as_before(app):
    client, _, whisper, seen = app
    r = _post(client)
    assert r.status_code == 200, r.text
    assert "initial_prompt" not in whisper.calls[0]
    assert seen == ["hello world"]


def test_malformed_context_is_400_with_a_clear_message(app):
    client, _, whisper, _ = app
    r = _post(client, "{nope")
    assert r.status_code == 400
    assert "context" in r.json()["detail"].lower()
    assert whisper.calls == []


def test_context_skips_whisper_prompt_by_default(app):
    client, _, whisper, _ = app
    assert _post(client, _ctx(hotwords=[SECRET])).status_code == 200
    assert "initial_prompt" not in whisper.calls[0]


def test_context_reaches_whisper_prompt_but_not_correction(app, monkeypatch):
    # Measured harmful (debug/stt-eval/ctx_eval/CORRECTION.md): the context
    # block was removed from the correction prompt. Whisper still gets it
    # when WHISPER_CONTEXT_PROMPT is on.
    client, main, whisper, seen = app
    monkeypatch.setattr(main, "WHISPER_CONTEXT_PROMPT", True)
    ctx = _ctx(hotwords=[SECRET], corrections=[{"from": "TJ", "to": "Trader Joe's"}])
    assert _post(client, ctx).status_code == 200
    assert SECRET in whisper.calls[0]["initial_prompt"]
    assert "Trader Joe's" in whisper.calls[0]["initial_prompt"]
    assert SECRET not in seen[0]


def test_lang_auto_also_gets_the_prompt(app, monkeypatch):
    client, main, whisper, _ = app
    monkeypatch.setattr(main, "WHISPER_CONTEXT_PROMPT", True)
    _post(client, _ctx(hotwords=[SECRET]), lang="auto")
    assert len(whisper.calls) == 2
    assert all(SECRET in c["initial_prompt"] for c in whisper.calls)


def test_context_never_reaches_the_logs(app, capsys, caplog):
    client, _, _, _ = app
    caplog.set_level(logging.DEBUG)
    ctx = _ctx(hotwords=[SECRET], corrections=[{"from": "Frobnitz", "to": "Gadgetron"}],
               history="Wibblethorpe")
    assert _post(client, ctx).status_code == 200
    # also on the failure path
    assert _post(client, ctx + "garbage").status_code == 400
    out = capsys.readouterr()
    text = out.out + out.err + caplog.text
    for secret in (SECRET, "Frobnitz", "Gadgetron", "Wibblethorpe"):
        assert secret not in text
    assert "hotwords=1 corrections=1 history_chars=12" in text


@pytest.mark.parametrize("prompt_flag", ["1", ""])
def test_funasr_gets_user_hotwords_and_fallback_gets_the_prompt(stub_emotion, monkeypatch,
                                                                prompt_flag):
    monkeypatch.setenv("WHISPER_CONTEXT_PROMPT", prompt_flag)
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "funasr")
    monkeypatch.setenv("STT_FUNASR_URL", "http://pc.example:8790")
    monkeypatch.setenv("STT_FUNASR_TOKEN", "pc-token")
    main = load_voice_main()
    whisper = _RecordingWhisper()
    monkeypatch.setattr(main, "get_whisper_model", lambda: whisper)
    monkeypatch.setattr(main, "analyze_emotion", stub_emotion, raising=False)
    calls = []

    def funasr(path, **kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise RuntimeError("pc down")
        return {"text": "from pc"}

    monkeypatch.setattr(main, "funasr_transcribe", funasr)
    client = TestClient(main.app, headers={"Authorization": "Bearer test-token"})
    ctx = _ctx(hotwords=["Alpha", "Alpha", "Beta"], corrections=[{"from": "x", "to": "Gamma"}],
               history="page so far")

    r = _post(client, ctx, correct="false")
    assert r.json()["engine"] == "funasr"
    assert calls[0]["hotwords"] == ["Gamma", "Alpha", "Beta"]   # correction target first, deduped
    assert calls[0]["history"] == "page so far"

    r = _post(client, ctx, correct="false")                      # PC down -> Whisper
    assert r.json()["fallback_from"] == "funasr"
    if prompt_flag:
        assert "Alpha" in whisper.calls[-1]["initial_prompt"]
    else:
        assert "initial_prompt" not in whisper.calls[-1]


# ---- ordering and caps for what biases the PC ----

def test_asr_hotwords_order_is_corrections_then_lexicon_then_capped():
    ctx = uc.parse_context(_ctx(
        hotwords=["L1", "L2", "L1", "L3"],
        corrections=[{"from": "a", "to": "C1"}, {"from": "b", "to": "L2"}]))
    assert ctx.asr_hotwords() == ["C1", "L2", "L1", "L3"]
    assert ctx.asr_hotwords(3) == ["C1", "L2", "L1"]
    assert ctx.asr_hotwords(0) == []


def test_full_lexicon_reaches_funasr_and_correction_is_not_called(stub_emotion, monkeypatch):
    # Retrieval now runs service-side, so the backend sends the caller's full
    # lexicon (up to user_context.MAX_HOTWORDS) rather than only its head.
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "funasr")
    monkeypatch.setenv("STT_FUNASR_URL", "http://pc.example:8790")
    monkeypatch.setenv("STT_FUNASR_TOKEN", "pc-token")
    main = load_voice_main()
    monkeypatch.setattr(main, "analyze_emotion", stub_emotion, raising=False)
    sent, texts = [], []
    monkeypatch.setattr(main, "funasr_transcribe",
                        lambda path, **kw: sent.append(kw["hotwords"]) or {"text": "hi"})

    async def fake_correct(text):
        texts.append(text)
        return "fixed", "ok"

    monkeypatch.setattr(main, "correct_with_ai", fake_correct)
    client = TestClient(main.app, headers={"Authorization": "Bearer test-token"})
    lex = [f"lex{i}" for i in range(60)]
    ctx = _ctx(hotwords=lex, corrections=[{"from": "x", "to": "Fix1"}, {"from": "y", "to": "Fix2"}])
    assert _post(client, ctx).status_code == 200
    assert sent[0] == ["Fix1", "Fix2"] + lex
    assert texts == []          # the service text skips the correction pass entirely
