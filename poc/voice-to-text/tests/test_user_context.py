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
    assert uc.correction_block(uc.parse_context(None)) == ""


def test_hotword_count_and_length_limits_truncate_silently():
    words = [f"w{i}" for i in range(300)]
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
])
def test_malformed_context_raises(raw):
    with pytest.raises(uc.ContextError):
        uc.parse_context(raw)


def test_whisper_prompt_is_short_and_deduped():
    got = uc.parse_context(_ctx(hotwords=[f"term{i}" for i in range(150)] + ["Term1"]))
    prompt = got.whisper_prompt()
    assert prompt.startswith("term0, term1")
    assert len(prompt) <= uc.WHISPER_PROMPT_MAX_CHARS
    assert prompt.count("term1,") <= 1


def test_correction_block_has_vocabulary_pairs_and_the_guard_instruction():
    got = uc.parse_context(_ctx(hotwords=["MiraNote"],
                                corrections=[{"from": "TJ", "to": "Trader Joe's"}]))
    block = uc.correction_block(got)
    assert "Vocabulary: MiraNote" in block
    assert "- TJ -> Trader Joe's" in block
    assert "Do not rewrite" in block


def test_build_messages_unchanged_without_a_block():
    assert correction.build_messages("raw") == [
        {"role": "user", "content": correction.CORRECTION_PROMPT + "\n\n" + "raw"}]
    with_block = correction.build_messages("raw", "BLOCK")[0]["content"]
    assert with_block == correction.CORRECTION_PROMPT + "\n\nBLOCK\n\nraw"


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
    main = load_voice_main()
    whisper = _RecordingWhisper()
    monkeypatch.setattr(main, "get_whisper_model", lambda: whisper)
    monkeypatch.setattr(main, "analyze_emotion", stub_emotion, raising=False)
    seen = []

    async def fake_correct(text, context_block=""):
        seen.append(context_block)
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
    assert seen == [""]


def test_malformed_context_is_400_with_a_clear_message(app):
    client, _, whisper, _ = app
    r = _post(client, "{nope")
    assert r.status_code == 400
    assert "context" in r.json()["detail"].lower()
    assert whisper.calls == []


def test_context_reaches_whisper_prompt_and_correction_prompt(app):
    client, _, whisper, seen = app
    ctx = _ctx(hotwords=[SECRET], corrections=[{"from": "TJ", "to": "Trader Joe's"}])
    assert _post(client, ctx).status_code == 200
    assert SECRET in whisper.calls[0]["initial_prompt"]
    assert "Trader Joe's" in whisper.calls[0]["initial_prompt"]
    assert SECRET in seen[0] and "TJ -> Trader Joe's" in seen[0]


def test_lang_auto_also_gets_the_prompt(app):
    client, _, whisper, _ = app
    _post(client, _ctx(hotwords=[SECRET]), lang="auto")
    assert len(whisper.calls) == 2
    assert all(SECRET in c["initial_prompt"] for c in whisper.calls)


def test_context_never_reaches_the_logs(app, capsys, caplog):
    client, _, _, _ = app
    caplog.set_level(logging.DEBUG)
    ctx = _ctx(hotwords=[SECRET], corrections=[{"from": "Frobnitz", "to": "Gadgetron"}])
    assert _post(client, ctx).status_code == 200
    # also on the failure path
    assert _post(client, ctx + "garbage").status_code == 400
    out = capsys.readouterr()
    text = out.out + out.err + caplog.text
    for secret in (SECRET, "Frobnitz", "Gadgetron"):
        assert secret not in text
    assert "hotwords=1 corrections=1" in text


def test_funasr_gets_user_hotwords_and_fallback_gets_the_prompt(stub_emotion, monkeypatch):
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
    ctx = _ctx(hotwords=["Alpha", "alpha", "Beta"], corrections=[{"from": "x", "to": "Gamma"}])

    r = _post(client, ctx, correct="false")
    assert r.json()["engine"] == "funasr"
    assert calls[0]["hotwords"] == ["Gamma", "Alpha", "Beta"]   # correction target first, deduped

    r = _post(client, ctx, correct="false")                      # PC down -> Whisper
    assert r.json()["fallback_from"] == "funasr"
    assert "Alpha" in whisper.calls[-1]["initial_prompt"]


# ---- ordering and caps for what biases the PC ----

def test_asr_hotwords_order_is_corrections_then_lexicon_then_capped():
    ctx = uc.parse_context(_ctx(
        hotwords=["L1", "L2", "l1", "L3"],
        corrections=[{"from": "a", "to": "C1"}, {"from": "b", "to": "L2"}]))
    assert ctx.asr_hotwords() == ["C1", "L2", "L1", "L3"]
    assert ctx.asr_hotwords(3) == ["C1", "L2", "L1"]
    assert ctx.asr_hotwords(0) == []


def test_only_the_head_biases_funasr_but_correction_gets_everything(stub_emotion, monkeypatch):
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.setenv("LLM_API_KEY", "fake")
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "funasr")
    monkeypatch.setenv("STT_FUNASR_URL", "http://pc.example:8790")
    monkeypatch.setenv("STT_FUNASR_TOKEN", "pc-token")
    monkeypatch.setenv("STT_FUNASR_USER_HOTWORDS", "5")
    main = load_voice_main()
    assert main.STT_FUNASR_USER_HOTWORDS == 5
    monkeypatch.setattr(main, "analyze_emotion", stub_emotion, raising=False)
    sent, blocks = [], []
    monkeypatch.setattr(main, "funasr_transcribe",
                        lambda path, **kw: sent.append(kw["hotwords"]) or {"text": "hi"})

    async def fake_correct(text, context_block=""):
        blocks.append(context_block)
        return "fixed", "ok"

    monkeypatch.setattr(main, "correct_with_ai", fake_correct)
    client = TestClient(main.app, headers={"Authorization": "Bearer test-token"})
    lex = [f"lex{i}" for i in range(60)]
    ctx = _ctx(hotwords=lex, corrections=[{"from": "x", "to": "Fix1"}, {"from": "y", "to": "Fix2"}])
    assert _post(client, ctx).status_code == 200
    assert sent[0] == ["Fix1", "Fix2", "lex0", "lex1", "lex2"]
    assert "lex59" in blocks[0] and "x -> Fix1" in blocks[0] and "y -> Fix2" in blocks[0]


def test_user_hotword_cap_defaults_to_50(monkeypatch):
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.delenv("STT_FUNASR_USER_HOTWORDS", raising=False)
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    assert load_voice_main().STT_FUNASR_USER_HOTWORDS == 50


# ---- service-side merge (user first, defaults after, capped) ----

def test_service_merge_puts_user_words_first_and_caps(monkeypatch):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "stt-funasr" / "service.py"
    spec = importlib.util.spec_from_file_location("stt_service", path)
    svc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(svc)
    assert svc.merge_hotwords(["D1", "d2"], ["U1", "D1"]) == ["U1", "D1", "d2"]
    assert svc.MAX_HOTWORDS == 80
    user = [f"u{i}" for i in range(50)]
    merged = svc.merge_hotwords([f"d{i}" for i in range(60)], user)
    assert merged[:50] == user and len(merged) == 80      # defaults fill to the cap
    assert svc.merge_hotwords(["D1"], [f"u{i}" for i in range(200)]) == [f"u{i}" for i in range(80)]
