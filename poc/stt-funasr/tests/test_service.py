"""Pure-logic tests for service.py: hotword parsing/merging, the duration
bound, and which branch transcribe_pipeline takes. No model loading -- run_nano
and run_sensevoice are monkeypatched, so this runs in a lean venv."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import service as svc  # noqa: E402


def test_parse_hotwords_accepts_word_csv_and_json():
    assert svc.parse_hotwords(["alpha"]) == ["alpha"]
    assert svc.parse_hotwords(["alpha, beta\ngamma"]) == ["alpha", "beta", "gamma"]
    assert svc.parse_hotwords(['["alpha", "beta"]']) == ["alpha", "beta"]
    assert svc.parse_hotwords(None) == []
    assert svc.parse_hotwords(["  ", ""]) == []


def test_parse_hotwords_caps_at_max_request_hotwords(monkeypatch):
    monkeypatch.setattr(svc, "MAX_REQUEST_HOTWORDS", 3)
    assert svc.parse_hotwords(["a,b,c,d,e"]) == ["a", "b", "c"]


def test_merge_hotwords_user_first_deduped_and_capped():
    assert svc.merge_hotwords(["D1", "d2"], ["U1", "D1"]) == ["U1", "D1", "d2"]


def test_merge_hotwords_defaults_fill_to_the_cap(monkeypatch):
    monkeypatch.setattr(svc, "MAX_HOTWORDS", 80)
    user = [f"u{i}" for i in range(50)]
    merged = svc.merge_hotwords([f"d{i}" for i in range(60)], user)
    assert merged[:50] == user and len(merged) == 80


def test_dur_bound_matches_the_measured_formula():
    assert svc.dur_bound(None) == 20
    assert svc.dur_bound(0.1) == 23       # ceil(0.1*25)+20 = 23
    assert svc.dur_bound(1000) == 512     # clamped to the cap


def test_no_request_hotwords_runs_one_pass_with_defaults(monkeypatch):
    monkeypatch.setattr(svc, "_default_hotwords", ["D1", "D2"])
    calls = []

    def fake_run_nano(wav_path, hotwords, duration, language):
        calls.append(hotwords)
        return "pass1 text", 0.5

    monkeypatch.setattr(svc, "run_nano", fake_run_nano)
    result = svc.transcribe_pipeline("x.wav", 5.0, [], True, None)
    assert calls == [["D1", "D2"]]
    assert result == {"text": "pass1 text", "latencies": {"pass1": 0.5},
                      "retrieved_terms": [], "fallback": False}


def test_no_request_hotwords_and_use_default_false_sends_none(monkeypatch):
    monkeypatch.setattr(svc, "_default_hotwords", ["D1", "D2"])
    calls = []
    monkeypatch.setattr(svc, "run_nano",
                        lambda wav, hw, dur, lang: (calls.append(hw), "t", 0.1)[1:])
    svc.transcribe_pipeline("x.wav", 5.0, [], False, None)
    assert calls == [[]]


def test_request_hotwords_runs_full_pipeline_and_reports_retrieved(monkeypatch):
    nano_calls = []

    def fake_run_nano(wav_path, hotwords, duration, language):
        nano_calls.append(hotwords)
        if hotwords is None:
            return "pass one hypothesis", 1.0
        return "pass two hypothesis with Gemini", 1.5

    monkeypatch.setattr(svc, "run_nano", fake_run_nano)
    monkeypatch.setattr(svc, "run_sensevoice", lambda wav: ("sensevoice text", 0.3))
    monkeypatch.setattr(svc, "retrieve", lambda hyp, cands, k, threshold: [("Gemini", 0.0)])

    result = svc.transcribe_pipeline("x.wav", 5.0, ["Gemini", "Kimi"], True, None)

    assert nano_calls == [None, ["Gemini"]]
    assert result["retrieved_terms"] == ["Gemini"]
    assert result["fallback"] is False
    assert result["text"] == "pass two hypothesis with Gemini"
    assert set(result["latencies"]) == {"pass1", "sensevoice", "pass2"}


def test_hallucinated_pass2_falls_back_to_pass1(monkeypatch):
    monkeypatch.setattr(svc, "run_nano",
                        lambda wav, hw, dur, lang: ("pass1 ok text", 1.0) if hw is None
                        else ("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 1.5))
    monkeypatch.setattr(svc, "run_sensevoice", lambda wav: ("sv text", 0.2))
    monkeypatch.setattr(svc, "retrieve", lambda hyp, cands, k, threshold: [("x", 0.0)])

    result = svc.transcribe_pipeline("x.wav", 5.0, ["x"], True, None)

    assert result["fallback"] is True
    assert result["text"] == "pass1 ok text"
    assert result["retrieved_terms"] == ["x"]


def test_main_refuses_a_non_loopback_host(monkeypatch):
    monkeypatch.setattr(svc, "HOST", "0.0.0.0")
    with pytest.raises(SystemExit):
        svc.main()
