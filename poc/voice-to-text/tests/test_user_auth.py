"""Signed-in requests: our access token (api #95 step 3). /emotion is local
acoustic work with no per-call cost, so nothing about it is metered. Whisper
transcription itself is this host's own compute too, but the `correct` pass
calls the paid LLM corrector, so /transcribe reserves "transcribe" whenever
that pass runs (api #153 fix). The gate itself is tested in
tests/test_ai_auth.py at the repo root; the YanYi engine's own metering is
covered in tests/test_yanyi_engine.py.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from fake_accounts import FakeAccounts

BETA = {"Authorization": "Bearer test-token"}


@pytest.fixture
def svc(voice_client, monkeypatch):
    authenticated, _, _ = voice_client
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    accounts = FakeAccounts()
    accounts.install(monkeypatch)
    return TestClient(authenticated.app), accounts


def emotion(http, headers):
    files = {"file": ("clip.wav", io.BytesIO(b"\x00\x01" * 2048), "audio/wav")}
    return http.post("/emotion", files=files, headers=headers)


def transcribe(http, headers, correct=None):
    files = {"file": ("clip.wav", io.BytesIO(b"\x00\x01" * 2048), "audio/wav")}
    params = {"with_emotion": "false"}
    if correct is not None:
        params["correct"] = correct
    return http.post("/transcribe", files=files, params=params, headers=headers)


def test_a_valid_user_token_is_served_unmetered(svc):
    http, accounts = svc
    assert emotion(http, accounts.headers()).status_code == 200
    assert accounts.rows == {}


def test_an_expired_token_is_401(svc):
    http, accounts = svc
    r = emotion(http, accounts.headers(expires_in=-5))
    assert r.status_code == 401 and r.json()["reason"] == "token_expired"


def test_the_catch_all_mount_takes_a_user_token(svc):
    http, accounts = svc
    assert http.get("/anything-not-a-route", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert http.get("/anything-not-a-route", headers=accounts.headers()).status_code != 401


def test_beta_flag_off_rejects_the_beta_token(svc, monkeypatch):
    http, _ = svc
    assert emotion(http, BETA).status_code == 200
    monkeypatch.setenv("ACCEPT_BETA_TOKENS", "0")
    r = emotion(http, BETA)
    assert r.status_code == 401 and r.json()["reason"] == "invalid_token"


def test_whisper_with_correct_reserves_the_transcribe_cap(svc, monkeypatch):
    """`correct` (default true) runs the paid LLM corrector pass, so this
    call must be metered even though local Whisper itself is free (api #153
    fix)."""
    http, accounts = svc
    import voice_to_text_main as main_mod

    async def fake_correct(raw_text):
        return "fixed", "ok"

    monkeypatch.setattr(main_mod, "correct_with_ai", fake_correct)
    assert transcribe(http, accounts.headers()).status_code == 200
    assert accounts.statuses("transcribe") == ["ok"]


def test_whisper_without_correct_is_unmetered(svc):
    """No LLM call is made when the caller opts out of correction, so this
    stays as free as /emotion."""
    http, accounts = svc
    assert transcribe(http, accounts.headers(), correct="false").status_code == 200
    assert accounts.rows == {}


@pytest.mark.parametrize("spelling", ["0", "off", "f", "false", "n", "no", "F", "N", "No", "OFF"])
def test_every_spelling_that_turns_correct_off_is_unmetered(svc, monkeypatch, spelling):
    """FastAPI reads each of these as correct=False, so no corrector call
    runs; the gate must not charge "transcribe" for them either."""
    http, accounts = svc
    import voice_to_text_main as main_mod

    async def no_corrector(raw_text):
        raise AssertionError("the corrector ran for correct={!r}".format(spelling))

    monkeypatch.setattr(main_mod, "correct_with_ai", no_corrector)
    assert transcribe(http, accounts.headers(), correct=spelling).status_code == 200
    assert accounts.rows == {}
