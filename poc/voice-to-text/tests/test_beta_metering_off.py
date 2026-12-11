"""METER_BETA_TOKENS off, the default (api #41): a beta-token /transcribe is
served as before beta metering, and nothing reaches the accounts service --
not with accounts up, and not on a host like the live beta today
(ACCOUNTS_INTERNAL_SECRET empty, nothing on ACCOUNTS_URL). That covers both
metered cases: every YanYi call, and a Whisper call that runs the corrector.

The metered path itself (the switch on) is in test_yanyi_engine.py,
test_user_auth.py and the root tests/test_ai_auth.py.
"""

from __future__ import annotations

import io

import pytest

from fake_accounts import FakeAccounts
from tests.test_yanyi_engine import _files, yanyi_app  # noqa: F401 -- yanyi_app is a fixture

LIVE_HOST = pytest.mark.parametrize("live_host", [False, True], ids=["accounts-up", "no-secret-accounts-down"])


def _off(monkeypatch, accounts, live_host):
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    if live_host:
        monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
        accounts.reachable = False


@LIVE_HOST
@pytest.mark.parametrize("correct", ["true", "false"])
def test_beta_metering_off_a_yanyi_transcription_runs_without_accounts(yanyi_app, monkeypatch, correct, live_host):
    client, _, stub, accounts = yanyi_app
    _off(monkeypatch, accounts, live_host)
    r = client.post("/transcribe", files=_files(), params={"correct": correct, "with_emotion": "false"})
    assert r.status_code == 200, r.text
    assert r.json()["raw_text"] == "ni hao from yanyi"
    assert len(stub.calls) == 1
    assert accounts.calls == [] and accounts.rows == {}


def test_beta_metering_off_a_tiny_upload_is_422_without_accounts(yanyi_app, monkeypatch):
    """The deploy smoke's /transcribe: refused before the engine, no reserve."""
    client, _, stub, accounts = yanyi_app
    _off(monkeypatch, accounts, live_host=True)
    r = client.post("/transcribe", files={"file": ("clip.m4a", io.BytesIO(b"\x00" * 100), "audio/m4a")},
                    params={"with_emotion": "false"})
    assert r.status_code == 422
    assert stub.calls == [] and accounts.calls == []


@LIVE_HOST
def test_beta_metering_off_whisper_with_the_corrector_runs_without_accounts(voice_client, monkeypatch, live_host):
    client, _, _ = voice_client
    accounts = FakeAccounts()
    accounts.install(monkeypatch)
    _off(monkeypatch, accounts, live_host)
    import voice_to_text_main as main_mod

    corrected = []

    async def fake_correct(raw_text):
        corrected.append(raw_text)
        return "fixed", "ok"

    monkeypatch.setattr(main_mod, "correct_with_ai", fake_correct)
    files = {"file": ("clip.wav", io.BytesIO(b"\x00\x01" * 2048), "audio/wav")}
    r = client.post("/transcribe", files=files, params={"with_emotion": "false"})
    assert r.status_code == 200, r.text
    assert len(corrected) == 1
    assert accounts.calls == [] and accounts.rows == {}


def test_beta_metering_on_a_yanyi_transcription_is_metered(yanyi_app):
    """The other side of the switch (yanyi_app turns it on)."""
    client, _, _, accounts = yanyi_app
    r = client.post("/transcribe", files=_files(), params={"correct": "false", "with_emotion": "false"})
    assert r.status_code == 200, r.text
    assert accounts.beta_charged("transcribe") == 1
    assert accounts.calls == ["/usage/reserve_beta", "/usage/settle"]
