"""TRANSCRIBE_ENGINE=funasr under the /transcribe cap (api #153 x #155).

A self-hosted answer makes no paid call, but any request can still fall back
to Whisper and its paid `correct` pass, and which one happens is only known
after the handler ran. So the gate reserves as for Whisper (whenever `correct`
is on), and the handler hands the unit back when the self-hosted service
answered: the cap is enforced on every call that could cost money, and only
the ones that did are charged.

The gate reserves for a signed-in call, and for a beta-token call only while
METER_BETA_TOKENS is on (api #41). With the switch off a beta call has no
ticket and never reaches the accounts service, whichever engine answers.
"""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from fake_accounts import FakeAccounts
from tests.conftest import load_voice_main

BETA = {"Authorization": "Bearer test-token"}
METERED = pytest.mark.parametrize("caller", ["signed-in", "beta-switch-on"])


def _files():
    return {"file": ("clip.m4a", io.BytesIO(b"\x00\x01" * 2048), "audio/m4a")}


class _Service:
    """The self-hosted service, answering or down."""

    def __init__(self):
        self.down = False
        self.calls = 0

    def __call__(self, path, **kwargs):
        self.calls += 1
        if self.down:
            raise RuntimeError("service down")
        return {"text": "from the self-hosted engine", "clean": "from the self-hosted engine"}


@pytest.fixture
def funasr_gate(stub_whisper, stub_emotion, monkeypatch):
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "fake")
    monkeypatch.setenv("WHISPER_MODEL", "tiny")
    monkeypatch.setenv("TRANSCRIBE_ENGINE", "funasr")
    monkeypatch.setenv("STT_FUNASR_URL", "http://127.0.0.1:8790")
    monkeypatch.setenv("STT_FUNASR_TOKEN", "stt-token")
    main = load_voice_main()
    service = _Service()
    paid = []

    async def fake_correct(text):
        paid.append(text)
        return "fixed", "ok"

    monkeypatch.setattr(main, "funasr_transcribe", service)
    monkeypatch.setattr(main, "get_whisper_model", lambda: stub_whisper)
    monkeypatch.setattr(main, "analyze_emotion", stub_emotion, raising=False)
    monkeypatch.setattr(main, "correct_with_ai", fake_correct)
    accounts = FakeAccounts()
    accounts.install(monkeypatch)
    return TestClient(main.app), accounts, service, paid


def _caller(caller, accounts, monkeypatch):
    if caller == "signed-in":
        return accounts.headers()
    monkeypatch.setenv("METER_BETA_TOKENS", "1")
    return BETA


def _post(client, headers, **params):
    return client.post("/transcribe", files=_files(), params={"with_emotion": "false", **params}, headers=headers)


def _reserve_path(caller):
    return "/usage/reserve" if caller == "signed-in" else "/usage/reserve_beta"


@METERED
def test_a_self_hosted_answer_hands_the_reserved_unit_back(funasr_gate, monkeypatch, caller):
    client, accounts, service, paid = funasr_gate
    r = _post(client, _caller(caller, accounts, monkeypatch))   # correct defaults to true
    assert r.status_code == 200, r.text
    assert r.json()["engine"] == "funasr" and r.json()["fallback_from"] is None
    assert service.calls == 1 and paid == []
    accounts.wait_for_settle("transcribe")
    assert accounts.statuses("transcribe") == ["failed"]   # reserved, then handed back
    assert accounts.charged("transcribe") == 0
    # One settle, from the handler: the gate leaves a taken ticket's 2xx alone.
    assert [(s["status"], s["cost_usd"]) for s in accounts.settles] == [("failed", 0)]
    assert _reserve_path(caller) in accounts.calls


@METERED
def test_a_fallback_with_correction_is_charged(funasr_gate, monkeypatch, caller):
    client, accounts, service, paid = funasr_gate
    service.down = True
    r = _post(client, _caller(caller, accounts, monkeypatch))
    assert r.status_code == 200, r.text
    assert r.json()["engine"] == "whisper" and r.json()["fallback_from"] == "funasr"
    assert paid == ["hello world"]
    accounts.wait_for_settle("transcribe")
    assert accounts.statuses("transcribe") == ["ok"]
    assert accounts.charged("transcribe") == 1
    assert [s["status"] for s in accounts.settles] == ["ok"]


@METERED
def test_correct_false_is_unmetered_even_on_a_fallback(funasr_gate, monkeypatch, caller):
    client, accounts, service, paid = funasr_gate
    service.down = True
    assert _post(client, _caller(caller, accounts, monkeypatch), correct="false").status_code == 200
    assert paid == []
    assert accounts.rows == {} and accounts.settles == []


@METERED
def test_an_exhausted_cap_refuses_before_any_work(funasr_gate, monkeypatch, caller):
    # The cost of reserving up front: with the cap spent, even a call the
    # self-hosted engine would have answered for free is refused.
    client, accounts, service, _ = funasr_gate
    accounts.caps = {"transcribe": 0}
    accounts.beta_caps = {"transcribe": 0}
    r = _post(client, _caller(caller, accounts, monkeypatch))
    assert r.status_code == 429 and r.json()["reason"] == "quota"
    assert service.calls == 0


@pytest.mark.parametrize("service_down", [False, True], ids=["answered", "fallback"])
@pytest.mark.parametrize("live_host", [False, True], ids=["accounts-up", "no-secret-accounts-down"])
def test_beta_metering_off_never_reaches_accounts(funasr_gate, monkeypatch, service_down, live_host):
    """The default: a beta call has no ticket. The handler must not trip over
    the missing one, and nothing reaches the accounts service, on either
    path -- not even the corrector's paid pass on a fallback, as on dev."""
    client, accounts, service, paid = funasr_gate
    service.down = service_down
    if live_host:
        monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
        accounts.reachable = False
    r = _post(client, BETA)
    assert r.status_code == 200, r.text
    assert r.json()["engine"] == ("whisper" if service_down else "funasr")
    assert paid == (["hello world"] if service_down else [])
    assert accounts.calls == [] and accounts.rows == {} and accounts.settles == []
