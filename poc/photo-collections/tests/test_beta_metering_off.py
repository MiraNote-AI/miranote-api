"""METER_BETA_TOKENS off, the default (api #41): a beta-token call on every
metered route is served as before beta metering, and nothing reaches the
accounts service -- not with accounts up, and not on a host like the live
beta today (ACCOUNTS_INTERNAL_SECRET empty, nothing on ACCOUNTS_URL).
Compose's job takes no ticket then, so it settles nothing either.

The metered path itself (the switch on) is in test_user_auth.py and the
root tests/test_ai_auth.py.
"""

from __future__ import annotations

import json

import pytest

from fake_accounts import FakeAccounts
from tests.test_api import _files, _poll
from tests.test_compose import _a_json, _b_json, _meta


@pytest.fixture
def accounts(client, monkeypatch):
    """Its own stand-in, installed over conftest's, so the test reads every
    call ai_auth makes."""
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    fake = FakeAccounts()
    fake.install(monkeypatch)
    return fake


def compose(client, fake_model):
    fake_model.reply("a", _a_json()).reply("b", _b_json())
    r = client.post("/collections/compose", data={"meta": json.dumps(_meta())}, files=_files())
    assert r.status_code == 202, r.text
    return _poll(client, r.json()["job_id"]).json()["status"]


@pytest.mark.parametrize("live_host", [False, True], ids=["accounts-up", "no-secret-accounts-down"])
def test_beta_metering_off_compose_runs_without_accounts(client, fake_model, accounts, monkeypatch, live_host):
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    if live_host:
        monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
        accounts.reachable = False
    assert compose(client, fake_model) == "ok"
    assert [c["call"] for c in fake_model.calls][:2] == ["a", "b"]
    assert accounts.calls == [] and accounts.rows == {}


def test_beta_metering_on_compose_is_metered(client, fake_model, accounts, monkeypatch):
    """The other side of the switch: the job settles its own ticket."""
    monkeypatch.setenv("METER_BETA_TOKENS", "1")
    assert compose(client, fake_model) == "ok"
    assert accounts.beta_charged("photo_push") == 1
    assert accounts.calls == ["/usage/reserve_beta", "/usage/settle"]
