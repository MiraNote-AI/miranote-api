"""METER_BETA_TOKENS off, the default (api #41): a beta-token call on every
metered route is served as before beta metering, and nothing reaches the
accounts service -- not with accounts up, and not on a host like the live
beta today (ACCOUNTS_INTERNAL_SECRET empty, nothing on ACCOUNTS_URL).
Compose's job takes no ticket then, so it settles nothing either.

The metered path itself (the switch on) is in test_user_auth.py, test_rounds.py
and the root tests/test_ai_auth.py.
"""

from __future__ import annotations

import json

import pytest

from fake_accounts import FakeAccounts
from tests.test_api import _files, _poll
from tests.test_compose import _a_json, _b_json, _meta
from tests.test_rounds import REPLY, _post1, _post2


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
    assert _poll(client, r.json()["job_id"]).json()["status"] == "ok"
    return "a"


def round1(client, fake_model):
    fake_model.reply("r1", REPLY)
    assert _post1(client).status_code == 200
    return "r1"


def round2(client, fake_model):
    fake_model.reply("r2", REPLY)
    assert _post2(client).status_code == 200
    return "r2"


def shorten(client, fake_model):
    fake_model.reply("rs", REPLY)
    r = client.post("/collections/rounds/shorten", json={"items": [{"key": "a", "name": "b", "same_part": "c"}]})
    assert r.status_code == 200, r.text
    return "rs"


# The call, the feature it meters when on.
ROUTES = [(compose, "photo_push"), (round1, "collections_round"), (round2, "collections_round"),
          (shorten, "collections_round")]


@pytest.mark.parametrize("live_host", [False, True], ids=["accounts-up", "no-secret-accounts-down"])
@pytest.mark.parametrize("send, feature", ROUTES, ids=[r[0].__name__ for r in ROUTES])
def test_beta_metering_off_serves_the_route_without_accounts(client, fake_model, accounts, monkeypatch,
                                                             send, feature, live_host):
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    if live_host:
        monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
        accounts.reachable = False
    first_call = send(client, fake_model)
    assert [c["call"] for c in fake_model.calls][:1] == [first_call]
    assert accounts.calls == [] and accounts.rows == {}


@pytest.mark.parametrize("send, feature", ROUTES, ids=[r[0].__name__ for r in ROUTES])
def test_beta_metering_on_meters_the_same_route(client, fake_model, accounts, monkeypatch, send, feature):
    """The other side of the switch (compose's job settles its own ticket)."""
    monkeypatch.setenv("METER_BETA_TOKENS", "1")
    send(client, fake_model)
    assert accounts.beta_charged(feature) == 1
    assert accounts.calls == ["/usage/reserve_beta", "/usage/settle"]
