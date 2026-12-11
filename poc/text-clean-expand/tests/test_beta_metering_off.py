"""METER_BETA_TOKENS off, the default (api #41): a beta-token call on every
metered route is served as before beta metering, and nothing reaches the
accounts service -- not with accounts up, and not on a host like the live
beta today (ACCOUNTS_INTERNAL_SECRET empty, nothing on ACCOUNTS_URL).

The metered path itself (the switch on) is in test_user_auth.py and the
root tests/test_ai_auth.py.
"""

from __future__ import annotations

import pytest

from fake_accounts import FakeAccounts

# path, body, the model's scripted replies, the feature it meters when on.
ROUTES = [
    ("/expand", {"text": "short diary note"}, ["A short, grounded expansion.", "[]"], "expand"),
    ("/polish", {"text": "x"}, ["Polished."], "expand"),
    ("/rewrite", {"text": "x", "instruction": "warmer"}, ["Warmer."], "expand"),
    ("/mood", {"text": "a page"}, ["calm"], "mood"),
    ("/clean", {"text": "x"}, ["Clean."], "expand"),
    ("/shorten", {"text": "x"}, ["Short."], "expand"),
    ("/keywords", {"text": "x"}, ['[{"term": "x", "score": 5}]'], "expand"),
    ("/caption", {"text": "x"}, ["A caption."], "expand"),
]


@pytest.fixture
def beta(client, monkeypatch):
    """The beta-token client (conftest), with its own accounts stand-in so
    the test can read every call ai_auth makes."""
    http, fake_llm = client
    accounts = FakeAccounts()
    accounts.install(monkeypatch)
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    return http, fake_llm, accounts


def _off(monkeypatch, accounts, live_host):
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    if live_host:
        monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
        accounts.reachable = False


@pytest.mark.parametrize("live_host", [False, True], ids=["accounts-up", "no-secret-accounts-down"])
@pytest.mark.parametrize("path, body, replies, feature", ROUTES, ids=[r[0] for r in ROUTES])
def test_beta_metering_off_serves_the_route_without_accounts(beta, monkeypatch, path, body, replies, feature,
                                                             live_host):
    http, fake_llm, accounts = beta
    _off(monkeypatch, accounts, live_host)
    fake_llm.reply_with(*replies)
    r = http.post(path, json=body)
    assert r.status_code == 200, r.text
    assert fake_llm.chat.completions.calls, "the route never reached its model"
    assert accounts.calls == [] and accounts.rows == {}


@pytest.mark.parametrize("path, body, replies, feature", ROUTES, ids=[r[0] for r in ROUTES])
def test_beta_metering_on_meters_the_same_route(beta, monkeypatch, path, body, replies, feature):
    """The other side of the switch, so the list above stays the metered map."""
    http, fake_llm, accounts = beta
    monkeypatch.setenv("METER_BETA_TOKENS", "1")
    fake_llm.reply_with(*replies)
    assert http.post(path, json=body).status_code == 200
    assert accounts.beta_charged(feature) == 1
    assert accounts.calls == ["/usage/reserve_beta", "/usage/settle"]


def test_beta_metering_off_a_bad_request_is_422_without_accounts(beta, monkeypatch):
    """The deploy smoke's `/expand {}`: a validation error, no reserve."""
    http, fake_llm, accounts = beta
    _off(monkeypatch, accounts, live_host=True)
    assert http.post("/expand", json={}).status_code == 422
    assert fake_llm.chat.completions.calls == [] and accounts.calls == []
