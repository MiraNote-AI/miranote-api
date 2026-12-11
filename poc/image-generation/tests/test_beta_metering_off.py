"""METER_BETA_TOKENS off, the default (api #41): a beta-token call on every
metered route is served as before beta metering, and nothing reaches the
accounts service -- not with accounts up, and not on a host like the live
beta today (ACCOUNTS_INTERNAL_SECRET empty, nothing on ACCOUNTS_URL).
Every model call is stubbed and logged.

The metered path itself (the switch on) is in test_user_auth.py and the
root tests/test_ai_auth.py.
"""

from __future__ import annotations

import io
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from fake_accounts import FakeAccounts

os.environ["BETA_TOKENS"] = "test-token"

BETA = {"Authorization": "Bearer test-token"}


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def beta(monkeypatch):
    import beta_auth

    beta_auth._limiter._hits.clear()
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    accounts = FakeAccounts()
    accounts.install(monkeypatch)
    models = []

    async def generate(req, timings):
        models.append("generate")
        return {"images": []}

    monkeypatch.setattr(main, "_generate", generate)
    monkeypatch.setattr(main.stylizer, "stylize", lambda *args: models.append("stylize") or _png())
    monkeypatch.setattr(main.border, "ai_outline_border", lambda *args: models.append("ai_outline") or b"png")
    monkeypatch.setattr(main, "_get_client", lambda: SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **kw: models.append("describe") or SimpleNamespace(text="a description"))))

    async def prompted_cutout(raw, prompt, timings):
        models.append("cutout")
        return b"png", [0, 0, 1, 1], {}

    monkeypatch.setitem(main.PROMPT_CUTOUT_MODES, main.config.DEFAULT_PROMPT_CUTOUT_MODE, prompted_cutout)
    return TestClient(main.app), accounts, models


# The model each route reaches, the feature it meters when on, the call.
ROUTES = [
    ("generate", "image_generate",
     lambda http: http.post("/generate", json={"command": "sticker", "prompt": "a cat"}, headers=BETA)),
    ("stylize", "image_edit",
     lambda http: http.post("/stylize", params={"prompt": "make it warmer"},
                            files={"file": ("a.png", _png(), "image/png")}, headers=BETA)),
    ("ai_outline", "image_edit",
     lambda http: http.post("/border", params={"mode": "ai_outline", "prompt": "a thin white line"},
                            files={"file": ("a.png", b"img")}, headers=BETA)),
    ("describe", "describe",
     lambda http: http.post("/describe", files={"file": ("a.png", b"img")}, headers=BETA)),
    ("cutout", "describe",
     lambda http: http.post("/cutout", params={"prompt": "the dog"}, files={"file": ("a.png", _png())},
                            headers=BETA)),
]


def _off(monkeypatch, accounts, live_host):
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    if live_host:
        monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
        accounts.reachable = False


@pytest.mark.parametrize("live_host", [False, True], ids=["accounts-up", "no-secret-accounts-down"])
@pytest.mark.parametrize("model, feature, send", ROUTES, ids=[r[0] for r in ROUTES])
def test_beta_metering_off_serves_the_route_without_accounts(beta, monkeypatch, model, feature, send, live_host):
    http, accounts, models = beta
    _off(monkeypatch, accounts, live_host)
    r = send(http)
    assert r.status_code == 200, r.text
    assert models == [model]
    assert accounts.calls == [] and accounts.rows == {}


@pytest.mark.parametrize("model, feature, send", ROUTES, ids=[r[0] for r in ROUTES])
def test_beta_metering_on_meters_the_same_route(beta, monkeypatch, model, feature, send):
    """The other side of the switch, so the list above stays the metered map."""
    http, accounts, models = beta
    monkeypatch.setenv("METER_BETA_TOKENS", "1")
    assert send(http).status_code == 200
    assert accounts.beta_charged(feature) == 1
    assert accounts.calls == ["/usage/reserve_beta", "/usage/settle"]
