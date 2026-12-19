"""The AI services' gate (ai_auth) against a fake accounts service.

Each service's own tests prove it is wired to the gate with the right
features; these pin the gate itself. The real accounts service's side of
reserve/settle is tested in poc/accounts/tests/test_usage.py.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from starlette.background import BackgroundTask

import ai_auth
import beta_auth
from fake_accounts import INTERNAL_SECRET, FakeAccounts


def _app():
    app = FastAPI()

    @app.post("/expand")
    async def expand(fail: bool = False, crash: bool = False):
        if crash:
            raise RuntimeError("provider exploded")
        if fail:
            raise HTTPException(502, detail="provider failed")
        return {"ok": True}

    @app.post("/later")
    async def later(request: Request):
        request.app.state.ticket = ai_auth.take_ticket(request)
        return {"queued": True}

    @app.post("/free")
    async def free():
        return {"ok": True}

    @app.post("/mood")
    async def mood():
        return {"mood": "calm"}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    ai_auth.install(
        app,
        metered={
            "/expand": ai_auth.Metered("expand"),
            "/later": ai_auth.Metered("photo_push"),
            "/mood": ai_auth.Metered("mood"),
        },
        beta_always={"/mood"},
    )
    return app


@pytest.fixture
def fake(monkeypatch):
    fake = FakeAccounts(caps={"expand": 2})
    fake.install(monkeypatch)
    monkeypatch.setenv("BETA_TOKENS", "beta-token")
    monkeypatch.setenv("TOOLING_TOKENS", "tooling-token")
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    # The metered beta path (api #41). It is off by default; the tests of
    # that default unset it (test_beta_metering_off_*).
    monkeypatch.setenv("METER_BETA_TOKENS", "1")
    beta_auth._limiter._hits.clear()
    return fake


@pytest.fixture
def client(fake):
    """A persistent-portal TestClient (entered via `with`): a bare
    `TestClient(app)` tears down its event loop after every single request,
    which cancels the background settle `ai_auth` schedules with
    `asyncio.create_task` before it lands. A real, long-running service
    keeps one event loop for its whole lifetime, so that cancellation is a
    harness quirk, not something production does -- this fixture matches
    production instead of the harness default."""
    with TestClient(_app(), raise_server_exceptions=False) as c:
        yield c


BETA = {"Authorization": "Bearer beta-token"}
TOOLING = {"Authorization": "Bearer tooling-token"}


def test_health_needs_nothing(client):
    assert client.get("/health").status_code == 200


def test_no_token_is_401_missing_token(client):
    r = client.post("/expand")
    assert r.status_code == 401 and r.json()["reason"] == "missing_token"


def test_a_user_token_is_metered_and_settled_ok(client, fake):
    assert client.post("/expand", headers=fake.headers()).status_code == 200
    fake.wait_for_settle("expand")
    assert fake.statuses("expand") == ["ok"]
    assert fake.settles[0]["cost_usd"] == ai_auth.COST_USD["expand"]


def _wait_until(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met within {}s".format(timeout))


def test_a_slow_settle_hangs_off_the_response_as_its_own_background_task():
    """api #123 (#112 follow-up): settle used to block the gate itself
    (`await asyncio.to_thread(ticket.settle, ...)` before returning the
    response), so a slow settle made the whole answer slower. Now
    `_attach_settle` hangs it off the response as Starlette's own
    BackgroundTask, which Response.__call__ always runs after sending the
    response body, never before -- so a slow settle cannot delay what the
    caller sees. (Not provable by timing a TestClient call: unlike a real
    socket, which has already delivered the body by then, TestClient has
    no way to tell "body sent" apart from "the whole ASGI call finished",
    so its measured elapsed time would include the background task too.)"""
    ticket = ai_auth.Ticket(uuid.uuid4(), "expand")

    class FakeResponse:
        background = None

    response = FakeResponse()
    ai_auth._attach_settle(response, ticket, True)

    assert isinstance(response.background, BackgroundTask)
    assert response.background.func == ticket.settle
    assert response.background.args == (True,)


def test_a_failing_settle_does_not_fail_the_response_and_leaves_the_row_pending(client, fake, monkeypatch):
    """A settle that cannot reach accounts (a network blip after reserve)
    never surfaces to the caller: the response is still the handler's own
    answer, and the row stays pending -- still counted, never lost or
    double counted (settle() never raises; see its docstring)."""
    attempts = []
    handle = fake.handle

    def flaky(request):
        if request.url.path == "/usage/settle":
            attempts.append(1)
            raise httpx.ConnectError("settle unreachable", request=request)
        return handle(request)

    monkeypatch.setattr(ai_auth, "TRANSPORT", httpx.MockTransport(flaky))
    r = client.post("/expand", headers=fake.headers())
    assert r.status_code == 200
    _wait_until(lambda: len(attempts) >= 1)
    assert fake.statuses("expand") == ["pending"]


def test_expired_token_is_401_token_expired(client, fake):
    r = client.post("/expand", headers=fake.headers(expires_in=-10))
    assert r.status_code == 401 and r.json()["reason"] == "token_expired"
    assert fake.rows == {}


def test_a_token_signed_by_another_key_is_401(client, fake):
    other = ec.generate_private_key(ec.SECP256R1())
    token = jwt.encode({"sub": str(fake.user_id), "iss": ai_auth.ISSUER, "aud": ai_auth.AUDIENCE, "exp": 2**31},
                       other, algorithm="ES256", headers={"kid": fake.kid})
    r = client.post("/expand", headers={"Authorization": "Bearer " + token})
    assert r.status_code == 401 and r.json()["reason"] == "invalid_token"


def test_garbage_token_is_401(client):
    r = client.post("/expand", headers={"Authorization": "Bearer not-a-jwt"})
    assert r.status_code == 401 and r.json()["reason"] == "invalid_token"


def test_over_cap_is_429_with_the_reset_time(client, fake):
    for _ in range(2):
        assert client.post("/expand", headers=fake.headers()).status_code == 200
    r = client.post("/expand", headers=fake.headers())
    assert r.status_code == 429
    assert r.json()["reason"] == "quota" and r.json()["feature"] == "expand" and r.json()["resets_at"]


def test_a_failed_provider_call_is_not_charged(client, fake):
    assert client.post("/expand", params={"fail": True}, headers=fake.headers()).status_code == 502
    assert client.post("/expand", params={"crash": True}, headers=fake.headers()).status_code == 500
    fake.wait_for_settle("expand")
    assert fake.statuses("expand") == ["failed", "failed"]
    assert fake.charged("expand") == 0


def test_a_retry_of_a_counted_request_is_409(client, fake):
    headers = fake.headers()
    assert client.post("/expand", headers=headers).status_code == 200
    r = client.post("/expand", headers=headers)
    assert r.status_code == 409 and r.json()["reason"] == "duplicate_request"


def test_a_retry_of_a_failed_request_runs_again(client, fake):
    headers = fake.headers()
    client.post("/expand", params={"fail": True}, headers=headers)
    fake.wait_for_settle("expand")
    assert client.post("/expand", headers=headers).status_code == 200
    fake.wait_for_settle("expand")
    assert fake.statuses("expand") == ["ok"]


def test_a_retry_right_after_a_crash_runs_again_without_waiting(client, fake):
    """api #156 (#150 review): on dev's code the handler-raised path settles
    `failed` with `asyncio.create_task`, a detached task the request's own
    flow never awaits, so an immediate same-id retry can still find the row
    `pending` and get 409 instead of running again -- the window the review
    measured with a socket probe. `settle_delay` makes that race
    deterministic here (the persistent-portal `client` fixture keeps the
    event loop, and that task, alive across both calls). On this branch the
    handler-raised path awaits settle() itself before the error response
    returns, so the row is never `pending` by the time the caller retries,
    with no wait_for_settle needed."""
    fake.settle_delay = 0.2
    headers = fake.headers()
    assert client.post("/expand", params={"crash": True}, headers=headers).status_code == 500
    assert client.post("/expand", headers=headers).status_code == 200


def test_unmetered_route_takes_a_user_token_without_a_reserve(client, fake):
    assert client.post("/free", headers=fake.headers()).status_code == 200
    assert fake.rows == {}


def test_a_deleted_user_is_cut_off_at_once_on_unmetered_routes(client, fake):
    """Design 3.2, 6.1: DELETE /me cuts off at once, not when the access
    token expires (up to 1 h) -- on /describe, /clean and transcription
    too, which never reserve."""
    headers = fake.headers()
    assert client.post("/free", headers=headers).status_code == 200
    fake.users.discard(fake.user_id)
    r = client.post("/free", headers=headers)
    assert r.status_code == 401 and r.json()["reason"] == "unknown_user"
    assert fake.rows == {}


def test_a_handler_that_takes_its_ticket_settles_it_itself(client, fake):
    assert client.post("/later", headers=fake.headers()).status_code == 200
    assert fake.statuses("photo_push") == ["pending"]
    client.app.state.ticket.settle(True)
    assert fake.statuses("photo_push") == ["ok"]


def test_unknown_user_is_401(client, fake):
    r = client.post("/expand", headers=fake.headers(user_id=uuid.uuid4()))
    assert r.status_code == 401 and r.json()["reason"] == "unknown_user"


def test_accounts_down_fails_closed_with_503(client, fake):
    fake.reachable = False
    r = client.post("/expand", headers=fake.headers())
    assert r.status_code == 503 and r.json()["reason"] == "accounts_unavailable"


def test_accounts_down_after_the_keys_are_cached_still_fails_closed(client, fake):
    assert client.post("/free", headers=fake.headers()).status_code == 200
    fake.reachable = False
    # The cached keys still verify the token, but nothing runs without the
    # accounts service: metered routes cannot reserve, unmetered ones cannot
    # tell whether the account was deleted.
    for path in ("/expand", "/free"):
        r = client.post(path, headers=fake.headers())
        assert r.status_code == 503 and r.json()["reason"] == "accounts_unavailable"


def test_jwks_is_fetched_once_not_per_request(client, fake, monkeypatch):
    fetches = []
    handle = fake.handle

    def counting(request):
        if request.url.path == "/.well-known/jwks.json":
            fetches.append(1)
        return handle(request)

    monkeypatch.setattr(ai_auth, "TRANSPORT", httpx.MockTransport(counting))
    for _ in range(3):
        client.post("/free", headers=fake.headers())
    assert len(fetches) == 1


def test_missing_internal_secret_fails_closed(client, fake, monkeypatch):
    monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
    r = client.post("/expand", headers=fake.headers())
    assert r.status_code == 503 and fake.rows == {}


def test_beta_token_on_a_metered_route_is_metered_and_settled_ok(client, fake):
    """api #41: the shared beta token reserves and settles through
    /usage/reserve_beta, landing in the same ledger as a signed-in call."""
    assert client.post("/expand", headers=dict(BETA, **{"X-Request-ID": str(uuid.uuid4())})).status_code == 200
    assert fake.statuses("expand") == ["ok"]
    assert fake.beta_charged("expand") == 1


def test_beta_token_over_its_daily_cap_is_429(client, fake):
    fake.beta_caps["expand"] = 1
    headers = {"Authorization": "Bearer beta-token", "X-Request-ID": str(uuid.uuid4())}
    assert client.post("/expand", headers=headers).status_code == 200
    r = client.post("/expand", headers={"Authorization": "Bearer beta-token", "X-Request-ID": str(uuid.uuid4())})
    assert r.status_code == 429
    assert r.json()["reason"] == "quota" and r.json()["plan"] == "beta" and r.json()["feature"] == "expand"
    # A signed-in user keeps their own cap, unaffected by the beta bucket.
    assert client.post("/expand", headers=fake.headers()).status_code == 200


def test_beta_token_retried_request_id_is_409(client, fake):
    headers = {"Authorization": "Bearer beta-token", "X-Request-ID": str(uuid.uuid4())}
    assert client.post("/expand", headers=headers).status_code == 200
    r = client.post("/expand", headers=headers)
    assert r.status_code == 409 and r.json()["reason"] == "duplicate_request"


def test_beta_token_on_an_unmetered_route_is_not_reserved(client, fake):
    assert client.post("/free", headers=BETA).status_code == 200
    assert fake.rows == {}


def test_beta_flag_off_rejects_the_beta_token(client, fake, monkeypatch):
    monkeypatch.setenv("ACCEPT_BETA_TOKENS", "0")
    r = client.post("/expand", headers=BETA)
    assert r.status_code == 401 and r.json()["reason"] == "invalid_token"
    assert client.post("/expand", headers=fake.headers()).status_code == 200


def test_beta_always_path_keeps_the_beta_token_with_the_flag_off(client, fake, monkeypatch):
    """/mood is metered too (api #41): the beta_always exemption is only
    from the sign-in requirement, not from the daily cap."""
    monkeypatch.setenv("ACCEPT_BETA_TOKENS", "0")
    headers = {"Authorization": "Bearer beta-token", "X-Request-ID": str(uuid.uuid4())}
    assert client.post("/mood", headers=headers).status_code == 200
    assert fake.beta_charged("mood") == 1
    assert client.post("/mood", headers=fake.headers()).status_code == 200
    fake.wait_for_settle("mood")
    assert fake.statuses("mood") == ["ok", "ok"]


# -- METER_BETA_TOKENS off (the default): the beta token as before api #41 --

OFF_VALUES = [None, "", "0", "false", "no", "off", " OFF ", "False"]


@pytest.mark.parametrize("value", OFF_VALUES, ids=lambda v: "unset" if v is None else repr(v))
@pytest.mark.parametrize("path", ["/expand", "/later", "/mood"])
def test_beta_metering_off_never_calls_accounts(client, fake, monkeypatch, value, path):
    """Unset, empty or false: a beta call on a metered route goes straight
    to its handler -- no reserve, no settle, no ticket, no accounts call."""
    if value is None:
        monkeypatch.delenv("METER_BETA_TOKENS")
    else:
        monkeypatch.setenv("METER_BETA_TOKENS", value)
    r = client.post(path, headers=dict(BETA, **{"X-Request-ID": str(uuid.uuid4())}))
    assert r.status_code == 200
    assert fake.calls == [] and fake.rows == {} and fake.settles == []
    if path == "/later":
        assert client.app.state.ticket is None


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", " TRUE "])
def test_beta_metering_on_values_meter_the_beta_token(client, fake, monkeypatch, value):
    monkeypatch.setenv("METER_BETA_TOKENS", value)
    assert client.post("/expand", headers=BETA).status_code == 200
    assert fake.beta_charged("expand") == 1
    assert fake.calls == ["/usage/reserve_beta", "/usage/settle"]


# -- the internal tooling token (api #160): own pool, follows METER_BETA_TOKENS --


def test_tooling_token_on_a_metered_route_is_metered_and_settled_ok(client, fake):
    """api #160: the internal tooling token reserves and settles through
    /usage/reserve_beta too, tagged account="tooling" so its usage rows
    are excluded from the beta pool."""
    assert client.post("/expand", headers=dict(TOOLING, **{"X-Request-ID": str(uuid.uuid4())})).status_code == 200
    assert fake.statuses("expand") == ["ok"]
    assert fake.tooling_charged("expand") == 1
    assert fake.beta_charged("expand") == 0


def test_tooling_token_over_its_daily_cap_is_429(client, fake):
    fake.tooling_caps["expand"] = 1
    headers = {"Authorization": "Bearer tooling-token", "X-Request-ID": str(uuid.uuid4())}
    assert client.post("/expand", headers=headers).status_code == 200
    r = client.post("/expand", headers={"Authorization": "Bearer tooling-token", "X-Request-ID": str(uuid.uuid4())})
    assert r.status_code == 429
    assert r.json()["reason"] == "quota" and r.json()["plan"] == "tooling" and r.json()["feature"] == "expand"
    # The beta pool keeps its own cap, unaffected by the tooling bucket.
    assert client.post("/expand", headers=dict(BETA, **{"X-Request-ID": str(uuid.uuid4())})).status_code == 200


def test_tooling_token_retried_request_id_is_409(client, fake):
    headers = {"Authorization": "Bearer tooling-token", "X-Request-ID": str(uuid.uuid4())}
    assert client.post("/expand", headers=headers).status_code == 200
    r = client.post("/expand", headers=headers)
    assert r.status_code == 409 and r.json()["reason"] == "duplicate_request"


def test_tooling_token_on_an_unmetered_route_is_not_reserved(client, fake):
    assert client.post("/free", headers=TOOLING).status_code == 200
    assert fake.rows == {}


def test_tooling_token_ignores_the_accept_beta_tokens_flag(client, fake, monkeypatch):
    """ACCEPT_BETA_TOKENS governs the shared TestFlight token, not the
    internal tooling token."""
    monkeypatch.setenv("ACCEPT_BETA_TOKENS", "0")
    headers = dict(TOOLING, **{"X-Request-ID": str(uuid.uuid4())})
    assert client.post("/expand", headers=headers).status_code == 200
    assert fake.tooling_charged("expand") == 1


@pytest.mark.parametrize("value", OFF_VALUES, ids=lambda v: "unset" if v is None else repr(v))
def test_tooling_token_is_unmetered_with_beta_metering_off(client, fake, monkeypatch, value):
    """The tooling token follows the same METER_BETA_TOKENS switch as the
    beta token (api #160): off, it goes straight to the handler like a
    beta call does -- no reserve, no settle, no accounts call needed, since
    a host can run the tooling token before it has an accounts service at
    all (test_beta_metering_off_never_calls_accounts)."""
    if value is None:
        monkeypatch.delenv("METER_BETA_TOKENS")
    else:
        monkeypatch.setenv("METER_BETA_TOKENS", value)
    headers = dict(TOOLING, **{"X-Request-ID": str(uuid.uuid4())})
    assert client.post("/expand", headers=headers).status_code == 200
    assert fake.rows == {} and fake.calls == []


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", " TRUE "])
def test_tooling_token_is_metered_with_beta_metering_on(client, fake, monkeypatch, value):
    monkeypatch.setenv("METER_BETA_TOKENS", value)
    headers = dict(TOOLING, **{"X-Request-ID": str(uuid.uuid4())})
    assert client.post("/expand", headers=headers).status_code == 200
    assert fake.tooling_charged("expand") == 1
    assert fake.calls == ["/usage/reserve_beta", "/usage/settle"]


def test_a_beta_token_also_listed_as_tooling_stays_a_beta_token(client, fake, monkeypatch):
    """A BETA_TOKENS value ships in every TestFlight build. Listing it in
    TOOLING_TOKENS too must not carry it past ACCEPT_BETA_TOKENS=0, nor move
    its calls out of the beta pool into the tooling account."""
    monkeypatch.setenv("TOOLING_TOKENS", "tooling-token,beta-token")
    monkeypatch.setenv("ACCEPT_BETA_TOKENS", "0")
    r = client.post("/expand", headers=dict(BETA, **{"X-Request-ID": str(uuid.uuid4())}))
    assert r.status_code == 401 and r.json()["reason"] == "invalid_token"
    monkeypatch.delenv("ACCEPT_BETA_TOKENS")
    assert client.post("/expand", headers=dict(BETA, **{"X-Request-ID": str(uuid.uuid4())})).status_code == 200
    assert fake.beta_charged("expand") == 1 and fake.tooling_charged("expand") == 0
    # The real tooling token in the same list is unaffected.
    assert client.post("/expand", headers=dict(TOOLING, **{"X-Request-ID": str(uuid.uuid4())})).status_code == 200
    assert fake.tooling_charged("expand") == 1


def test_beta_metering_off_needs_no_secret_and_no_accounts_service(client, fake, monkeypatch):
    """The live beta host today: ACCOUNTS_INTERNAL_SECRET empty and nothing
    on ACCOUNTS_URL. Every beta call answers as its handler does, errors
    included, and nothing reads the secret or calls accounts."""
    monkeypatch.delenv("METER_BETA_TOKENS")
    monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
    fake.reachable = False
    touched = []
    for name in ("_internal_headers", "reserve_beta", "settle"):
        monkeypatch.setattr(ai_auth, name, lambda *a, _name=name, **kw: touched.append(_name))
    assert client.post("/expand", headers=BETA).status_code == 200
    assert client.post("/expand", params={"fail": True}, headers=BETA).status_code == 502
    assert client.post("/expand", params={"crash": True}, headers=BETA).status_code == 500
    assert client.post("/later", headers=BETA).status_code == 200
    monkeypatch.setenv("ACCEPT_BETA_TOKENS", "0")
    assert client.post("/mood", headers=BETA).status_code == 200
    assert touched == [] and fake.calls == []
    # A signed-in call still fails closed, as on dev.
    r = client.post("/expand", headers=fake.headers())
    assert r.status_code == 503 and r.json()["reason"] == "accounts_unavailable"


@pytest.mark.parametrize("meter", [None, "1"], ids=["beta-metering-off", "beta-metering-on"])
def test_signed_in_calls_do_not_depend_on_the_beta_switch(client, fake, monkeypatch, meter):
    if meter is None:
        monkeypatch.delenv("METER_BETA_TOKENS")
    else:
        monkeypatch.setenv("METER_BETA_TOKENS", meter)
    assert client.post("/expand", headers=fake.headers()).status_code == 200
    assert client.post("/free", headers=fake.headers()).status_code == 200
    assert fake.statuses("expand") == ["ok"] and fake.beta_charged("expand") == 0
    assert fake.calls == ["/.well-known/jwks.json", "/usage/reserve", "/usage/settle", "/usage/user"]


@pytest.mark.parametrize(
    "meter, secret, lines",
    [
        (None, None, [
            "[ai_auth] WARNING: ACCOUNTS_INTERNAL_SECRET is empty -- every signed-in call "
            "will answer 503",
            "[ai_auth] beta metering off (METER_BETA_TOKENS): beta-token and tooling-token "
            "calls never reach the accounts service",
            "[ai_auth] tooling gate: no TOOLING_TOKENS configured -- tooling-token calls are never accepted",
        ]),
        ("1", None, [
            "[ai_auth] WARNING: ACCOUNTS_INTERNAL_SECRET is empty -- every signed-in call, "
            "and every metered beta-token or tooling-token call, will answer 503",
            "[ai_auth] beta metering on (METER_BETA_TOKENS): metered routes reserve and settle "
            "beta-token and tooling-token calls through http://127.0.0.1:8007/usage/reserve_beta",
            "[ai_auth] tooling gate: no TOOLING_TOKENS configured -- tooling-token calls are never accepted",
        ]),
        ("1", "s", [
            "[ai_auth] beta metering on (METER_BETA_TOKENS): metered routes reserve and settle "
            "beta-token and tooling-token calls through http://127.0.0.1:8007/usage/reserve_beta",
            "[ai_auth] tooling gate: no TOOLING_TOKENS configured -- tooling-token calls are never accepted",
        ]),
    ],
    ids=["off-no-secret", "on-no-secret", "on-with-secret"],
)
def test_startup_log_says_whether_beta_metering_is_on(monkeypatch, capsys, meter, secret, lines):
    for name, value in (("METER_BETA_TOKENS", meter), ("ACCOUNTS_INTERNAL_SECRET", secret), ("ACCOUNTS_URL", None)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.delenv("TOOLING_TOKENS", raising=False)
    ai_auth.install(FastAPI())
    logged = [line for line in capsys.readouterr().out.splitlines() if "gate active" not in line]
    assert logged == lines


def test_startup_log_announces_the_tooling_gate_when_configured(monkeypatch, capsys):
    """api #160: with TOOLING_TOKENS set, startup reports the tooling gate
    as active instead of unconfigured."""
    monkeypatch.setenv("TOOLING_TOKENS", "t1,t2")
    monkeypatch.setenv("ACCOUNTS_INTERNAL_SECRET", "s")
    ai_auth.install(FastAPI())
    out = capsys.readouterr().out
    assert "[ai_auth] tooling gate active, 2 token(s) configured" in out


def test_startup_warns_when_a_tooling_token_is_also_a_beta_token(monkeypatch, capsys):
    """The overlap is a misconfiguration: say so at startup, by count only,
    and do not count the shared value as a tooling token."""
    monkeypatch.setenv("BETA_TOKENS", "b1,in-both-lists-7f3a")
    monkeypatch.setenv("TOOLING_TOKENS", "t1,in-both-lists-7f3a")
    monkeypatch.setenv("ACCOUNTS_INTERNAL_SECRET", "s")
    ai_auth.install(FastAPI())
    out = capsys.readouterr().out
    assert ("[ai_auth] WARNING: 1 TOOLING_TOKENS value(s) also in BETA_TOKENS -- "
            "served as beta tokens, not tooling") in out
    assert "[ai_auth] tooling gate active, 1 token(s) configured" in out
    assert "in-both-lists-7f3a" not in out


# -- X-Internal-Secret: another AI service forwarding an already-metered call --


def _caller(fake, token):
    if token == "user":
        return fake.headers()
    if token == "tooling":
        return dict(TOOLING, **{"X-Request-ID": str(uuid.uuid4())})
    return dict(BETA, **{"X-Request-ID": str(uuid.uuid4())})


@pytest.mark.parametrize("token", ["user", "beta", "tooling"])
def test_the_internal_secret_skips_metering(client, fake, token):
    headers = dict(_caller(fake, token), **{"X-Internal-Secret": INTERNAL_SECRET})
    assert client.post("/expand", headers=headers).status_code == 200
    assert fake.rows == {}


@pytest.mark.parametrize("token", ["user", "beta", "tooling"])
def test_a_wrong_internal_secret_is_metered(client, fake, token):
    headers = dict(_caller(fake, token), **{"X-Internal-Secret": "not-" + INTERNAL_SECRET})
    assert client.post("/expand", headers=headers).status_code == 200
    assert fake.statuses("expand") == ["ok"]


@pytest.mark.parametrize("token", ["user", "beta", "tooling"])
def test_the_internal_secret_through_the_tunnel_is_ignored(client, fake, token):
    """cloudflared adds Cf-Connecting-IP to everything it forwards; the AI
    services call each other on loopback. So the right secret arriving
    through the tunnel has leaked, and the call is metered like any other,
    as the accounts service refuses it on its own internal routes."""
    headers = dict(_caller(fake, token), **{"X-Internal-Secret": INTERNAL_SECRET, "Cf-Connecting-IP": "203.0.113.7"})
    assert client.post("/expand", headers=headers).status_code == 200
    assert fake.statuses("expand") == ["ok"]


@pytest.mark.parametrize(
    "meter, beta_metered",
    [("1", ["503", "accounts_unavailable"]), (None, ["200", "-"])],
    ids=["beta-metering-on", "beta-metering-off"],
)
def test_without_pyjwt_the_gate_loads_and_the_beta_token_still_works(meter, beta_metered):
    """The beta Mac's service venvs have no PyJWT until someone runs
    `pip install -r requirements.txt` after pulling. Every service imports
    ai_auth at load, so a missing PyJWT must not take the beta token down
    with it on an unmetered route; a signed-in call, or a metered beta call
    that cannot reach accounts, then fails closed the same way. With beta
    metering off (the default) a metered beta call is served, as before."""
    script = textwrap.dedent(
        """
        import sys
        sys.modules["jwt"] = None  # as if PyJWT were not installed
        sys.modules["jwt.algorithms"] = None
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import ai_auth

        app = FastAPI()

        @app.post("/expand")
        async def expand():
            return {"ok": True}

        @app.post("/free")
        async def free():
            return {"ok": True}

        ai_auth.install(app, metered={"/expand": ai_auth.Metered("expand")})
        client = TestClient(app)
        beta_unmetered = client.post("/free", headers={"Authorization": "Bearer beta-token"})
        beta_metered = client.post("/expand", headers={"Authorization": "Bearer beta-token"})
        user = client.post("/expand", headers={"Authorization": "Bearer eyJhbGciOiJFUzI1NiIsImtpZCI6ImsifQ.e30.c2ln"})
        print(
            beta_unmetered.status_code,
            beta_metered.status_code, beta_metered.json().get("reason", "-"),
            user.status_code, user.json()["reason"],
        )
        """
    )
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root), BETA_TOKENS="beta-token")
    # No secret: nothing in the child can reach a real accounts service.
    env.pop("ACCOUNTS_INTERNAL_SECRET", None)
    env.pop("METER_BETA_TOKENS", None)
    if meter is not None:
        env["METER_BETA_TOKENS"] = meter
    run = subprocess.run([sys.executable, "-c", script], cwd=str(root), env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.split()[-5:] == ["200"] + beta_metered + ["503", "accounts_unavailable"]


def test_a_failed_jwks_refresh_is_not_retried_on_every_request(fake, monkeypatch):
    """Design 3.2: no network hop per request. Once the cached keys are an
    hour old and the accounts service is down (or hangs, while every
    signed-in request waits on the lock), the keys in hand keep serving and
    the refresh is tried again at most once a minute."""
    now = [1000.0]
    jwks = ai_auth._Jwks(clock=lambda: now[0])
    assert jwks.key(fake.kid) is not None
    fetches = []
    handle = fake.handle

    def counting(request):
        if request.url.path == "/.well-known/jwks.json":
            fetches.append(1)
        return handle(request)

    monkeypatch.setattr(ai_auth, "TRANSPORT", httpx.MockTransport(counting))
    fake.reachable = False
    now[0] += ai_auth.JWKS_TTL_SECONDS + 1
    for _ in range(3):
        assert jwks.key(fake.kid) is not None
    assert len(fetches) == 1
    fake.reachable = True
    now[0] += ai_auth.JWKS_REFETCH_SECONDS + 1
    assert jwks.key(fake.kid) is not None
    assert len(fetches) == 2


def test_a_user_token_has_the_beta_tokens_rate_limit(client, fake, monkeypatch):
    """The unmetered routes (/describe, /clean, transcription, ...) have no
    cap, and each is still a paid model call: the per-token limit that
    bounds the beta token bounds each signed-in user the same way."""
    monkeypatch.setattr(beta_auth, "_limiter", beta_auth.TokenRateLimiter(limit=3))
    auth = {"Authorization": "Bearer " + fake.token()}
    assert [client.post("/free", headers=auth).status_code for _ in range(4)] == [200, 200, 200, 429]
    r = client.post("/expand", headers=dict(auth, **{"X-Request-ID": str(uuid.uuid4())}))
    assert r.status_code == 429 and r.json()["reason"] == "rate_limited"
    assert fake.rows == {}  # refused before anything was reserved
    # Another user, and the beta token, have their own windows.
    other_id = uuid.uuid4()
    fake.users.add(other_id)
    other = {"Authorization": "Bearer " + fake.token(user_id=other_id)}
    assert client.post("/free", headers=other).status_code == 200
    assert client.post("/free", headers=BETA).status_code == 200
