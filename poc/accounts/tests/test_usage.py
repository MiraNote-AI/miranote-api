"""Entitlement, the ai_usage ledger and the caps, against a real Postgres.
The last section drives ai_auth (the AI services' gate) against this real
service, so the two sides of the reserve/settle contract cannot drift."""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.pool import NullPool

import db
import main
import quotas
from tests.conftest import INTERNAL_SECRET, TEST_URL, run_sql

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import ai_auth  # noqa: E402

SECRET = {"X-Internal-Secret": INTERNAL_SECRET}


@pytest.fixture
def client(clean_db):
    with TestClient(main.app) as c:
        yield c


def new_user(deleting: bool = False) -> uuid.UUID:
    return run_sql(
        "INSERT INTO users (apple_sub, apple_team_id, deletion_requested_at) "
        "VALUES (:sub, 'T', CASE WHEN :deleting THEN now() END) RETURNING id",
        sub=str(uuid.uuid4()),
        deleting=deleting,
    )[0][0]


def add_usage(user_id, feature, n=1, status="ok", ago=dt.timedelta(0)):
    run_sql(
        "INSERT INTO ai_usage (request_id, user_id, feature, model, units, environment, status, created_at) "
        "SELECT gen_random_uuid(), :u, :f, '', 1, 'Production', :s, now() - CAST(:ago AS interval) FROM generate_series(1, :n)",
        u=user_id, f=feature, s=status, ago=ago, n=n,
    )


def add_subscription(user_id, environment="Production", expires_in=dt.timedelta(days=10), grace_in=None, revoked=False):
    now = dt.datetime.now(dt.timezone.utc)
    run_sql(
        "INSERT INTO subscriptions (original_transaction_id, user_id, product_id, status, expires_at, "
        "grace_period_expires_at, auto_renew, revoked_at, environment, last_signed_date) "
        "VALUES (:otid, :u, 'app.miranote.plus.monthly', 'active', :exp, :grace, true, :rev, :env, now())",
        otid=str(uuid.uuid4()), u=user_id, exp=now + expires_in,
        grace=now + grace_in if grace_in is not None else None,
        rev=now if revoked else None, env=environment,
    )


def reserve(client, user_id, feature, request_id=None, headers=SECRET):
    return client.post(
        "/usage/reserve",
        headers=headers,
        json={"user_id": str(user_id), "feature": feature, "request_id": str(request_id or uuid.uuid4())},
    )


def settle(client, request_id, status, cost="0.04"):
    return client.post(
        "/usage/settle", headers=SECRET, json={"request_id": str(request_id), "status": status, "cost_usd": cost}
    )


def ledger(user_id):
    return run_sql("SELECT feature, status, cost_usd FROM ai_usage WHERE user_id = :u ORDER BY created_at", u=user_id)


def reserve_beta(client, feature, request_id=None, headers=SECRET, account="beta"):
    return client.post(
        "/usage/reserve_beta",
        headers=headers,
        json={"feature": feature, "request_id": str(request_id or uuid.uuid4()), "account": account},
    )


def add_beta_usage(feature, n=1, status="ok", ago=dt.timedelta(0), device_key_id="beta"):
    run_sql(
        "INSERT INTO ai_usage (request_id, user_id, device_key_id, feature, model, units, environment, status, created_at) "
        "SELECT gen_random_uuid(), NULL, :d, :f, '', 1, 'Production', :s, now() - CAST(:ago AS interval) FROM generate_series(1, :n)",
        f=feature, s=status, ago=ago, n=n, d=device_key_id,
    )


def beta_ledger(feature, device_key_id="beta"):
    return run_sql(
        "SELECT status, cost_usd, device_key_id FROM ai_usage "
        "WHERE feature = :f AND user_id IS NULL AND device_key_id = :d ORDER BY created_at",
        f=feature, d=device_key_id,
    )


# --- the internal routes are internal ------------------------------------------


def test_reserve_and_settle_need_the_internal_secret(client):
    user = new_user()
    assert reserve(client, user, "chat", headers={}).status_code == 403
    assert reserve(client, user, "chat", headers={"X-Internal-Secret": "wrong"}).status_code == 403
    assert client.post("/usage/settle", json={"request_id": str(uuid.uuid4()), "status": "ok"}).status_code == 403
    assert ledger(user) == []


def test_internal_routes_answer_404_through_the_tunnel(client):
    """cloudflared adds Cf-Connecting-IP; the right secret does not help."""
    r = reserve(client, new_user(), "chat", headers=dict(SECRET, **{"Cf-Connecting-IP": "203.0.113.9"}))
    assert r.status_code == 404


def test_user_check_needs_the_secret_and_refuses_a_deleted_user(client):
    def check(user, headers=SECRET):
        return client.post("/usage/user", headers=headers, json={"user_id": str(user)})

    live = new_user()
    assert check(live).status_code == 200
    assert check(live, headers={}).status_code == 403
    assert check(live, headers=dict(SECRET, **{"Cf-Connecting-IP": "203.0.113.9"})).status_code == 404
    for user in (new_user(deleting=True), uuid.uuid4()):
        r = check(user)
        assert r.status_code == 401 and r.json()["reason"] == "unknown_user"


def test_internal_secret_is_required(monkeypatch):
    monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
    with pytest.raises(RuntimeError, match="ACCOUNTS_INTERNAL_SECRET is not set"):
        with TestClient(main.app):
            pass


# --- reserve -------------------------------------------------------------------


def test_free_chat_allows_five_turns_then_429_with_the_reset_time(client):
    user = new_user()
    for _ in range(5):
        assert reserve(client, user, "chat").status_code == 200
    r = reserve(client, user, "chat")
    assert r.status_code == 429
    body = r.json()
    assert body["reason"] == "quota" and body["feature"] == "chat" and body["limit"] == 5
    first = run_sql("SELECT min(created_at) FROM ai_usage WHERE user_id = :u", u=user)[0][0]
    assert dt.datetime.fromisoformat(body["resets_at"]) == first + dt.timedelta(hours=24)
    assert [row.status for row in ledger(user)] == ["pending"] * 5


def test_over_the_cap_resets_at_is_when_the_count_drops_below_it(client):
    """Plus ran out with 10 chats in the window (back to free caps, the
    #95 test script step 5): the next turn frees up when the fifth newest
    row leaves the window, not the oldest."""
    user = new_user()
    add_usage(user, "chat", n=3, ago=dt.timedelta(hours=10))
    add_usage(user, "chat", n=7, ago=dt.timedelta(hours=5))
    r = reserve(client, user, "chat")
    assert r.status_code == 429
    fifth_newest = run_sql(
        "SELECT created_at FROM ai_usage WHERE user_id = :u ORDER BY created_at DESC OFFSET 4 LIMIT 1", u=user
    )[0][0]
    assert dt.datetime.fromisoformat(r.json()["resets_at"]) == fifth_newest + dt.timedelta(hours=24)


def test_rolling_window_forgets_rows_older_than_24_hours(client):
    user = new_user()
    add_usage(user, "expand", n=10, ago=dt.timedelta(hours=25))
    add_usage(user, "expand", n=9, ago=dt.timedelta(hours=23))
    assert reserve(client, user, "expand").status_code == 200
    assert reserve(client, user, "expand").status_code == 429


def test_free_photo_push_is_one_per_rolling_week(client):
    user = new_user()
    add_usage(user, "photo_push", ago=dt.timedelta(days=6))
    assert reserve(client, user, "photo_push").status_code == 429
    run_sql("UPDATE ai_usage SET created_at = now() - interval '8 days'")
    assert reserve(client, user, "photo_push").status_code == 200


def test_free_images_five_generations_and_two_edits_per_utc_month(client):
    user = new_user()
    add_usage(user, "image_generate", n=5)
    add_usage(user, "image_edit", n=1)
    r = reserve(client, user, "image_generate")
    assert r.status_code == 429
    now = dt.datetime.now(dt.timezone.utc)
    resets = dt.datetime.fromisoformat(r.json()["resets_at"])
    assert resets > now and resets.day == 1 and resets.hour == 0 and resets.minute == 0
    # Edits have their own two on Free.
    assert reserve(client, user, "image_edit").status_code == 200
    assert reserve(client, user, "image_edit").status_code == 429


def test_last_months_images_do_not_count(client):
    user = new_user()
    now = dt.datetime.now(dt.timezone.utc)
    since_month_start = now - now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    add_usage(user, "image_generate", n=5, ago=since_month_start + dt.timedelta(minutes=1))
    assert reserve(client, user, "image_generate").status_code == 200


def test_a_row_made_at_the_first_instant_of_the_month_counts_in_that_month(client):
    user = new_user()
    run_sql(
        "INSERT INTO ai_usage (request_id, user_id, feature, model, units, environment, status, created_at) "
        "SELECT gen_random_uuid(), :u, 'image_generate', '', 1, 'Production', 'ok', "
        "date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC' FROM generate_series(1, 5)",
        u=user,
    )
    assert reserve(client, user, "image_generate").status_code == 429


def test_failed_rows_are_not_charged(client):
    user = new_user()
    add_usage(user, "chat", n=5, status="failed")
    assert reserve(client, user, "chat").status_code == 200


def test_a_pending_row_counts_while_its_call_can_still_be_running(client):
    user = new_user()
    add_usage(user, "photo_push", status="pending", ago=dt.timedelta(minutes=9))
    assert reserve(client, user, "photo_push").status_code == 429


def test_a_pending_row_that_never_settled_stops_counting_after_ten_minutes(client):
    """A restart mid-call, a lost settle or a lost compose job leaves the row
    pending; it must not hold the unit until it leaves its window (a week
    for free photo push, the rest of the month for images)."""
    user = new_user()
    add_usage(user, "photo_push", status="pending", ago=dt.timedelta(minutes=11))
    add_usage(user, "image_generate", n=5, status="pending", ago=dt.timedelta(hours=1))
    assert reserve(client, user, "photo_push").status_code == 200
    assert reserve(client, user, "image_generate").status_code == 200
    # An ok row of the same age still counts.
    other = new_user()
    add_usage(other, "photo_push", status="ok", ago=dt.timedelta(minutes=11))
    assert reserve(client, other, "photo_push").status_code == 429


def test_a_retry_of_a_counted_request_id_is_refused(client):
    """Pending or ok: the result is not stored, so a rerun would be free."""
    user = new_user()
    request_id = uuid.uuid4()
    assert reserve(client, user, "chat", request_id).status_code == 200
    r = reserve(client, user, "chat", request_id)
    assert r.status_code == 409 and r.json()["reason"] == "duplicate_request"
    settle(client, request_id, "ok")
    assert reserve(client, user, "chat", request_id).status_code == 409
    assert len(ledger(user)) == 1


def test_a_failed_request_retried_with_its_id_is_charged_again(client):
    user = new_user()
    request_id = uuid.uuid4()
    reserve(client, user, "chat", request_id)
    settle(client, request_id, "failed")
    assert reserve(client, user, "chat", request_id).status_code == 200
    assert [row.status for row in ledger(user)] == ["pending"]


def test_request_id_of_another_user_or_feature_is_a_conflict(client):
    request_id = uuid.uuid4()
    first = new_user()
    reserve(client, first, "chat", request_id)
    assert reserve(client, new_user(), "chat", request_id).status_code == 409
    assert reserve(client, first, "expand", request_id).status_code == 409


def test_another_users_request_id_still_in_flight_is_a_conflict_not_a_500(client):
    """The user lock serializes one user's reserves, not two users'. User A's
    reserve has inserted its row but not committed when user B's reserve
    with the same request_id looks for it: B finds nothing, and its insert
    waits on the primary key until A commits."""
    first, second = new_user(), new_user()
    request_id = uuid.uuid4()
    inserted, commit = threading.Event(), threading.Event()

    def first_reserve_in_flight():
        async def run():
            engine = db.create_engine(TEST_URL, poolclass=NullPool)
            try:
                async with engine.begin() as conn:
                    await conn.execute(
                        text(
                            "INSERT INTO ai_usage (request_id, user_id, feature, model, units, environment, "
                            "status, created_at) VALUES (:r, :u, 'chat', '', 1, 'Production', 'pending', now())"
                        ),
                        {"r": request_id, "u": first},
                    )
                    inserted.set()
                    while not commit.is_set():
                        await asyncio.sleep(0.02)
            finally:
                await engine.dispose()

        asyncio.run(run())

    side = threading.Thread(target=first_reserve_in_flight)
    side.start()
    try:
        assert inserted.wait(10)
        with ThreadPoolExecutor(1) as pool:
            answer = pool.submit(reserve, client, second, "chat", request_id)
            time.sleep(0.3)  # the second reserve is now waiting on the key
            commit.set()
            r = answer.result(10)
    finally:
        commit.set()
        side.join(10)
    assert r.status_code == 409 and r.json()["reason"] == "request_id_conflict"
    assert ledger(second) == []


def test_unknown_or_deleting_user_is_401(client):
    assert reserve(client, uuid.uuid4(), "chat").status_code == 401
    assert reserve(client, new_user(deleting=True), "chat").status_code == 401


def test_unknown_feature_is_400(client):
    assert reserve(client, new_user(), "nonexistent").status_code == 400


def test_parallel_reserves_cannot_overshoot_the_cap(client):
    """Nine rows used of ten; eight requests at once take exactly one."""
    user = new_user()
    add_usage(user, "expand", n=9)
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: reserve(client, user, "expand").status_code, range(8)))
    assert sorted(codes) == [200] + [429] * 7
    assert len(ledger(user)) == 10


# --- reserve_beta (api #41) -----------------------------------------------------


def test_reserve_beta_needs_the_internal_secret(client):
    assert reserve_beta(client, "chat", headers={}).status_code == 403
    r = reserve_beta(client, "chat", headers=dict(SECRET, **{"Cf-Connecting-IP": "203.0.113.9"}))
    assert r.status_code == 404
    assert beta_ledger("chat") == []


def test_reserve_beta_writes_a_row_with_no_user_tagged_beta(client):
    r = reserve_beta(client, "chat")
    assert r.status_code == 200 and r.json()["plan"] == "beta"
    rows = beta_ledger("chat")
    assert [row.status for row in rows] == ["pending"]
    assert rows[0].device_key_id == "beta"


def test_reserve_beta_unknown_feature_is_400(client):
    assert reserve_beta(client, "nonexistent").status_code == 400


def test_beta_daily_cap_reached_is_429_with_plan_beta(client):
    main.app.state.beta_caps["chat"] = 2
    for _ in range(2):
        assert reserve_beta(client, "chat").status_code == 200
    r = reserve_beta(client, "chat")
    assert r.status_code == 429
    body = r.json()
    assert body["reason"] == "quota" and body["feature"] == "chat" and body["plan"] == "beta" and body["limit"] == 2
    tomorrow = dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=1)
    assert body["resets_at"] == tomorrow.isoformat() + "T00:00:00+00:00"


def test_free_describe_cap_is_429_with_a_ledger_row(client):
    """describe, collections_round and transcribe are new caps (api #151
    follow-up): this proves a signed-in request over one of them lands in
    the same reserve/quota path chat already uses, not a special case."""
    user = new_user()
    add_usage(user, "describe", n=20)
    r = reserve(client, user, "describe")
    assert r.status_code == 429
    body = r.json()
    assert body["reason"] == "quota" and body["feature"] == "describe" and body["limit"] == 20
    assert len(ledger(user)) == 20


def test_beta_describe_cap_is_429_with_a_ledger_row(client):
    """Same as above, for the shared beta token's flat daily cap."""
    main.app.state.beta_caps["describe"] = 2
    for _ in range(2):
        assert reserve_beta(client, "describe").status_code == 200
    r = reserve_beta(client, "describe")
    assert r.status_code == 429
    body = r.json()
    assert body["reason"] == "quota" and body["feature"] == "describe" and body["plan"] == "beta"
    assert len(beta_ledger("describe")) == 2


def test_beta_cap_counts_only_todays_ok_and_pending_rows(client):
    main.app.state.beta_caps["chat"] = 1
    add_beta_usage("chat", n=5, ago=dt.timedelta(hours=25))  # yesterday
    add_beta_usage("chat", status="failed")
    assert reserve_beta(client, "chat").status_code == 200


def test_a_pending_beta_row_stops_counting_after_ten_minutes(client):
    main.app.state.beta_caps["chat"] = 1
    add_beta_usage("chat", status="pending", ago=dt.timedelta(minutes=11))
    assert reserve_beta(client, "chat").status_code == 200


def test_a_retried_beta_request_id_runs_again_only_if_it_failed(client):
    request_id = uuid.uuid4()
    assert reserve_beta(client, "chat", request_id).status_code == 200
    r = reserve_beta(client, "chat", request_id)
    assert r.status_code == 409 and r.json()["reason"] == "duplicate_request"
    settle(client, request_id, "failed")
    assert reserve_beta(client, "chat", request_id).status_code == 200
    assert [row.status for row in beta_ledger("chat")] == ["pending"]


def test_a_beta_request_id_colliding_with_a_user_row_is_a_conflict(client):
    user = new_user()
    request_id = uuid.uuid4()
    reserve(client, user, "chat", request_id)
    assert reserve_beta(client, "chat", request_id).status_code == 409


def test_a_user_request_id_colliding_with_a_beta_row_is_a_conflict(client):
    request_id = uuid.uuid4()
    reserve_beta(client, "chat", request_id)
    assert reserve(client, new_user(), "chat", request_id).status_code == 409


def test_parallel_reserve_betas_cannot_overshoot_the_cap(client):
    """Nine used of a cap of ten; eight requests at once take exactly one."""
    main.app.state.beta_caps["expand"] = 10
    add_beta_usage("expand", n=9)
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda _: reserve_beta(client, "expand").status_code, range(8)))
    assert sorted(codes) == [200] + [429] * 7
    assert len(beta_ledger("expand")) == 10


def test_parallel_retries_of_one_failed_beta_request_run_once(client):
    """A failed request retried with its own id runs again, once: eight
    retries of it at once take one 200 and seven duplicate_request, as a
    signed-in user's do (whose row lock comes before the duplicate check).
    More than one 200 would be several model calls on one ledger row."""
    request_id = uuid.uuid4()
    assert reserve_beta(client, "expand", request_id).status_code == 200
    assert settle(client, request_id, "failed").status_code == 200
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _: reserve_beta(client, "expand", request_id), range(8)))
    assert sorted(a.status_code for a in answers) == [200] + [409] * 7
    assert {a.json()["reason"] for a in answers if a.status_code == 409} == {"duplicate_request"}
    assert [row[0] for row in beta_ledger("expand")] == ["pending"]


# --- the internal tooling token (api #160): own pool, own caps --------------


def test_reserve_tooling_writes_a_row_with_no_user_tagged_tooling(client):
    r = reserve_beta(client, "chat", account="tooling")
    assert r.status_code == 200 and r.json()["plan"] == "tooling"
    rows = beta_ledger("chat", device_key_id="tooling")
    assert [row.status for row in rows] == ["pending"]
    assert rows[0].device_key_id == "tooling"


def test_tooling_daily_cap_reached_is_429_with_plan_tooling(client):
    main.app.state.tooling_caps["chat"] = 2
    for _ in range(2):
        assert reserve_beta(client, "chat", account="tooling").status_code == 200
    r = reserve_beta(client, "chat", account="tooling")
    assert r.status_code == 429
    body = r.json()
    assert body["reason"] == "quota" and body["feature"] == "chat"
    assert body["plan"] == "tooling" and body["limit"] == 2


def test_tooling_and_beta_pools_do_not_share_a_cap(client):
    """api #160: the tooling token must not shut off dictation for testers
    by sharing the beta pool's cap, nor vice versa."""
    main.app.state.beta_caps["chat"] = 1
    main.app.state.tooling_caps["chat"] = 1
    assert reserve_beta(client, "chat", account="beta").status_code == 200
    assert reserve_beta(client, "chat", account="tooling").status_code == 200
    assert reserve_beta(client, "chat", account="beta").status_code == 429
    assert reserve_beta(client, "chat", account="tooling").status_code == 429
    assert len(beta_ledger("chat", device_key_id="beta")) == 1
    assert len(beta_ledger("chat", device_key_id="tooling")) == 1


def test_a_retried_tooling_request_id_runs_again_only_if_it_failed(client):
    request_id = uuid.uuid4()
    assert reserve_beta(client, "chat", request_id, account="tooling").status_code == 200
    r = reserve_beta(client, "chat", request_id, account="tooling")
    assert r.status_code == 409 and r.json()["reason"] == "duplicate_request"
    settle(client, request_id, "failed")
    assert reserve_beta(client, "chat", request_id, account="tooling").status_code == 200
    assert [row.status for row in beta_ledger("chat", device_key_id="tooling")] == ["pending"]


def test_ai_gate_with_tooling_metering_off_leaves_the_real_ledger_alone(client, ai_client, monkeypatch):
    """The tooling token follows the same METER_BETA_TOKENS switch as the
    beta token (api #160): unset (the default), tooling calls past the cap
    are all served, and no tooling row is written -- mirroring the beta
    token's own off behaviour
    (test_ai_gate_with_beta_metering_off_leaves_the_real_ledger_alone)."""
    monkeypatch.setenv("TOOLING_TOKENS", "tooling-token")
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    main.app.state.tooling_caps["expand"] = 1
    headers = {"Authorization": "Bearer tooling-token"}
    for _ in range(3):
        assert ai_client.post("/expand", headers=headers).status_code == 200
    assert beta_ledger("expand", device_key_id="tooling") == []


def test_ai_gate_meters_the_tooling_token_with_beta_metering_on(client, ai_client, monkeypatch):
    monkeypatch.setenv("TOOLING_TOKENS", "tooling-token")
    monkeypatch.setenv("METER_BETA_TOKENS", "1")
    main.app.state.tooling_caps["expand"] = 2
    headers = {"Authorization": "Bearer tooling-token"}
    for _ in range(2):
        assert ai_client.post("/expand", headers=headers).status_code == 200
    r = ai_client.post("/expand", headers=headers)
    assert r.status_code == 429
    assert r.json()["reason"] == "quota" and r.json()["plan"] == "tooling" and r.json()["feature"] == "expand"
    assert [row.status for row in beta_ledger("expand", device_key_id="tooling")] == ["ok", "ok"]


def test_settle_records_cost_for_a_beta_row(client):
    request_id = uuid.uuid4()
    reserve_beta(client, "image_generate", request_id)
    assert settle(client, request_id, "ok", cost="0.04").json() == {"status": "ok"}
    row = beta_ledger("image_generate")[0]
    assert row.status == "ok" and str(row.cost_usd) == "0.040000"


def test_ai_gate_meters_the_beta_token_against_the_real_ledger(client, ai_client, monkeypatch):
    monkeypatch.setenv("BETA_TOKENS", "beta-token")
    monkeypatch.setenv("METER_BETA_TOKENS", "1")  # off by default
    main.app.state.beta_caps["expand"] = 2
    headers = {"Authorization": "Bearer beta-token"}
    for _ in range(2):
        assert ai_client.post("/expand", headers=headers).status_code == 200
    r = ai_client.post("/expand", headers=headers)
    assert r.status_code == 429
    assert r.json()["reason"] == "quota" and r.json()["plan"] == "beta" and r.json()["feature"] == "expand"
    assert [row.status for row in beta_ledger("expand")] == ["ok", "ok"]


def test_ai_gate_with_beta_metering_off_leaves_the_real_ledger_alone(client, ai_client, monkeypatch):
    """METER_BETA_TOKENS unset (the default): beta calls past the cap are
    all served, and no beta row is written."""
    monkeypatch.setenv("BETA_TOKENS", "beta-token")
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    main.app.state.beta_caps["expand"] = 1
    for _ in range(3):
        assert ai_client.post("/expand", headers={"Authorization": "Bearer beta-token"}).status_code == 200
    assert beta_ledger("expand") == []


# --- entitlement ---------------------------------------------------------------


def test_plus_gets_plus_caps_and_shares_images(client):
    user = new_user()
    add_subscription(user)
    add_usage(user, "chat", n=5)
    assert reserve(client, user, "chat").status_code == 200
    add_usage(user, "image_generate", n=60)
    add_usage(user, "image_edit", n=39)
    assert reserve(client, user, "image_edit").status_code == 200
    r = reserve(client, user, "image_generate")
    assert r.status_code == 429 and r.json()["plan"] == "plus" and r.json()["limit"] == 100


def test_sandbox_plus_has_its_own_lower_caps(client):
    user = new_user()
    add_subscription(user, environment="Sandbox")
    add_usage(user, "image_generate", n=9)
    assert reserve(client, user, "image_edit").status_code == 200
    r = reserve(client, user, "image_generate")
    assert r.status_code == 429 and r.json()["limit"] == 10
    add_usage(user, "chat", n=30)
    r = reserve(client, user, "chat")
    assert r.status_code == 429 and r.json()["plan"] == "plus" and r.json()["limit"] == 30
    assert reserve(client, user, "expand").status_code == 200
    assert run_sql("SELECT environment FROM ai_usage WHERE feature = 'expand'")[0][0] == "Sandbox"


def test_signed_in_mood_is_thirty_per_day(client):
    user = new_user()
    add_usage(user, "mood", n=29)
    assert reserve(client, user, "mood").status_code == 200
    assert reserve(client, user, "mood").status_code == 429


def test_grace_period_is_still_plus(client):
    user = new_user()
    add_subscription(user, expires_in=-dt.timedelta(days=1), grace_in=dt.timedelta(days=3))
    add_usage(user, "photo_push", n=1, ago=dt.timedelta(days=2))
    assert reserve(client, user, "photo_push").status_code == 200


@pytest.mark.parametrize(
    "kw",
    [
        {"expires_in": -dt.timedelta(minutes=1)},
        {"expires_in": -dt.timedelta(days=3), "grace_in": -dt.timedelta(days=1)},
        {"revoked": True},
    ],
    ids=["expired", "grace-over", "refunded"],
)
def test_expired_or_refunded_is_free(client, kw):
    user = new_user()
    add_subscription(user, **kw)
    add_usage(user, "chat", n=5)
    r = reserve(client, user, "chat")
    assert r.status_code == 429 and r.json()["plan"] == "free"


def test_another_users_subscription_does_not_count(client):
    user = new_user()
    add_subscription(new_user())
    add_usage(user, "chat", n=5)
    assert reserve(client, user, "chat").status_code == 429


def test_production_wins_over_sandbox(client):
    user = new_user()
    add_subscription(user, environment="Sandbox")
    add_subscription(user, environment="Production")
    add_usage(user, "image_generate", n=10)
    assert reserve(client, user, "image_generate").status_code == 200


# --- settle --------------------------------------------------------------------


def test_settle_records_cost_and_failed_is_free(client):
    user = new_user()
    ok_id, failed_id = uuid.uuid4(), uuid.uuid4()
    reserve(client, user, "image_generate", ok_id)
    reserve(client, user, "image_generate", failed_id)
    assert settle(client, ok_id, "ok").json() == {"status": "ok"}
    assert settle(client, failed_id, "failed").json() == {"status": "failed"}
    rows = run_sql("SELECT request_id, status, cost_usd FROM ai_usage")
    assert {(r.request_id, r.status, str(r.cost_usd)) for r in rows} == {
        (ok_id, "ok", "0.040000"),
        (failed_id, "failed", "0.000000"),
    }


def test_settle_only_changes_a_pending_row(client):
    user = new_user()
    request_id = uuid.uuid4()
    reserve(client, user, "chat", request_id)
    settle(client, request_id, "ok")
    assert settle(client, request_id, "failed").json() == {"status": "ok"}
    assert [r.status for r in ledger(user)] == ["ok"]


def test_settle_unknown_request_is_404(client):
    assert settle(client, uuid.uuid4(), "ok").status_code == 404


# --- /me/usage -----------------------------------------------------------------


def test_me_usage_reports_remaining_and_resets(client):
    user = new_user()
    add_usage(user, "chat", n=2, ago=dt.timedelta(hours=1))
    add_usage(user, "expand", n=3, status="failed")
    token = main.app.state.signer.issue(user, dt.datetime.now(dt.timezone.utc))
    r = client.get("/me/usage", headers={"Authorization": "Bearer " + token})
    assert r.status_code == 200
    body = r.json()
    assert body["plan"] == "free" and body["environment"] == "Production"
    assert set(body["features"]) == quotas.METERED_FEATURES
    chat = body["features"]["chat"]
    assert (chat["limit"], chat["used"], chat["remaining"], chat["window"]) == (5, 2, 3, "rolling_24h")
    assert chat["resets_at"] is not None
    assert body["features"]["expand"]["used"] == 0 and body["features"]["expand"]["resets_at"] is None
    assert body["features"]["image_generate"]["window"] == "utc_month"


def test_me_usage_needs_a_token(client):
    assert client.get("/me/usage").status_code == 401


# --- ai_auth against this service ------------------------------------------------


def _ai_service():
    app = FastAPI()

    @app.post("/expand")
    async def expand(fail: bool = False):
        if fail:
            raise HTTPException(502, detail="provider failed")
        return {"expanded": "..."}

    @app.post("/describe")
    async def describe():
        return {"description": "..."}

    ai_auth.install(app, metered={"/expand": ai_auth.Metered("expand", model="test-model")})
    return app


@pytest.fixture
def ai_client(client, monkeypatch):
    """An AI service whose gate talks to the real accounts service above."""
    monkeypatch.setattr(ai_auth, "TRANSPORT", client._transport)
    monkeypatch.setattr(ai_auth, "JWKS", ai_auth._Jwks())
    monkeypatch.setenv("ACCOUNTS_INTERNAL_SECRET", INTERNAL_SECRET)
    return TestClient(_ai_service())


def test_ai_gate_meters_against_the_real_ledger(client, ai_client):
    user = new_user()
    token = main.app.state.signer.issue(user, dt.datetime.now(dt.timezone.utc))
    auth = {"Authorization": "Bearer " + token}
    assert ai_client.post("/expand", params={"fail": True}, headers=auth).status_code == 502
    for _ in range(10):
        assert ai_client.post("/expand", headers=auth).status_code == 200
    r = ai_client.post("/expand", headers=auth)
    assert r.status_code == 429
    assert r.json()["reason"] == "quota" and r.json()["feature"] == "expand" and r.json()["resets_at"]
    statuses = [row.status for row in ledger(user)]
    assert statuses == ["failed"] + ["ok"] * 10
    assert run_sql("SELECT DISTINCT model FROM ai_usage")[0][0] == "test-model"


def test_ai_gate_refuses_a_deleted_user_with_a_valid_token(client, ai_client):
    user = new_user(deleting=True)
    token = main.app.state.signer.issue(user, dt.datetime.now(dt.timezone.utc))
    r = ai_client.post("/expand", headers={"Authorization": "Bearer " + token})
    assert r.status_code == 401 and r.json()["reason"] == "unknown_user"


def test_ai_gate_refuses_a_deleted_user_on_unmetered_routes(client, ai_client):
    """DELETE /me cuts off the routes that never reserve too (design 3.2,
    6.1), not only when the access token expires."""
    user = new_user()
    token = main.app.state.signer.issue(user, dt.datetime.now(dt.timezone.utc))
    auth = {"Authorization": "Bearer " + token}
    assert ai_client.post("/describe", headers=auth).status_code == 200
    run_sql("UPDATE users SET deletion_requested_at = now() WHERE id = :u", u=user)
    r = ai_client.post("/describe", headers=auth)
    assert r.status_code == 401 and r.json()["reason"] == "unknown_user"
    assert ledger(user) == []
