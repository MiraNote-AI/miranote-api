"""Account deletion (DELETE /me), Apple's revoke, and the purge and
retention jobs, against a real Postgres. Apple's keys, token and revoke
endpoints are faked through httpx.MockTransport: no network."""

from __future__ import annotations

import asyncio
import datetime as dt
import urllib.parse
import uuid

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from fastapi.testclient import TestClient
from sqlalchemy.pool import NullPool

import apple
import config
import db
import main
import purge
import tokens
from tests.conftest import INTERNAL_SECRET, TEST_URL, new_ec_key_pem, run_sql
from tests.test_auth import BUNDLE_ID, FakeApple, me, refresh, sign_in
from tests.test_sharing_constraints import (
    add_asset,
    add_block,
    add_collection,
    add_link,
    add_member,
    add_page,
    add_presence,
    add_profile,
    add_report,
    add_user,
    count_rows,
)
from tests.test_subscriptions import add_chain, api, configured, fake, row, sync  # noqa: F401 -- fixtures

SIWA_KEY_ID = "SIWAKEY123"
DAY = dt.timedelta(days=1)


class FakeAppleAuth(FakeApple):
    """Adds Apple's /auth/token and /auth/revoke; `token_status` and
    `revoke_status` set what they answer, `token_body` replaces the token
    answer's JSON with raw text."""

    def __init__(self):
        super().__init__()
        self.calls = []
        self.token_status = 200
        self.revoke_status = 200
        self.token_body = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == apple.APPLE_KEYS_URL:
            return super().handler(request)
        form = dict(urllib.parse.parse_qsl(request.content.decode()))
        self.calls.append((url, form))
        if url == apple.APPLE_TOKEN_URL:
            if self.token_body is not None:
                return httpx.Response(self.token_status, text=self.token_body)
            if self.token_status != 200:
                return httpx.Response(self.token_status, json={"error": "invalid_grant"})
            return httpx.Response(200, json={"access_token": "apple-at", "refresh_token": "apple-rt", "id_token": "x"})
        assert url == apple.APPLE_REVOKE_URL
        return httpx.Response(self.revoke_status)


@pytest.fixture
def fake_apple():
    return FakeAppleAuth()


@pytest.fixture
def siwa_key(tmp_path, monkeypatch):
    pem = new_ec_key_pem()
    path = tmp_path / "AuthKey_SIWA.p8"
    path.write_text(pem)
    monkeypatch.setattr(config, "APPLE_SIWA_KEY_PATH", str(path))
    monkeypatch.setattr(config, "APPLE_SIWA_KEY_ID", SIWA_KEY_ID)
    monkeypatch.setattr(apple, "REVOKE_RETRY_SECONDS", 0)
    return pem


@pytest.fixture
def client(clean_db, configured, api, fake_apple, siwa_key, monkeypatch):  # noqa: F811
    monkeypatch.setattr(main, "APPLE_TRANSPORT", httpx.MockTransport(fake_apple.handler))
    with TestClient(main.app) as c:
        c.app.state.appstore.clients = {"Sandbox": api, "Production": api}
        yield c


def delete_me(client, access_token, code="fresh-code"):
    return client.request(
        "DELETE", "/me", headers={"Authorization": "Bearer " + access_token}, json={"authorization_code": code}
    )


def run_purge(now=None):
    async def _run():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            return await purge.run_once(engine, now or dt.datetime.now(dt.timezone.utc))
        finally:
            await engine.dispose()

    return asyncio.run(_run())


def add_usage(user_id, ago=dt.timedelta(hours=1)):
    run_sql(
        "INSERT INTO ai_usage (request_id, user_id, feature, model, units, environment, status, created_at) "
        "VALUES (:r, :u, 'chat', 'm', 1, 'Production', 'ok', now() - CAST(:ago AS interval))",
        r=uuid.uuid4(), u=user_id, ago=ago,
    )


# --- DELETE /me: design 7.1 -------------------------------------------------


def test_delete_revokes_at_apple_ends_every_sign_in_and_purge_keeps_only_pseudonymized_rows(
    client, fake_apple, siwa_key
):
    first = sign_in(client, fake_apple.token()).json()
    second = sign_in(client, fake_apple.token()).json()  # another device
    user = first["user_id"]
    add_chain("7001", user_id=user, linked_ago=40 * DAY)
    add_usage(user)

    r = delete_me(client, first["access_token"])
    assert r.status_code == 200, r.text
    assert r.json() == {"deleted": True, "apple_revoked": True}

    # The fresh code was exchanged, then the refresh token Apple gave back
    # was revoked, both with a client secret signed by our SIWA key.
    (token_url, exchange), (revoke_url, revoke) = fake_apple.calls
    assert token_url == apple.APPLE_TOKEN_URL and revoke_url == apple.APPLE_REVOKE_URL
    assert exchange["code"] == "fresh-code" and exchange["grant_type"] == "authorization_code"
    assert revoke["token"] == "apple-rt" and revoke["token_type_hint"] == "refresh_token"
    public = load_pem_private_key(siwa_key.encode(), password=None).public_key()
    for form in (exchange, revoke):
        assert form["client_id"] == BUNDLE_ID
        assert jwt.get_unverified_header(form["client_secret"])["kid"] == SIWA_KEY_ID
        claims = jwt.decode(form["client_secret"], public, algorithms=["ES256"], audience=apple.APPLE_ISSUER)
        assert claims["iss"] == config.APPLE_TEAM_ID and claims["sub"] == BUNDLE_ID

    # Cut off at once: access tokens, both devices' refresh tokens, the guard.
    assert me(client, first["access_token"]).status_code == 401
    assert me(client, second["access_token"]).status_code == 401
    assert refresh(client, first["refresh_token"]).status_code == 401
    assert refresh(client, second["refresh_token"]).status_code == 401
    assert run_sql("SELECT count(*) FROM sessions WHERE revoked_at IS NULL") == [(0,)]
    reserve = client.post(
        "/usage/reserve",
        headers={"X-Internal-Secret": INTERNAL_SECRET},
        json={"user_id": user, "feature": "chat", "request_id": str(uuid.uuid4())},
    )
    assert reserve.status_code == 401

    counts = run_purge()
    assert counts["users"] == 1
    assert run_sql("SELECT count(*) FROM users") == [(0,)]
    assert run_sql("SELECT count(*) FROM sessions") == [(0,)]
    assert run_sql("SELECT user_id FROM ai_usage") == [(None,)]
    assert row("7001").user_id is None
    # Idempotent: a second run finds nothing more to do.
    assert set(run_purge().values()) == {0}


def test_delete_without_a_siwa_key_still_deletes_and_answers_503(client, fake_apple, monkeypatch):
    monkeypatch.setattr(client.app.state.apple_revoker, "_key_pem", None)
    pair = sign_in(client, fake_apple.token()).json()
    r = delete_me(client, pair["access_token"])
    assert r.status_code == 503
    assert r.json()["deleted"] is True and r.json()["apple_revoked"] is False
    assert "not configured" in r.json()["detail"]
    assert fake_apple.calls == []
    assert run_sql("SELECT deletion_requested_at IS NOT NULL FROM users") == [(True,)]
    assert me(client, pair["access_token"]).status_code == 401


def test_a_refused_code_is_not_retried_and_the_account_is_still_deleted(client, fake_apple):
    pair = sign_in(client, fake_apple.token()).json()
    fake_apple.token_status = 400
    r = delete_me(client, pair["access_token"])
    assert r.status_code == 502 and r.json()["deleted"] is True
    assert len(fake_apple.calls) == 1
    assert me(client, pair["access_token"]).status_code == 401


def test_apple_errors_are_retried_then_given_up(client, fake_apple):
    pair = sign_in(client, fake_apple.token()).json()
    fake_apple.revoke_status = 503
    r = delete_me(client, pair["access_token"])
    assert r.status_code == 502 and r.json()["apple_revoked"] is False
    assert [url for url, _ in fake_apple.calls] == [apple.APPLE_TOKEN_URL] + [apple.APPLE_REVOKE_URL] * 3
    assert run_sql("SELECT deletion_requested_at IS NOT NULL FROM users") == [(True,)]


@pytest.mark.parametrize("breakage", ["unreadable_apple_answer", "unusable_siwa_key"])
def test_any_other_revoke_error_still_answers_deleted(client, fake_apple, monkeypatch, breakage):
    # The account is marked before Apple is asked, so no answer may say it
    # was not deleted: the app (ios #214) shows "could not be deleted" on a
    # 500, and its Try again then gets a 401.
    pair = sign_in(client, fake_apple.token()).json()
    if breakage == "unreadable_apple_answer":
        fake_apple.token_body = "<html>upstream error</html>"
    else:
        # APPLE_SIWA_KEY_PATH names a file that is not an EC private key.
        monkeypatch.setattr(client.app.state.apple_revoker, "_key_pem", "not a key")
    r = delete_me(client, pair["access_token"])
    assert r.status_code == 502, r.text
    assert r.json() == {"deleted": True, "apple_revoked": False, "detail": "Apple did not revoke the sign-in"}
    assert run_sql("SELECT deletion_requested_at IS NOT NULL FROM users") == [(True,)]
    assert me(client, pair["access_token"]).status_code == 401


def test_a_refresh_token_that_outlived_the_delete_is_refused(client, fake_apple):
    # A refresh racing DELETE /me holds its token's row lock, so the delete's
    # revoke waits and then misses the successor the refresh stores: that
    # session stays unrevoked until the purge. It must not refresh.
    pair = sign_in(client, fake_apple.token()).json()
    assert delete_me(client, pair["access_token"]).status_code == 200
    raced = tokens.new_refresh_token()
    run_sql(
        "INSERT INTO sessions (user_id, family_id, token_hash, expires_at) "
        "VALUES (:u, gen_random_uuid(), :h, now() + interval '60 days')",
        u=uuid.UUID(pair["user_id"]), h=tokens.hash_refresh_token(raced),
    )
    assert refresh(client, raced).status_code == 401


def test_delete_needs_the_code_and_a_valid_token(client, fake_apple):
    pair = sign_in(client, fake_apple.token()).json()
    r = client.request("DELETE", "/me", headers={"Authorization": "Bearer " + pair["access_token"]}, json={})
    assert r.status_code == 422
    assert client.request("DELETE", "/me", json={"authorization_code": "c"}).status_code == 401
    assert run_sql("SELECT deletion_requested_at FROM users") == [(None,)]
    assert fake_apple.calls == []


def test_signing_in_again_gives_a_new_account_that_restore_can_give_the_subscription(
    client, fake_apple, fake, api  # noqa: F811
):
    old = sign_in(client, fake_apple.token()).json()
    # Bought in the app while signed in: Apple's transactions carry the old id.
    add_chain("7002", user_id=old["user_id"], linked_ago=40 * DAY)
    assert delete_me(client, old["access_token"]).status_code == 200

    new = sign_in(client, fake_apple.token()).json()
    assert new["user_id"] != old["user_id"]
    assert run_sql("SELECT count(*) FROM users") == [(1,)]
    assert row("7002").user_id is None

    new_id = uuid.UUID(new["user_id"])
    r = sync(client, new_id, fake, "7002", token=uuid.UUID(old["user_id"]))
    assert r.status_code == 200, r.text
    assert r.json()["plan"] == "plus"
    assert row("7002").user_id == new_id
    assert api.tokens == [("7002", str(new_id))]


# --- Retention: design 7.2 ---------------------------------------------------


def test_retention_deletes_only_rows_past_their_period(clean_db):
    live = run_sql("INSERT INTO users (apple_sub, apple_team_id) VALUES ('s', 'T') RETURNING id")[0][0]
    run_sql(
        "INSERT INTO sessions (user_id, family_id, token_hash, expires_at) VALUES "
        "(:u, gen_random_uuid(), 'expired', now() - interval '1 second'), "
        "(:u, gen_random_uuid(), 'valid', now() + interval '1 day')",
        u=live,
    )
    run_sql(
        "INSERT INTO subscriptions (original_transaction_id, user_id, product_id, status, expires_at, "
        "grace_period_expires_at, auto_renew, environment, last_signed_date) VALUES "
        "('old', NULL, 'p', 'expired', now() - interval '14 months', NULL, false, 'Production', now()), "
        "('owned-old', :u, 'p', 'expired', now() - interval '14 months', NULL, false, 'Production', now()), "
        "('in-grace', NULL, 'p', 'expired', now() - interval '14 months', now() - interval '12 months', "
        "false, 'Production', now()), "
        "('recent', NULL, 'p', 'expired', now() - interval '12 months', NULL, false, 'Production', now())",
        u=live,
    )
    run_sql(
        "INSERT INTO app_store_notifications (notification_uuid, type, signed_date, payload, processed_at) VALUES "
        "('old', 'TEST', now(), '{}', now() - interval '13 months'), "
        "('recent', 'TEST', now(), '{}', now() - interval '11 months')"
    )
    add_usage(live, ago=430 * DAY)
    add_usage(None, ago=430 * DAY)
    add_usage(live, ago=360 * DAY)
    run_sql(
        "INSERT INTO app_attest_keys (key_id, public_key, receipt, sign_count, environment, last_used_at) VALUES "
        "('old', '\\x00', '\\x00', 0, 'production', now() - interval '91 days'), "
        "('recent', '\\x00', '\\x00', 0, 'production', now() - interval '89 days')"
    )
    for ago in ("18 months 1 day", "17 months"):
        run_sql(
            "INSERT INTO taste_events (event_id, user_id, session_id, occurred_at, app_version, build, "
            "tz_offset_minutes, event_version, name, surface, item_type, item_id, action) "
            "VALUES (gen_random_uuid(), :u, gen_random_uuid(), now() - CAST(CAST(:ago AS text) AS interval), '1.0', '1', "
            "0, 1, 'font_choice', 'font_picker', 'font', 'serif-02', 'shown')",
            u=live, ago=ago,
        )

    assert run_purge() == dict(
        {
            "users": 0,
            "users_failed": 0,
            "sessions": 1,
            "subscriptions": 2,
            "app_store_notifications": 1,
            "ai_usage": 2,
            "app_attest_keys": 1,
            "taste_events": 1,
            "shared_reports": 0,
        },
        **dict.fromkeys(SHARED_COUNTS, 0),
    )
    assert run_sql("SELECT token_hash FROM sessions") == [("valid",)]
    assert sorted(r[0] for r in run_sql("SELECT original_transaction_id FROM subscriptions")) == ["in-grace", "recent"]
    assert run_sql("SELECT notification_uuid FROM app_store_notifications") == [("recent",)]
    assert run_sql("SELECT count(*) FROM ai_usage") == [(1,)]
    assert run_sql("SELECT key_id FROM app_attest_keys") == [("recent",)]
    assert run_sql("SELECT count(*) FROM taste_events") == [(1,)]
    assert run_sql("SELECT count(*) FROM users") == [(1,)]


def test_the_first_purge_pass_runs_a_minute_after_start_then_hourly(monkeypatch):
    """Not an hour after start (api #123): a restart would otherwise put
    off every marked account by up to another hour."""
    sleeps, runs = [], []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise asyncio.CancelledError

    async def fake_purge_accounts(engine):
        runs.append(len(sleeps))
        return {}

    monkeypatch.setattr(purge.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(purge, "purge_accounts", fake_purge_accounts)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(purge.run_forever(None))
    assert sleeps == [60, 3600, 3600]
    assert runs == [1, 2]


# --- The purge and the sharing tables (api #173, #177) ------------------------


# No cascade from shared_collections.owner_id, shared_pages.author_id or
# shared_assets.uploader_id: the sharing purge (api #177, sharing_purge.py)
# passes collections on and deletes pages and files first.
SHARED_COUNTS = (
    "shared_pages_deleted",
    "shared_pages_changed",
    "shared_pages_passed",
    "shared_collections_passed",
    "shared_collections_deleted",
    "shared_links_revoked",
    "shared_files_queued",
)


def mark_deleted(user_id):
    run_sql("UPDATE users SET deletion_requested_at = now() WHERE id = :u", u=user_id)


def test_purge_deletes_a_user_who_owns_no_shared_rows(clean_db):
    # A member of someone else's collection, with a profile, blocks both
    # ways, a link they made, reports by and about them and presence on a
    # page made together: all of it goes, or keeps its row with their id
    # set to null; the link is revoked (design 9.1).
    owner, leaver = add_user("owner"), add_user("leaver")
    collection = add_collection(owner)
    add_member(collection, owner, "owner")
    add_member(collection, leaver, "editor")
    add_profile(owner, "Ann")
    add_profile(leaver, "Sam")
    add_block(leaver, owner)
    add_block(owner, leaver)
    add_link(collection, "editor", created_by=leaver)
    add_presence(add_page(collection, owner, "together"), leaver)
    add_report(collection, reporter_id=leaver, reported_user_id=owner)
    add_report(collection, reporter_id=owner, reported_user_id=leaver)
    mark_deleted(leaver)

    assert run_purge()["users"] == 1
    assert run_sql("SELECT id FROM users") == [(owner,)]
    for table, column in [
        ("shared_members", "user_id"),
        ("shared_profiles", "user_id"),
        ("shared_presence", "user_id"),
        ("shared_blocks", "blocker_id"),
        ("shared_blocks", "blocked_id"),
        ("shared_links", "created_by"),
        ("shared_reports", "reporter_id"),
        ("shared_reports", "reported_user_id"),
    ]:
        assert count_rows(table, "{} = :u".format(column), u=leaver) == 0, (table, column)
    assert count_rows("shared_links") == 1 and count_rows("shared_reports") == 2
    assert count_rows("shared_links", "revoked_at IS NOT NULL") == 1
    assert count_rows("shared_collections") == 1 and count_rows("shared_pages") == 1
    assert set(run_purge().values()) == {0}


@pytest.mark.parametrize("holds", ["owner_id", "author_id", "uploader_id"])
def test_purge_deletes_a_user_who_owns_a_collection_or_wrote_a_page_or_file(clean_db, holds):
    """Until api #177 the delete of such a user failed on that key, and the
    failure rolled back the whole pass. Now the collection passes to the
    editor and the page or file is deleted first, and both accounts go."""
    owner, writer, other = add_user("owner"), add_user("writer"), add_user("other")
    collection = add_collection(owner)
    add_member(collection, owner, "owner")
    add_member(collection, writer, "editor")
    if holds == "author_id":
        add_page(collection, writer)
    elif holds == "uploader_id":
        add_asset(collection, writer)
    mark_deleted(owner if holds == "owner_id" else writer)
    mark_deleted(other)

    assert run_purge()["users"] == 2
    assert count_rows("users", "deletion_requested_at IS NOT NULL") == 0
    assert run_sql("SELECT owner_id FROM shared_collections") == [(writer if holds == "owner_id" else owner,)]
    assert count_rows("shared_pages") == count_rows("shared_assets") == 0


def test_signing_in_again_purges_a_deleted_account_that_owns_a_collection(client, fake_apple):
    # Signing in again purges the old account first (auth.py), in the
    # sign-in transaction: until api #177 that failed with a 500, every time.
    old = sign_in(client, fake_apple.token()).json()
    add_collection(uuid.UUID(old["user_id"]))
    assert delete_me(client, old["access_token"]).status_code == 200

    new = sign_in(client, fake_apple.token())
    assert new.status_code == 200 and new.json()["user_id"] != old["user_id"]
    assert count_rows("shared_collections") == 0  # no editor: deleted (Q4 A)


def shared_content(owner):
    """A collection the user owns, with an editor who joined, a page and a
    file of each, and a link the user made."""
    editor = add_user("editor")
    collection = add_collection(owner)
    add_member(collection, owner, "owner")
    add_member(collection, editor, "editor")
    mine, theirs = add_page(collection, owner), add_page(collection, editor)
    add_asset(collection, owner, page_id=mine)
    kept = add_asset(collection, editor, page_id=theirs)
    link = add_link(collection, "viewer", created_by=owner)
    return collection, editor, theirs, kept, link


def check_passed_on(collection, editor, theirs, kept, link):
    assert run_sql("SELECT owner_id FROM shared_collections WHERE id = :c", c=collection) == [(editor,)]
    assert run_sql("SELECT user_id, role FROM shared_members WHERE collection_id = :c", c=collection) == [
        (editor, "owner"),
    ]
    assert run_sql("SELECT id FROM shared_pages") == [(theirs,)]
    assert run_sql("SELECT id FROM shared_assets") == [(kept,)]
    assert count_rows("shared_asset_deletions") == 1
    assert count_rows("shared_links", "id = :l AND revoked_at IS NOT NULL", l=link) == 1


def test_delete_me_then_the_purge_passes_an_owned_collection_on_and_takes_the_rest(client, fake_apple):
    # DELETE /me marks the account; what it shared stays until the purge
    # (design 9.1: within the hour), which then runs the sharing purge first.
    pair = sign_in(client, fake_apple.token()).json()
    user = uuid.UUID(pair["user_id"])
    content = shared_content(user)
    assert delete_me(client, pair["access_token"]).status_code == 200
    assert run_sql("SELECT owner_id FROM shared_collections") == [(user,)]

    counts = run_purge()
    assert counts["users"] == 1 and counts["shared_collections_passed"] == 1
    assert counts["shared_pages_deleted"] == 1 and counts["shared_files_queued"] == 1
    assert counts["shared_links_revoked"] == 1
    assert count_rows("users", "id = :u", u=user) == 0
    check_passed_on(*content)


def test_signing_in_again_passes_the_old_accounts_collection_on_and_takes_the_rest(client, fake_apple):
    old = sign_in(client, fake_apple.token()).json()
    content = shared_content(uuid.UUID(old["user_id"]))
    assert delete_me(client, old["access_token"]).status_code == 200

    new = sign_in(client, fake_apple.token())
    assert new.status_code == 200, new.text
    assert new.json()["user_id"] != old["user_id"]
    assert count_rows("users", "id = :u", u=uuid.UUID(old["user_id"])) == 0
    check_passed_on(*content)
