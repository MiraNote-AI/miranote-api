"""Reports, blocks, suspension and the moderation tools (collaboration v0,
api #178; design 11, 6.2 routes 19-20, 9.4, decision Q15), against a real
Postgres. The moderation webhook is a fake Discord behind
httpx.MockTransport and R2 is tests/fake_r2.py, so nothing leaves the
process.

sharing_safety, sharing_webhook and sharing_admin are imported only inside
the tests and fixtures that call them, so on a branch without them each
test fails on its own."""

from __future__ import annotations

import asyncio
import datetime as dt
import io
import json
import logging
import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.pool import NullPool

import db
import main
import purge
from tests import fake_r2
from tests.conftest import TEST_URL, run_sql
from tests.test_delete import run_purge
from tests.test_sharing import (  # noqa: F401 -- client is a fixture
    NOT_FOUND,
    Clock,
    add_link_row,
    add_named_user,
    add_row,
    auth,
    client,
    create,
    feed,
    flip,
    join,
    party,
    path,
    preview,
    race,
    reason,
    roles,
    token_for,
)
from tests.test_sharing_pages import (  # noqa: F401 -- r2 is a fixture
    SHA,
    item,
    make_doc,
    own_page,
    page_row,
    queued,
    r2,
    save,
    upload,
)
from tests.test_usage import new_user

WEBHOOK_URL = "https://discord.invalid/api/webhooks/1234567890/test-webhook-token-xyzzy"
WEBHOOK_TOKEN = "test-webhook-token-xyzzy"
SUSPENDED = {"reason": "suspended", "detail": "Your sharing is suspended."}
POC_DIR = Path(__file__).resolve().parent.parent


# --- the fake Discord ----------------------------------------------------------------------


class FakeDiscord:
    """A Discord webhook: records each request, and how many reports were
    committed when it came (the post must follow the commit). Answers 204,
    or the next of `answers` (a status code or an exception to raise)."""

    def __init__(self):
        self.requests = []
        self.committed_at_post = []
        self.answers = []

    async def __call__(self, request):
        self.requests.append(request)
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            async with engine.connect() as conn:
                self.committed_at_post.append(
                    (await conn.execute(text("SELECT count(*) FROM shared_reports"))).scalar_one()
                )
        finally:
            await engine.dispose()
        answer = self.answers.pop(0) if self.answers else 204
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer)

    def bodies(self):
        return [json.loads(r.content) for r in self.requests]


def webhook_for(fake):
    import sharing_webhook

    return sharing_webhook.ReportWebhook(WEBHOOK_URL, httpx.MockTransport(fake))


@pytest.fixture
def discord(client):
    """The app's moderation webhook, pointed at a FakeDiscord."""
    fake = FakeDiscord()
    try:
        main.app.state.report_webhook = webhook_for(fake)
    except ImportError:  # a branch without it: the tests fail on their own
        pass
    return fake


@pytest.fixture
def records():
    """Every log record of the service's loggers."""
    got = []

    class Keep(logging.Handler):
        def emit(self, record):
            got.append(record)

    keep = Keep()
    logger = logging.getLogger("accounts")
    logger.addHandler(keep)
    try:
        yield got
    finally:
        logger.removeHandler(keep)


def logged(records):
    formatter = main.JsonFormatter()
    return [json.loads(formatter.format(r)) for r in records]


def with_engine(fn):
    async def run():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            return await fn(engine)
        finally:
            await engine.dispose()

    return asyncio.run(run())


def post_unposted(webhook):
    import sharing_webhook

    return with_engine(lambda engine: sharing_webhook.post_unposted(engine, webhook))


# --- set-up -------------------------------------------------------------------------------


def report(client, user, collection_id, reason="spam", **extra):
    body = {"collection_id": str(collection_id), "reason": reason}
    body.update({k: str(v) if isinstance(v, uuid.UUID) else v for k, v in extra.items()})
    # json.dumps escapes non-ASCII, so a lone surrogate travels escaped (httpx
    # cannot encode one).
    headers = dict(auth(user), **{"Content-Type": "application/json"})
    return client.post("/shared/reports", headers=headers, content=json.dumps(body))


def report_rows():
    return [
        tuple(row)
        for row in run_sql(
            "SELECT id, reporter_id, collection_id, page_id, reported_user_id, reason, note, status, "
            "posted_at IS NOT NULL FROM shared_reports ORDER BY created_at, id"
        )
    ]


def blocks():
    return sorted(tuple(r) for r in run_sql("SELECT blocker_id, blocked_id FROM shared_blocks"))


def suspend(user):
    run_sql("UPDATE shared_profiles SET suspended_at = now() WHERE user_id = :u", u=user)


def everything():
    """Every sharing row a refused request must leave as it was."""
    queries = (
        "SELECT user_id, display_name, suspended_at IS NOT NULL FROM shared_profiles",
        "SELECT id, title, owner_id, seq FROM shared_collections",
        "SELECT collection_id, user_id, role FROM shared_members",
        "SELECT id, collection_id, role, revoked_at IS NOT NULL, join_count FROM shared_links",
        "SELECT id, version, author_id FROM shared_pages",
        "SELECT id, state FROM shared_assets",
        "SELECT collection_id, seq FROM shared_changes",
        "SELECT page_id, user_id FROM shared_presence",
        "SELECT blocker_id, blocked_id FROM shared_blocks",
        "SELECT id, status FROM shared_reports",
        "SELECT r2_key FROM shared_asset_deletions",
    )
    return [sorted(tuple(str(v) for v in row) for row in run_sql(q)) for q in queries]


def page_together(client, user, collection_id):
    page_id = uuid.uuid4()
    r = save(client, user, collection_id, page_id, make_doc(user, [item()]), mode="together")
    assert r.status_code == 201, r.text
    return page_id


# --- 19: reports -------------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["spam", "sexual", "harassment", "violence", "self_harm", "other"])
def test_each_of_the_six_reasons_is_stored_and_answered_202(client, why):
    collection_id, users, _ = party(client)
    r = report(client, users["viewer"], collection_id, why)
    assert r.status_code == 202, r.text
    report_id = uuid.UUID(r.json()["report_id"])
    assert r.json() == {"report_id": str(report_id)}
    assert report_rows() == [(report_id, users["viewer"], collection_id, None, None, why, None, "open", False)]


def test_a_report_names_the_page_the_person_and_the_trimmed_note(client):
    collection_id, users, _ = party(client)
    page_id = own_page(client, users["target"], collection_id)
    r = report(client, users["editor"], collection_id, "harassment", page_id=page_id, user_id=users["target"],
               note="  He keeps posting this.\nTwice,\tsee the page.  ")
    assert r.status_code == 202, r.text
    assert report_rows() == [(
        uuid.UUID(r.json()["report_id"]), users["editor"], collection_id, page_id, users["target"], "harassment",
        "He keeps posting this.\nTwice,\tsee the page.", "open", False,
    )]


@pytest.mark.parametrize("why", ["Spam", "nudity", "self-harm", "", " spam", None, 3, ["spam"], {"r": "spam"}])
def test_a_reason_outside_the_six_is_422_invalid_reason(client, why):
    collection_id, users, _ = party(client)
    r = report(client, users["editor"], collection_id, why)
    assert r.status_code == 422 and reason(r) == "invalid_reason", r.text
    assert report_rows() == []


@pytest.mark.parametrize(
    "note, stored",
    [
        ("a" * 500, "a" * 500),
        ("\u00e9" * 500, "\u00e9" * 500),  # characters, not bytes
        ("  " + "a" * 500 + "\n", "a" * 500),  # trimmed first
        ("line one\nline two\ttab", "line one\nline two\ttab"),
        ("", None),
        ("   ", None),
        (None, None),
    ],
)
def test_a_note_is_at_most_500_characters_trimmed(client, note, stored):
    collection_id, users, _ = party(client)
    r = report(client, users["editor"], collection_id, note=note)
    assert r.status_code == 202, r.text
    assert report_rows()[0][6] == stored


@pytest.mark.parametrize("note", ["a" * 501, "\u00e9" * 501, "nul\x00", "escape\x1b[31m", "\ud800", 5, ["a"]])
def test_a_note_too_long_not_text_or_with_control_characters_is_422_invalid_note(client, note):
    collection_id, users, _ = party(client)
    r = report(client, users["editor"], collection_id, note=note)
    assert r.status_code == 422 and reason(r) == "invalid_note", r.text
    assert report_rows() == []


@pytest.mark.parametrize(
    "role, status, why",
    [("owner", 202, None), ("editor", 202, None), ("viewer", 202, None),
     ("removed", 403, "not_member"), ("stranger", 403, "not_member")],
)
def test_members_may_report_and_others_need_a_link(client, role, status, why):
    collection_id, users, _ = party(client)
    r = report(client, users[role], collection_id)
    assert r.status_code == status, r.text
    if why:
        assert r.json() == {"reason": why, "detail": "You are not a member of this collection."}
        assert report_rows() == []
    else:
        assert len(report_rows()) == 1


def test_a_link_holder_may_report_from_the_join_sheet_while_the_link_works(client):
    collection_id, users, link_id = party(client)
    stranger, removed = users["stranger"], users["removed"]
    other = create(client, users["owner"], "Another")
    other_link = add_link_row(other)
    revoked = add_link_row(collection_id)
    run_sql("UPDATE shared_links SET revoked_at = now() WHERE id = :l", l=revoked)
    expired = add_link_row(collection_id, expires=dt.timedelta(seconds=-1))
    refused = [token_for(other_link), token_for(revoked), token_for(expired), flip(token_for(link_id), 20),
               "not-a-token", ""]
    for token in refused:
        r = report(client, stranger, collection_id, link_token=token)
        assert r.status_code == 403 and reason(r) == "not_member", (token, r.text)
    assert report_rows() == []
    for who in (stranger, removed):
        r = report(client, who, collection_id, "sexual", link_token=token_for(link_id))
        assert r.status_code == 202, r.text
    assert [(row[1], row[5]) for row in report_rows()] == [(stranger, "sexual"), (removed, "sexual")]


def test_an_unknown_collection_page_or_person_is_404_and_a_bad_id_422(client):
    collection_id, users, _ = party(client)
    other = create(client, users["owner"], "Another")
    elsewhere = own_page(client, users["owner"], other)
    editor = users["editor"]
    for r in (
        report(client, editor, uuid.uuid4()),
        report(client, editor, collection_id, page_id=uuid.uuid4()),
        report(client, editor, collection_id, page_id=elsewhere),
        report(client, editor, collection_id, user_id=uuid.uuid4()),
    ):
        assert r.status_code == 404 and r.json() == NOT_FOUND, r.text
    for r in (
        report(client, editor, "not-a-uuid"),
        report(client, editor, collection_id, page_id="x"),
        report(client, editor, collection_id, user_id=17),
        client.post("/shared/reports", headers=auth(editor), json={"reason": "spam"}),
    ):
        assert r.status_code == 422 and reason(r) == "invalid_request", r.text
    assert client.post("/shared/reports", json={"collection_id": str(collection_id), "reason": "spam"}).status_code == 401
    assert report_rows() == []
    # Anyone with an account may be named, in the collection or not.
    assert report(client, editor, collection_id, user_id=users["stranger"]).status_code == 202


def test_20_stored_reports_a_day_per_user_then_429_with_retry_after(client):
    clock = Clock()
    main.app.state.share_limits.reports.clock = clock
    collection_id, users, _ = party(client)
    editor, viewer = users["editor"], users["viewer"]
    for _ in range(3):  # refused reports do not count
        assert report(client, editor, collection_id, "nope").status_code == 422
        assert report(client, editor, uuid.uuid4()).status_code == 404
    for _ in range(20):
        assert report(client, editor, collection_id).status_code == 202
    r = report(client, editor, collection_id)
    assert r.status_code == 429 and r.json() == {"reason": "rate_limited", "detail": "Too many requests; try again later."}
    assert r.headers["Retry-After"] == "86400"
    clock.now += 43200
    assert report(client, editor, collection_id).headers["Retry-After"] == "43200"
    assert report(client, viewer, collection_id).status_code == 202  # per user
    clock.now += 43200
    assert report(client, editor, collection_id).status_code == 202
    assert len(report_rows()) == 22


# --- 19 with the link alone (api #188): the join sheet's report ------------------------------


NOT_MEMBER = {"reason": "not_member", "detail": "You are not a member of this collection."}


def report_by_link(client, user, token, reason="spam", **extra):
    """Route 19 as the join sheet sends it: the link's token, no collection id
    (route 11's preview does not give one)."""
    body = {"reason": reason, "link_token": token}
    body.update({k: str(v) if isinstance(v, uuid.UUID) else v for k, v in extra.items()})
    return client.post("/shared/reports", headers=auth(user), json=body)


def stored(records):
    """(collection_id, user_id, via) of each `shared report stored` line."""
    return [(e["collection_id"], e["user_id"], e["via"]) for e in logged(records) if e["msg"] == "shared report stored"]


def test_a_link_holder_reports_with_the_token_alone_and_it_is_stored_against_the_links_collection(client, records):
    collection_id, users, link_id = party(client)
    other = create(client, users["owner"], "Another")
    elsewhere = own_page(client, users["owner"], other)
    page_id = own_page(client, users["target"], collection_id)
    token = token_for(link_id)
    stranger, removed = users["stranger"], users["removed"]

    r = report_by_link(client, stranger, token, "harassment", page_id=page_id, user_id=users["target"],
                       note="  Twice.\n")
    assert r.status_code == 202, r.text
    first = uuid.UUID(r.json()["report_id"])
    r = report_by_link(client, removed, token, "sexual")
    assert r.status_code == 202, r.text
    second = uuid.UUID(r.json()["report_id"])
    assert report_rows() == [
        (first, stranger, collection_id, page_id, users["target"], "harassment", "Twice.", "open", False),
        (second, removed, collection_id, None, None, "sexual", None, "open", False),
    ]
    assert stored(records) == [(str(collection_id), str(stranger), "link"), (str(collection_id), str(removed), "link")]
    assert token not in json.dumps(logged(records))
    # The page and person checks are the link's collection's, as with both fields.
    assert report_by_link(client, stranger, token, page_id=elsewhere).json() == NOT_FOUND
    assert report_by_link(client, stranger, token, user_id=uuid.uuid4()).json() == NOT_FOUND
    assert len(report_rows()) == 2


def test_a_member_may_report_with_the_token_alone_too(client, records):
    collection_id, users, link_id = party(client)
    create(client, users["owner"], "Another")
    for role in ("owner", "editor", "viewer"):
        r = report_by_link(client, users[role], token_for(link_id))
        assert r.status_code == 202, (role, r.text)
    assert [(row[1], row[2]) for row in report_rows()] == [
        (users["owner"], collection_id), (users["editor"], collection_id), (users["viewer"], collection_id)]
    # `via` says how the reporter may report, as with both fields: a member is a member.
    assert stored(records) == [(str(collection_id), str(users[role]), "member") for role in ("owner", "editor", "viewer")]


def test_a_token_alone_that_does_not_work_is_403_not_member_whatever_the_cause(client):
    collection_id, users, link_id = party(client)
    revoked = add_link_row(collection_id)
    run_sql("UPDATE shared_links SET revoked_at = now() WHERE id = :l", l=revoked)
    expired = add_link_row(collection_id, expires=dt.timedelta(seconds=-1))
    deleted = create(client, users["owner"], "Deleted")
    deleted_link = add_link_row(deleted)
    assert client.delete(path(deleted), headers=auth(users["owner"])).status_code == 204
    good = token_for(link_id)
    refused = {
        "revoked": token_for(revoked),
        "expired": token_for(expired),
        "collection deleted": token_for(deleted_link),
        "another key": token_for(link_id, key="another key"),
        "tampered": flip(good, 20),
        "malformed": "not-a-token",
        "one short": good[:-1],
        "empty": "",
    }
    # A stranger cannot tell one cause from another, and a member without the
    # collection id gets the same answer.
    for who in ("stranger", "owner"):
        for cause, token in refused.items():
            r = report_by_link(client, users[who], token)
            assert (r.status_code, r.json()) == (403, NOT_MEMBER), (who, cause, r.text)
    assert report_rows() == []


def test_without_a_collection_id_or_a_link_token_even_a_member_gets_422_invalid_request(client):
    collection_id, users, _ = party(client)
    owner = users["owner"]
    page_id = own_page(client, owner, collection_id)
    missing = {"reason": "invalid_request", "detail": "body.collection_id: missing"}
    for body in (
        {"reason": "spam"},
        {"reason": "spam", "link_token": None},
        {"reason": "spam", "collection_id": None, "link_token": None},
        {"reason": "spam", "page_id": str(page_id), "user_id": str(users["editor"]), "note": "a note"},
    ):
        r = client.post("/shared/reports", headers=auth(owner), json=body)
        assert (r.status_code, r.json()) == (422, missing), (body, r.text)
    # The reason and the note are still checked first.
    for body, why in (
        ({"reason": "nope"}, "invalid_reason"),
        ({"reason": "spam", "note": 5}, "invalid_note"),
        ({"reason": "nope", "link_token": "not-a-token"}, "invalid_reason"),
        ({"reason": "spam", "note": "nul\x00", "link_token": "not-a-token"}, "invalid_note"),
    ):
        r = client.post("/shared/reports", headers=auth(users["stranger"]), json=body)
        assert r.status_code == 422 and reason(r) == why, (body, r.text)
    assert report_rows() == []


def test_with_both_fields_the_link_must_be_of_that_collection_as_before(client):
    collection_id, users, link_id = party(client)
    other = create(client, users["owner"], "Another")
    other_link = add_link_row(other)
    stranger = users["stranger"]
    assert report(client, stranger, collection_id, link_token=token_for(link_id)).status_code == 202
    # A working link of another collection does not count, and is not used instead.
    r = report(client, stranger, collection_id, link_token=token_for(other_link))
    assert (r.status_code, r.json()) == (403, NOT_MEMBER), r.text
    # An unknown collection id is 404 before the link is looked at.
    r = report(client, stranger, uuid.uuid4(), link_token=token_for(link_id))
    assert (r.status_code, r.json()) == (404, NOT_FOUND), r.text
    assert [(row[1], row[2]) for row in report_rows()] == [(stranger, collection_id)]


def test_reports_by_the_link_alone_share_the_20_a_day_and_refused_ones_do_not_count(client):
    clock = Clock()
    main.app.state.share_limits.reports.clock = clock
    collection_id, users, link_id = party(client)
    stranger, token = users["stranger"], token_for(link_id)
    for _ in range(3):  # refused reports do not count
        assert report_by_link(client, stranger, "not-a-token").status_code == 403
        assert report_by_link(client, stranger, token, "nope").status_code == 422
        assert client.post("/shared/reports", headers=auth(stranger), json={"reason": "spam"}).status_code == 422
    for _ in range(10):
        assert report_by_link(client, stranger, token).status_code == 202
        assert report(client, stranger, collection_id, link_token=token).status_code == 202
    r = report_by_link(client, stranger, token)
    assert (r.status_code, r.json()["reason"], r.headers["Retry-After"]) == (429, "rate_limited", "86400")
    assert report(client, stranger, collection_id, link_token=token).status_code == 429
    clock.now += 86400
    assert report_by_link(client, stranger, token).status_code == 202
    assert len(report_rows()) == 21


def test_the_post_of_a_report_by_the_link_alone_names_the_links_collection(client, discord):
    collection_id, users, link_id = party(client)
    create(client, users["owner"], "Another")
    page_id = own_page(client, users["target"], collection_id)
    r = report_by_link(client, users["stranger"], token_for(link_id), "violence", page_id=page_id, note="see it")
    assert r.status_code == 202, r.text
    report_id = r.json()["report_id"]
    assert discord.bodies() == [{
        "content": "New shared report {r}\nreason: violence\ncollection: {c}\npage: {p}\nnote: yes\n"
                   "Read it with: `python -m sharing_admin show-report {r}`".format(r=report_id, c=collection_id,
                                                                                  p=page_id),
        "allowed_mentions": {"parse": []},
    }]
    assert token_for(link_id) not in discord.requests[0].content.decode()
    assert discord.committed_at_post == [1]
    assert report_rows()[0][8] is True


# --- the moderation webhook ---------------------------------------------------------------


def test_the_webhook_post_holds_ids_the_reason_and_whether_a_note_exists_and_nothing_else(client, discord, r2):
    ann = add_named_user(client, "Ann Markername")
    sam = add_named_user(client, "Sam Markername")
    collection_id = create(client, ann, "Collection Markertitle")
    add_row(collection_id, sam, "editor")
    photo = upload(client, r2, sam, collection_id)
    page_id = uuid.uuid4()
    doc = make_doc(sam, [item(), item("image", photo)], title="Page Markertitle")
    doc["memory"]["items"][0]["content"]["text"]["text"] = "Text Markercontent"
    assert save(client, sam, collection_id, page_id, doc).status_code == 201

    r = report(client, ann, collection_id, "harassment", page_id=page_id, user_id=sam,
               note="Note Markercontent: he wrote it twice")
    assert r.status_code == 202, r.text
    report_id = r.json()["report_id"]
    assert len(discord.requests) == 1
    sent = discord.requests[0]
    assert (sent.method, str(sent.url)) == ("POST", WEBHOOK_URL)
    assert sent.headers["content-type"] == "application/json"
    assert json.loads(sent.content) == {
        "content": "New shared report {r}\nreason: harassment\ncollection: {c}\npage: {p}\nnote: yes\n"
                   "Read it with: `python -m sharing_admin show-report {r}`".format(r=report_id, c=collection_id,
                                                                                  p=page_id),
        "allowed_mentions": {"parse": []},
    }
    raw = sent.content.decode()
    for content in ("Marker", "Ann", "Sam", "twice", "Lisbon", str(ann), str(sam), str(photo), "http", ".jpg",
                    "c/" + str(collection_id)):
        assert content not in raw, content
    assert discord.committed_at_post == [1]  # stored and committed before the post
    assert report_rows()[0][8] is True  # posted_at


def test_a_report_without_page_or_note_says_none_and_no(client, discord):
    collection_id, users, _ = party(client)
    report_id = report(client, users["viewer"], collection_id, "other", user_id=users["editor"]).json()["report_id"]
    assert discord.bodies() == [{
        "content": "New shared report {r}\nreason: other\ncollection: {c}\npage: none\nnote: no\n"
                   "Read it with: `python -m sharing_admin show-report {r}`".format(r=report_id, c=collection_id),
        "allowed_mentions": {"parse": []},
    }]


@pytest.mark.parametrize(
    "failure, error",
    [(500, "status 500"), (429, "status 429"), (404, "status 404"),
     (httpx.ConnectError("cannot reach " + WEBHOOK_URL), "ConnectError"),
     (httpx.ReadTimeout("no answer from " + WEBHOOK_URL), "ReadTimeout")],
)
def test_a_failed_post_keeps_the_report_and_the_hourly_pass_posts_it_once(client, discord, records, failure, error):
    collection_id, users, _ = party(client)
    discord.answers = [failure]
    r = report(client, users["editor"], collection_id, note="a note")
    assert r.status_code == 202, r.text
    report_id = r.json()["report_id"]
    assert [row[8] for row in report_rows()] == [False]

    failed = [e for e in logged(records) if e["msg"] == "shared report post failed"]
    assert failed == [dict(failed[0], report_id=report_id, error=error)]
    assert all(WEBHOOK_TOKEN not in json.dumps(e) for e in logged(records))

    assert post_unposted(main.app.state.report_webhook) == {"shared_reports_posted": 1, "shared_reports_unposted": 0}
    assert len(discord.requests) == 2 and discord.bodies()[0] == discord.bodies()[1]
    assert [row[8] for row in report_rows()] == [True]
    # Posted once: the next pass sends nothing.
    assert post_unposted(main.app.state.report_webhook) == {"shared_reports_posted": 0, "shared_reports_unposted": 0}
    assert len(discord.requests) == 2


def test_the_hourly_pass_posts_oldest_first_and_stops_at_the_first_failure(client, discord):
    collection_id, users, _ = party(client)
    discord.answers = [503, 503, 503]
    ids = [report(client, users["editor"], collection_id, why).json()["report_id"]
           for why in ("spam", "violence", "other")]
    assert len(discord.requests) == 3

    discord.answers = [204, 503]
    assert post_unposted(main.app.state.report_webhook) == {"shared_reports_posted": 1, "shared_reports_unposted": 2}
    assert [b["content"].split("\n")[0] for b in discord.bodies()[3:]] == [
        "New shared report " + ids[0], "New shared report " + ids[1]]

    assert post_unposted(main.app.state.report_webhook) == {"shared_reports_posted": 2, "shared_reports_unposted": 0}
    assert [b["content"].split("\n")[0] for b in discord.bodies()[5:]] == [
        "New shared report " + ids[1], "New shared report " + ids[2]]
    assert [row[8] for row in report_rows()] == [True, True, True]


def test_a_report_whose_row_another_post_holds_is_skipped(client, discord):
    import sharing_webhook

    collection_id, users, _ = party(client)
    discord.answers = [500]
    report_id = uuid.UUID(report(client, users["editor"], collection_id).json()["report_id"])
    hook = main.app.state.report_webhook

    async def run(engine):
        async with engine.connect() as holder:
            tx = await holder.begin()
            await holder.execute(text("SELECT 1 FROM shared_reports WHERE id = :r FOR UPDATE"), {"r": report_id})
            skipped = await sharing_webhook.post_report(engine, hook, report_id)
            await tx.rollback()
        return skipped, await sharing_webhook.post_report(engine, hook, report_id)

    assert with_engine(run) == (None, True)
    assert len(discord.requests) == 2  # the route's failed post and the last one


def test_without_the_setting_reports_are_stored_and_nothing_is_posted(client, records):
    assert main.app.state.report_webhook is None
    collection_id, users, _ = party(client)
    assert report(client, users["editor"], collection_id).status_code == 202
    assert [row[8] for row in report_rows()] == [False]
    assert post_unposted(None) == {"shared_reports_posted": 0, "shared_reports_unposted": 1}
    assert [(e["msg"], e.get("unposted")) for e in logged(records) if "shared reports" in e["msg"]] == [
        ("shared reports wait: report webhook not configured", 1)]


def test_an_error_after_the_answer_is_logged_by_type_and_the_report_kept(client, discord, records, monkeypatch):
    import sharing_webhook

    async def broken(*args):
        raise RuntimeError("a database error quoting a row value: Markervalue")

    monkeypatch.setattr(sharing_webhook, "post_report", broken)
    collection_id, users, _ = party(client)
    r = report(client, users["editor"], collection_id)
    assert r.status_code == 202, r.text
    failed = [e for e in logged(records) if e["msg"] == "shared report post failed"]
    assert [(e["report_id"], e["error"]) for e in failed] == [(r.json()["report_id"], "RuntimeError")]
    assert "Markervalue" not in json.dumps(logged(records))
    assert [row[8] for row in report_rows()] == [False] and discord.requests == []


def test_the_service_posts_to_the_configured_url(monkeypatch, clean_db):
    fake = FakeDiscord()
    monkeypatch.setenv("SHARING_REPORT_WEBHOOK_URL", WEBHOOK_URL)
    monkeypatch.setattr(main, "WEBHOOK_TRANSPORT", httpx.MockTransport(fake))
    with TestClient(main.app) as c:
        assert "xyzzy" not in repr(main.app.state.report_webhook)
        collection_id, users, _ = party(c)
        assert report(c, users["owner"], collection_id).status_code == 202
    assert [str(r.url) for r in fake.requests] == [WEBHOOK_URL]


@pytest.mark.parametrize("url", ["http://discord.invalid/api/webhooks/1/xyzzy", "discord.invalid/xyzzy", "https://"])
def test_a_webhook_url_that_is_not_https_stops_startup_without_quoting_it(monkeypatch, url):
    monkeypatch.setenv("SHARING_REPORT_WEBHOOK_URL", url)
    with pytest.raises(RuntimeError, match="SHARING_REPORT_WEBHOOK_URL is not an https URL") as err:
        with TestClient(main.app):
            pass
    assert "xyzzy" not in str(err.value) and "discord" not in str(err.value)


def test_the_hourly_pass_runs_the_report_posts_as_a_fifth_step(monkeypatch):
    sleeps, done = [], []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise asyncio.CancelledError

    def failing(name):
        async def step(*args):
            done.append((name, args[-1]))
            raise RuntimeError("down")

        return step

    import sharing_webhook

    monkeypatch.setattr(purge.asyncio, "sleep", fake_sleep)
    for name in ("purge_accounts", "delete_expired", "sweep_shared_files", "prune_shared_feed"):
        monkeypatch.setattr(purge, name, failing(name))
    monkeypatch.setattr(sharing_webhook, "post_unposted", failing("post_unposted"))
    hook = object()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(purge.run_forever(None, None, hook))
    assert [name for name, _ in done] == [
        "purge_accounts", "delete_expired", "sweep_shared_files", "prune_shared_feed", "post_unposted"]
    assert done[-1][1] is hook


# --- 20: blocks -----------------------------------------------------------------------------


def test_block_unblock_and_the_list_newest_first(client):
    ann, sam = add_named_user(client, "Ann"), add_named_user(client, "Sam")
    kim = new_user()  # no display name
    assert client.put("/shared/blocks/{}".format(sam), headers=auth(ann)).status_code == 204
    assert client.put("/shared/blocks/{}".format(sam), headers=auth(ann)).status_code == 204  # again
    assert client.put("/shared/blocks/{}".format(kim), headers=auth(ann)).status_code == 204
    assert client.put("/shared/blocks/{}".format(ann), headers=auth(kim)).status_code == 204
    r = client.get("/shared/blocks", headers=auth(ann))
    assert r.status_code == 200
    assert r.json() == {"blocks": [{"user_id": str(kim), "display_name": None},
                                   {"user_id": str(sam), "display_name": "Sam"}]}
    assert client.get("/shared/blocks", headers=auth(sam)).json() == {"blocks": []}
    sync = client.post("/shared/sync", headers=auth(ann), json={"cursors": {}}).json()
    assert sync["blocked_user_ids"] == sorted([str(kim), str(sam)])

    assert client.delete("/shared/blocks/{}".format(sam), headers=auth(ann)).status_code == 204
    assert client.delete("/shared/blocks/{}".format(sam), headers=auth(ann)).status_code == 204  # none: 204
    assert client.delete("/shared/blocks/{}".format(uuid.uuid4()), headers=auth(ann)).status_code == 204
    assert client.get("/shared/blocks", headers=auth(ann)).json() == {
        "blocks": [{"user_id": str(kim), "display_name": None}]}
    assert blocks() == sorted([(ann, kim), (kim, ann)])

    r = client.put("/shared/blocks/{}".format(ann), headers=auth(ann))
    assert r.status_code == 422 and r.json() == {"reason": "invalid_request", "detail": "You can't block yourself."}
    r = client.put("/shared/blocks/{}".format(uuid.uuid4()), headers=auth(ann))
    assert r.status_code == 404 and r.json() == NOT_FOUND
    r = client.put("/shared/blocks/not-a-uuid", headers=auth(ann))
    assert r.status_code == 422 and reason(r) == "invalid_request"
    assert client.put("/shared/blocks/{}".format(sam)).status_code == 401
    assert client.get("/shared/blocks").status_code == 401
    assert blocks() == sorted([(ann, kim), (kim, ann)])


def test_blocking_removes_them_from_every_collection_the_blocker_owns(client, r2, records):
    ann, sam, kim = (add_named_user(client, n) for n in ("Ann", "Sam", "Kim"))
    c1, c2, c3, c4 = (create(client, ann, t) for t in ("One", "Two", "Three", "Four"))
    add_row(c1, sam, "editor")
    add_row(c2, sam, "viewer")
    add_row(c3, sam, "removed")
    elsewhere = create(client, kim, "Kim's")  # Ann and Sam are editors there
    add_row(elsewhere, ann, "editor")
    add_row(elsewhere, sam, "editor")
    photo = upload(client, r2, sam, c1)
    page_id = uuid.uuid4()
    assert save(client, sam, c1, page_id, make_doc(sam, [item("image", photo)])).status_code == 201
    kept = own_page(client, sam, elsewhere)
    before = {c: len(feed(c)) for c in (c1, c2, c3, c4, elsewhere)}

    assert client.put("/shared/blocks/{}".format(sam), headers=auth(ann)).status_code == 204

    assert roles(c1)[sam] == roles(c2)[sam] == roles(c3)[sam] == "removed"
    assert sam not in roles(c4) and roles(elsewhere)[sam] == "editor"
    assert page_row(page_id) is None and queued() == {fake_r2.key(c1, photo)}
    assert page_row(kept) is not None
    new = {c: [(kind, ref) for _, kind, ref in feed(c)[before[c]:]] for c in before}
    assert new == {c1: [("member", sam), ("page", page_id)], c2: [("member", sam)], c3: [], c4: [],
                   elsewhere: []}
    entry = [e for e in logged(records) if e["msg"] == "shared user blocked"]
    assert [e["removed_from"] for e in entry] == [sorted([str(c1), str(c2)])]

    # The owner's block and the removal both keep them out.
    link = add_link_row(c1)
    assert reason(join(client, sam, token_for(link))) == "cannot_join"
    assert client.delete("/shared/blocks/{}".format(sam), headers=auth(ann)).status_code == 204
    assert reason(join(client, sam, token_for(link))) == "cannot_join"  # still removed
    assert client.delete(path(c1, "members", sam), headers=auth(ann)).status_code == 204  # allowed again
    assert join(client, sam, token_for(link)).json() == {"collection_id": str(c1), "role": "editor"}


def test_the_owners_block_refuses_a_join_and_another_members_does_not(client):
    ann, sam, kim, lee = (add_named_user(client, n) for n in ("Ann", "Sam", "Kim", "Lee"))
    collection_id = create(client, ann)
    add_row(collection_id, kim, "editor")
    link = add_link_row(collection_id)
    assert client.put("/shared/blocks/{}".format(sam), headers=auth(ann)).status_code == 204
    assert client.put("/shared/blocks/{}".format(lee), headers=auth(kim)).status_code == 204
    r = join(client, sam, token_for(link))
    assert r.status_code == 403 and r.json() == {"reason": "cannot_join", "detail": "You can't join this collection."}
    assert join(client, lee, token_for(link)).status_code == 200
    assert client.delete("/shared/blocks/{}".format(sam), headers=auth(ann)).status_code == 204
    assert join(client, sam, token_for(link)).status_code == 200


@pytest.mark.parametrize("first", ["join", "block"])
def test_a_block_and_a_join_at_once_leave_them_out_either_way(clean_db, first):
    with TestClient(main.app) as client:
        ann, sam = add_named_user(client, "Ann"), add_named_user(client, "Sam")
        collection_id = create(client, ann)
        link = add_link_row(collection_id)
    joining = ("POST", "/shared/links/{}/join".format(token_for(link)), sam, None)
    blocking = ("PUT", "/shared/blocks/{}".format(sam), ann, None)
    answers = race(collection_id, *((joining, blocking) if first == "join" else (blocking, joining)))
    status = {name: r.status_code for name, r in zip((first, "block" if first == "join" else "join"), answers)}
    if first == "join":  # in, then removed by the block
        assert status == {"join": 200, "block": 204}
        assert roles(collection_id)[sam] == "removed"
    else:  # the join waited and then saw the block
        assert status == {"block": 204, "join": 403}
        assert sam not in roles(collection_id)


# --- suspension -----------------------------------------------------------------------------


def scene(client, r2):
    """Sam, an editor in Ann's collection with an own page and a page made
    together, owns a collection of his own with Kim (editor) and Lee
    (viewer) and a link; Ann has another collection with a link. Then Sam
    is suspended."""
    ann, sam, kim, lee = (add_named_user(client, n) for n in ("Ann", "Sam", "Kim", "Lee"))
    shared = create(client, ann, "Ann's")
    add_row(shared, sam, "editor")
    own = uuid.uuid4()
    photo = upload(client, r2, sam, shared, page_id=own)
    assert save(client, sam, shared, own, make_doc(sam, [item("image", photo)])).status_code == 201
    together = page_together(client, sam, shared)
    mine = create(client, sam, "Sam's")
    add_row(mine, kim, "editor")
    add_row(mine, lee, "viewer")
    mine_link = add_link_row(mine)
    spare = create(client, sam, "Spare")
    other = create(client, ann, "Other")
    other_link = add_link_row(other)
    suspend(sam)
    return SimpleNamespace(ann=ann, sam=sam, kim=kim, lee=lee, shared=shared, own=own, together=together,
                           photo=photo, mine=mine, mine_link=mine_link, spare=spare, other=other,
                           other_link=other_link)


WRITES = {
    "profile": lambda s: ("PUT", "/shared/profile", {"display_name": "Samuel"}),
    "create": lambda s: ("PUT", "/shared/collections/{}".format(uuid.uuid4()), {"title": "New"}),
    "rename": lambda s: ("PUT", "/shared/collections/{}".format(s.mine), {"title": "Renamed"}),
    "role change": lambda s: ("PATCH", path(s.mine, "members", s.lee), {"role": "editor"}),
    "link": lambda s: ("POST", path(s.mine, "links"), {"role": "viewer"}),
    "link reset": lambda s: ("POST", path(s.mine, "links"), {"role": "editor", "reset": True}),
    "join": lambda s: ("POST", "/shared/links/{}/join".format(token_for(s.other_link)), None),
    "page save": lambda s: ("PUT", path(s.shared, "pages", s.own),
                            {"base_version": 1, "mode": "own", "doc": make_doc(s.sam, [item(), item()]),
                             "snapshot_asset_id": None}),
    "new page": lambda s: ("PUT", path(s.shared, "pages", uuid.uuid4()),
                           {"base_version": 0, "mode": "own", "doc": make_doc(s.sam, [item()]),
                            "snapshot_asset_id": None}),
    "presence on": lambda s: ("PUT", path(s.shared, "pages", s.together, "presence"), {"editing": True}),
    "presence off": lambda s: ("PUT", path(s.shared, "pages", s.together, "presence"), {"editing": False}),
    "file": lambda s: ("POST", path(s.shared, "assets"),
                       {"asset_id": str(uuid.uuid4()), "page_id": str(s.own), "kind": "photo",
                        "content_type": "image/jpeg", "byte_size": 1000, "sha256": SHA}),
}


@pytest.mark.parametrize("write", sorted(WRITES))
def test_a_suspended_user_gets_403_suspended_on_every_write_and_join(client, r2, write):
    s = scene(client, r2)
    before = everything()
    method, url, body = WRITES[write](s)
    r = client.request(method, url, headers=auth(s.sam), json=body)
    assert r.status_code == 403 and r.json() == SUSPENDED, r.text
    assert everything() == before
    # The suspension was the only reason: lifted, the same request goes through.
    run_sql("UPDATE shared_profiles SET suspended_at = NULL WHERE user_id = :u", u=s.sam)
    again = client.request(method, url, headers=auth(s.sam), json=body)
    assert again.status_code in (200, 201, 204), again.text


def test_a_suspended_user_can_still_read_sync_report_block_and_leave(client, r2):
    s = scene(client, r2)
    sam = auth(s.sam)
    assert client.get("/shared/profile", headers=sam).json() == {"display_name": "Sam"}
    synced = client.post("/shared/sync", headers=sam, json={"cursors": {}})
    assert synced.status_code == 200
    assert {c["id"] for c in synced.json()["collections"]} == {str(s.shared), str(s.mine), str(s.spare)}
    assert client.get(path(s.shared, "pages", s.own), headers=sam).status_code == 200
    urls = client.post(path(s.shared, "assets", "urls"), headers=sam, json={"asset_ids": [str(s.photo)]})
    assert urls.status_code == 200 and str(s.photo) in urls.json()["urls"]
    assert preview(client, token_for(s.other_link), s.sam).status_code == 200
    assert report(client, s.sam, s.shared, "harassment", user_id=s.ann).status_code == 202
    assert client.put("/shared/blocks/{}".format(s.ann), headers=sam).status_code == 204
    assert client.get("/shared/blocks", headers=sam).json()["blocks"][0]["user_id"] == str(s.ann)
    assert client.delete("/shared/blocks/{}".format(s.ann), headers=sam).status_code == 204
    # What only takes something away: revoke, remove, transfer, delete.
    assert client.delete(path(s.mine, "links", s.mine_link), headers=sam).status_code == 204
    assert client.delete(path(s.mine, "members", s.lee), headers=sam).status_code == 204
    assert client.post(path(s.mine, "owner"), headers=sam, json={"user_id": str(s.kim)}).status_code == 200
    assert client.delete(path(s.mine, "members", s.sam), headers=sam).status_code == 204  # leave
    assert client.delete(path(s.shared, "pages", s.own), headers=sam).status_code == 204
    assert client.delete(path(s.shared, "members", s.sam), headers=sam).status_code == 204  # leave
    assert client.delete("/shared/collections/{}".format(s.spare), headers=sam).status_code == 204
    assert roles(s.mine) == {s.kim: "owner", s.lee: "removed"}
    assert s.sam not in roles(s.shared)
    # Still suspended, and others are not.
    assert client.put("/shared/profile", headers=sam, json={"display_name": "Sam"}).json() == SUSPENDED
    assert client.put("/shared/profile", headers=auth(s.ann), json={"display_name": "Annie"}).status_code == 200


# --- the admin CLI (python -m sharing_admin) ---------------------------------------------------


def admin(*argv, store=None):
    import sharing_admin

    out = io.StringIO()
    code = with_engine(lambda engine: sharing_admin.run([str(a) for a in argv], engine, store, out))
    return code, out.getvalue()


def reported_page(client, r2):
    """Ann's collection; Sam (editor) made a page with a text, a photo and
    a snapshot; Kim reported it with a note."""
    ann, sam, kim = (add_named_user(client, n) for n in ("Ann", "Sam", "Kim"))
    collection_id = create(client, ann, "Lisbon")
    add_row(collection_id, sam, "editor")
    add_row(collection_id, kim, "viewer")
    page_id = uuid.uuid4()
    photo = upload(client, r2, sam, collection_id, page_id=page_id)
    snapshot = upload(client, r2, sam, collection_id, kind="snapshot", page_id=page_id)
    doc = make_doc(sam, [item(), item("image", photo)], title="Tram \u202e28")
    doc["memory"]["items"][0]["content"]["text"]["text"] = 'He said "go"\x1b[31m'
    r = save(client, sam, collection_id, page_id, doc, snapshot=snapshot)
    assert r.status_code == 201, r.text
    note = "Look at the\nsecond photo"
    r = report(client, kim, collection_id, "violence", page_id=page_id, user_id=sam, note=note)
    assert r.status_code == 202, r.text
    return SimpleNamespace(ann=ann, sam=sam, kim=kim, collection_id=collection_id, page_id=page_id, photo=photo,
                           snapshot=snapshot, report_id=uuid.UUID(r.json()["report_id"]), doc=doc)


def test_show_report_prints_the_facts_and_15_minute_urls_of_the_page_files(client, r2):
    s = reported_page(client, r2)
    sent = len(r2.requests)
    code, out = admin("show-report", s.report_id, store=r2.store)
    assert code == 0, out
    lines = out.splitlines()
    head = [line for line in lines if not line.startswith("    https://")]
    assert head[:7] == [
        "report {}".format(s.report_id),
        "  status: open (handled -)",
        "  reason: violence",
        head[3],  # made: <time>
        "  posted to the moderation channel: not yet",
        "  reporter: {}".format(s.kim),
        '  note: "Look at the\\u000asecond photo"',  # one line: control characters escaped
    ]
    assert head[3].startswith("  made: 20")
    assert head[7:11] == [
        'collection {}: "Lisbon", owner {}'.format(s.collection_id, s.ann),
        'reported user {}: name "Sam", role editor, not suspended'.format(s.sam),
        "  their pages in this collection: 1",
        '    page {}: "Tram \\u202e28"'.format(s.page_id),
    ]
    assert head[11].startswith('page {}: "Tram \\u202e28", own, author {}, version 1, updated 20'.format(s.page_id, s.sam))
    assert head[12:14] == [
        '  element 1: "text" by {} "He said \\"go\\"\\u001b[31m"'.format(s.sam),
        '  element 2: "image" by {} file "{}.jpg"'.format(s.sam, str(s.photo).upper()),
    ]
    assert head[14].startswith("files of the page: 2 (GET URLs valid 15 minutes, until 20")
    assert head[15:] == [
        "  file {}: photo image/jpeg 1000 bytes, ready, by {}".format(s.photo, s.sam),
        "  file {}: snapshot image/jpeg 1000 bytes, ready, by {}".format(s.snapshot, s.sam),
    ]
    urls = [line.strip() for line in lines if line.startswith("    https://")]
    assert len(urls) == 2
    for asset_id, url in zip((s.photo, s.snapshot), urls):
        assert url.startswith("{}/{}/{}?".format(fake_r2.ENDPOINT, fake_r2.BUCKET, fake_r2.key(s.collection_id, asset_id)))
        assert "X-Amz-Expires=900&" in url
        assert fake_r2.check_signature(url, "GET", {})
    assert "\x1b" not in out and "\u202e" not in out
    assert fake_r2.SECRET_ACCESS_KEY not in out and TEST_URL not in out
    assert len(r2.requests) == sent  # nothing downloaded, nothing sent to R2
    assert report_rows()[0][7] == "open"  # nothing changed


def test_show_report_without_storage_or_with_the_page_gone(client, r2, capsys):
    s = reported_page(client, r2)
    code, out = admin("show-report", s.report_id)
    assert code == 0
    assert "files of the page: 2 (no URLs: R2 is not configured)" in out and "https://" not in out
    run_sql("DELETE FROM shared_pages WHERE id = :p", p=s.page_id)
    code, out = admin("show-report", s.report_id)
    assert code == 0 and out.splitlines()[-1] == "page {}: gone".format(s.page_id)
    run_sql("DELETE FROM shared_collections WHERE id = :c", c=s.collection_id)
    code, out = admin("show-report", s.report_id)
    assert "collection {}: gone".format(s.collection_id) in out
    unknown = uuid.uuid4()
    assert admin("show-report", unknown) == (1, "")
    assert capsys.readouterr().err == "no report {}\n".format(unknown)


def test_show_link_traces_a_report_emailed_from_the_share_page(client, capsys):
    # The share page's Report (api #179) is an email with the link id only.
    collection_id, users, link_id = party(client)
    first = own_page(client, users["editor"], collection_id)
    second = own_page(client, users["owner"], collection_id)
    code, out = admin("show-link", link_id)
    assert code == 0
    lines = out.splitlines()
    assert lines[0].startswith("link {}: editor, made 20".format(link_id))
    assert lines[0].endswith(", live, 0 join(s)")
    assert lines[1:] == [
        'collection {}: "Lisbon, May", owner {}, 4 member(s), cover none (the newest snapshot)'.format(
            collection_id, users["owner"]),
        "  pages: 2",
        '    page {}: "Tram 28", own, author {}'.format(first, users["editor"]),
        '    page {}: "Tram 28", own, author {}'.format(second, users["owner"]),
    ]
    run_sql("UPDATE shared_links SET revoked_at = now() WHERE id = :l", l=link_id)
    assert ", revoked 20" in admin("show-link", link_id)[1].splitlines()[0]
    unknown = uuid.uuid4()
    assert admin("show-link", unknown) == (1, "")
    assert capsys.readouterr().err == "no link {}\n".format(unknown)


def test_remove_page_deletes_it_as_route_15_does(client, r2, capsys):
    s = reported_page(client, r2)
    run_sql("UPDATE shared_collections SET cover_page_id = :p WHERE id = :c", p=s.page_id, c=s.collection_id)
    seq = len(feed(s.collection_id))
    code, out = admin("remove-page", s.page_id)
    assert code == 0
    assert out == "page {} removed from collection {}: 2 file(s) queued for deletion, change {}\n".format(
        s.page_id, s.collection_id, seq + 2)
    assert page_row(s.page_id) is None
    assert queued() == {fake_r2.key(s.collection_id, s.photo), fake_r2.key(s.collection_id, s.snapshot)}
    assert [(k, r) for _, k, r in feed(s.collection_id)[seq:]] == [("page", s.page_id), ("collection", s.collection_id)]
    assert run_sql("SELECT cover_page_id FROM shared_collections WHERE id = :c", c=s.collection_id) == [(None,)]
    assert admin("remove-page", s.page_id) == (1, "")
    assert capsys.readouterr().err == "no page {}\n".format(s.page_id)


def test_remove_user_content_from_one_collection_or_every_one(client, r2, capsys):
    s = reported_page(client, r2)
    other = create(client, s.ann, "Porto")
    add_row(other, s.sam, "editor")
    elsewhere = own_page(client, s.sam, other)

    code, out = admin("remove-user-content", s.sam, "--collection", s.collection_id)
    assert code == 0
    assert out.splitlines() == [
        "user {}: content removed from collection {}".format(s.sam, s.collection_id),
        "  shared_pages_deleted: 1", "  shared_pages_changed: 0", "  shared_pages_passed: 0",
        "  shared_collections_passed: 0", "  shared_collections_deleted: 0", "  shared_links_revoked: 0",
        "  shared_files_queued: 2", "  memberships unchanged",
    ]
    assert page_row(s.page_id) is None and page_row(elsewhere) is not None
    assert roles(s.collection_id)[s.sam] == "editor"

    code, out = admin("remove-user-content", s.sam)
    assert code == 0
    assert out.splitlines()[:2] == ["user {}: content removed from every collection".format(s.sam),
                                    "  shared_pages_deleted: 1"]
    assert page_row(elsewhere) is None and roles(other)[s.sam] == "editor"

    unknown = uuid.uuid4()
    assert admin("remove-user-content", unknown) == (1, "")
    assert admin("remove-user-content", s.sam, "--collection", unknown) == (1, "")
    assert capsys.readouterr().err == "no account {u}\nno collection {u}\n".format(u=unknown)


def test_suspend_and_unsuspend_a_user_with_and_without_a_name(client, capsys):
    collection_id, users, link_id = party(client)
    named, unnamed = users["editor"], new_user()  # unnamed: owns a collection, never chose a name
    theirs = create(client, unnamed, "No name")

    code, out = admin("suspend-user", named)
    assert code == 0 and out.startswith("user {} suspended at 20".format(named))
    assert out.endswith(": sharing writes and joins now answer 403 suspended\n")
    assert run_sql("SELECT display_name, suspended_at IS NOT NULL FROM shared_profiles WHERE user_id = :u",
                   u=named) == [("Editor", True)]
    code, again = admin("suspend-user", named)
    assert code == 0 and again.startswith("user {} was already suspended since 20".format(named))
    assert again.endswith("; unchanged\n")

    assert admin("suspend-user", unnamed)[0] == 0
    assert run_sql("SELECT display_name, suspended_at IS NOT NULL FROM shared_profiles WHERE user_id = :u",
                   u=unnamed) == [(None, True)]
    r = client.put("/shared/collections/{}".format(theirs), headers=auth(unnamed), json={"title": "Renamed"})
    assert r.status_code == 403 and r.json() == SUSPENDED
    assert client.get("/shared/profile", headers=auth(unnamed)).json() == {"display_name": None}
    assert reason(get_link_as(client, named, collection_id)) == "suspended"

    code, out = admin("unsuspend-user", named)
    assert code == 0 and out.startswith("user {} no longer suspended (was since 20".format(named))
    assert run_sql("SELECT display_name, suspended_at FROM shared_profiles WHERE user_id = :u", u=named) == [
        ("Editor", None)]
    assert get_link_as(client, named, collection_id).status_code == 200
    assert admin("unsuspend-user", unnamed)[0] == 0
    assert run_sql("SELECT count(*) FROM shared_profiles WHERE user_id = :u", u=unnamed) == [(0,)]
    r = client.put("/shared/collections/{}".format(theirs), headers=auth(unnamed), json={"title": "Renamed"})
    assert r.status_code == 200
    assert admin("unsuspend-user", unnamed) == (0, "user {} was not suspended; unchanged\n".format(unnamed))

    unknown = uuid.uuid4()
    assert admin("suspend-user", unknown) == (1, "")
    assert capsys.readouterr().err == "no account {}\n".format(unknown)
    assert run_sql("SELECT count(*) FROM shared_profiles WHERE user_id = :u", u=unknown) == [(0,)]


def get_link_as(client, user, collection_id):
    return client.post(path(collection_id, "links"), headers=auth(user), json={"role": "viewer"})


def test_close_report_marks_it_actioned_or_dismissed(client, capsys):
    collection_id, users, _ = party(client)
    first = uuid.UUID(report(client, users["editor"], collection_id).json()["report_id"])
    second = uuid.UUID(report(client, users["viewer"], collection_id).json()["report_id"])
    code, out = admin("close-report", first, "actioned")
    assert code == 0 and out.startswith("report {}: open -> actioned at 20".format(first))
    code, out = admin("close-report", second, "dismissed")
    assert code == 0 and out.startswith("report {}: open -> dismissed at 20".format(second))
    assert run_sql("SELECT id, status, handled_at IS NOT NULL FROM shared_reports ORDER BY created_at") == [
        (first, "actioned", True), (second, "dismissed", True)]
    unknown = uuid.uuid4()
    assert admin("close-report", unknown, "actioned") == (1, "")
    assert capsys.readouterr().err == "no report {}\n".format(unknown)
    with pytest.raises(SystemExit) as usage:
        admin("close-report", first, "closed")
    assert usage.value.code == 2
    with pytest.raises(SystemExit):
        admin("close-report", "not-a-uuid", "actioned")
    assert run_sql("SELECT status FROM shared_reports WHERE id = :r", r=first) == [("actioned",)]


def test_python_m_sharing_admin_runs_as_a_process_and_prints_no_secret(client):
    collection_id, users, _ = party(client)
    report_id = report(client, users["editor"], collection_id, note="see it").json()["report_id"]
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "DATABASE_URL": TEST_URL}
    run = subprocess.run(
        [sys.executable, "-m", "sharing_admin", "close-report", report_id, "dismissed"],
        cwd=str(POC_DIR), env=env, capture_output=True, text=True, timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("report {}: open -> dismissed at 20".format(report_id))
    assert TEST_URL not in run.stdout + run.stderr
    bad = subprocess.run(
        [sys.executable, "-m", "sharing_admin", "show-report", str(uuid.uuid4())],
        cwd=str(POC_DIR), env=dict(env, DATABASE_URL="postgresql://nobody:s3cret-pw@127.0.0.1:1/none"),
        capture_output=True, text=True, timeout=60,
    )
    assert bad.returncode == 3
    assert bad.stderr.strip().endswith("(nothing was changed)") and "s3cret" not in bad.stdout + bad.stderr


# --- retention (design 9.4) -------------------------------------------------------------------


def test_reports_are_kept_a_year_open_or_closed(clean_db):
    for ago, status in (("1 year 1 day", "open"), ("1 year 1 day", "actioned"), ("11 months", "open"),
                        ("11 months", "dismissed")):
        run_sql(
            "INSERT INTO shared_reports (collection_id, reason, status, created_at) "
            "VALUES (gen_random_uuid(), 'spam', :s, now() - CAST(CAST(:ago AS text) AS interval))",
            s=status, ago=ago,
        )
    assert run_purge()["shared_reports"] == 2
    assert sorted(r[0] for r in run_sql("SELECT status FROM shared_reports")) == ["dismissed", "open"]
    assert run_purge()["shared_reports"] == 0
