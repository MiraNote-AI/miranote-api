"""Shared pages and files (collaboration v0, api #175; design 2, 4.1-4.3,
6.2 routes 13-18, 6.3-6.5), against a real Postgres, with R2 faked at the
HTTP level (tests/fake_r2.py): nothing leaves the process.

Docs are built here the way the phone writes them (ios SharedPageDoc:
camelCase Memory keys, upper-case uuids, dates with milliseconds and Z).
storage and purge's new functions are used only inside tests, so on a
branch without them each test fails on its own."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import uuid
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import NullPool

import db
import main
import purge
import sharing
from tests import fake_r2
from tests.conftest import TEST_URL, run_sql
from tests.fake_r2 import FakeR2, check_signature, key
from tests.test_sharing import (  # noqa: F401 -- client is a fixture
    NOT_FOUND,
    ROLES,
    Clock,
    add_link_row,
    add_row,
    auth,
    client,
    create,
    feed,
    party,
    path,
    preview,
    race,
    reason,
    token_for,
)
from tests.test_usage import new_user

GB = 1_000_000_000
SHA = "ab" * 32


@pytest.fixture
def r2(client):
    """The app's storage, pointed at a FakeR2."""
    fake = FakeR2()
    try:
        import storage
    except ImportError:  # a branch without it: the tests fail on their own
        return fake
    store = storage.Storage(fake_r2.ENDPOINT, fake_r2.BUCKET, fake_r2.ACCESS_KEY_ID, fake_r2.SECRET_ACCESS_KEY)
    fake.install(store.client)
    fake.store = store
    main.app.state.storage = store
    return fake


# --- the page doc, as the phone writes it ----------------------------------------------


def up(value):
    return str(value).upper()


def file_name(asset_id, ext):
    return "{}.{}".format(up(asset_id), ext) if asset_id else ""


def item(kind="text", asset=None, element_id=None):
    content = {"kind": kind}
    if kind == "text":
        content["text"] = {"text": "Hi", "pointSize": 17, "colorName": "ink"}
    elif kind == "image":
        content["image"] = {"id": up(uuid.uuid4()), "displayName": "Photo", "fileName": file_name(asset, "jpg"),
                            "filterName": "", "frameName": "", "summary": ""}
    elif kind == "sticker":
        content["sticker"] = {"id": up(uuid.uuid4()), "prompt": "cat", "symbolName": "star",
                              "fileName": file_name(asset, "png"), "kind": "sticker"}
    elif kind == "sound":
        content["sound"] = {"id": up(uuid.uuid4()), "duration": 3.5, "note": "", "fileName": file_name(asset, "m4a")}
    return {"id": up(element_id or uuid.uuid4()), "content": content, "position": [120, 340], "size": [170, 220],
            "rotation": 0, "zIndex": 3}


def make_doc(author, items=(), background=None, title="Tram 28", authors=None, date="2026-12-08T09:00:00.000Z"):
    items = list(items)
    return {
        "format": 1,
        "memory": {
            "id": up(uuid.uuid4()), "title": title, "body": "", "createdAt": "2026-12-09T10:30:00.123Z",
            "memoryDate": date, "items": items, "backgroundFileName": file_name(background, "jpg"),
            "backgroundSummary": "", "paper": "blank", "pageColorName": "",
        },
        "authors": authors if authors is not None else {i["id"]: str(author) for i in items},
    }


def photos(author, *assets):
    return make_doc(author, [item("image", a) for a in assets])


def save(client, user, collection_id, page_id, doc, base=0, mode="own", snapshot=None, **extra):
    body = dict({"base_version": base, "mode": mode, "doc": doc,
                 "snapshot_asset_id": str(snapshot) if snapshot else None}, **extra)
    return client.put(path(collection_id, "pages", page_id), headers=auth(user), json=body)


def register(client, user, collection_id, asset_id=None, kind="photo", size=1000, content_type=None, page_id=None):
    asset_id = asset_id or uuid.uuid4()
    content_type = content_type or {"audio": "audio/mp4", "sticker": "image/png"}.get(kind, "image/jpeg")
    return client.post(path(collection_id, "assets"), headers=auth(user), json={
        "asset_id": str(asset_id), "page_id": str(page_id) if page_id else None, "kind": kind,
        "content_type": content_type, "byte_size": size, "sha256": SHA,
    })


def upload(client, r2, user, collection_id, kind="photo", size=1000, page_id=None):
    """Registers a file and PUTs it, as the phone's outbox does."""
    asset_id = uuid.uuid4()
    r = register(client, user, collection_id, asset_id, kind=kind, size=size, page_id=page_id)
    assert r.status_code == 201, r.text
    r2.put(collection_id, asset_id, size)
    return asset_id


def add_asset(collection_id, uploader, size, state="ready", page_id=None, kind="photo"):
    asset_id = uuid.uuid4()
    run_sql(
        "INSERT INTO shared_assets (id, collection_id, page_id, uploader_id, kind, content_type, byte_size, sha256, "
        "state) VALUES (:a, :c, :p, :u, :k, 'image/jpeg', :s, :h, :st)",
        a=asset_id, c=collection_id, p=page_id, u=uploader, k=kind, s=size, h=SHA, st=state,
    )
    return asset_id


def asset(asset_id):
    rows = run_sql(
        "SELECT state, page_id, unreferenced_since IS NOT NULL, byte_size FROM shared_assets WHERE id = :a", a=asset_id
    )
    return tuple(rows[0]) if rows else None


def page_row(page_id):
    rows = run_sql(
        "SELECT version, title, memory_date, author_id, mode, doc, snapshot_asset_id, snapshot_stale, updated_by "
        "FROM shared_pages WHERE id = :p", p=page_id,
    )
    if not rows:
        return None
    row = list(rows[0])
    row[5] = row[5] if isinstance(row[5], dict) else json.loads(row[5])
    return row


def queued():
    return {row[0] for row in run_sql("SELECT r2_key FROM shared_asset_deletions")}


def version(page_id):
    row = page_row(page_id)
    return row[0] if row else None


def own_page(client, user, collection_id, doc=None):
    page_id = uuid.uuid4()
    r = save(client, user, collection_id, page_id, doc or make_doc(user, [item()]))
    assert r.status_code == 201, r.text
    return page_id


def soon(value, delta):
    when = dt.datetime.fromisoformat(value)
    return abs((when - dt.datetime.now(dt.timezone.utc) - delta).total_seconds()) < 30


def sweep(store, now=None):
    async def run():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            return await purge.sweep_shared_files(engine, store, now or dt.datetime.now(dt.timezone.utc))
        finally:
            await engine.dispose()

    return asyncio.run(run())


# --- 13: save a page ----------------------------------------------------------------------


def test_a_save_creates_then_updates_the_page_and_logs_a_change(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    photo = upload(client, r2, editor, collection_id)
    page_id = uuid.uuid4()
    doc = make_doc(editor, [item("image", photo), item()], title="Tram 28")
    seq_before = len(feed(collection_id))
    r = save(client, editor, collection_id, page_id, doc)
    assert r.status_code == 201 and r.json() == {"version": 1, "seq": seq_before + 1}, r.text
    row = page_row(page_id)
    assert row[0:5] == [1, "Tram 28", dt.datetime(2026, 12, 8, 9, tzinfo=dt.timezone.utc), editor, "own"]
    assert row[5] == doc and row[8] == editor  # stored as given, upper-case ids and all
    assert feed(collection_id)[-1] == (seq_before + 1, "page", page_id)
    doc["memory"]["title"] = "Tram 28, again"
    r = save(client, editor, collection_id, page_id, doc, base=1)
    assert r.status_code == 200 and r.json() == {"version": 2, "seq": seq_before + 2}
    assert page_row(page_id)[0:2] == [2, "Tram 28, again"]


def test_a_conflict_answers_the_current_version_and_a_retry_on_it_saves(client):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    page_id = own_page(client, editor, collection_id)
    assert save(client, editor, collection_id, page_id, make_doc(editor, [item()]), base=1).status_code == 200
    stale = make_doc(editor, [item()], title="from the other phone")
    seq = len(feed(collection_id))
    r = save(client, editor, collection_id, page_id, stale, base=1)
    assert r.status_code == 409, r.text
    assert set(r.json()) == {"reason", "detail", "current_version"}
    assert r.json()["reason"] == "version_conflict" and r.json()["current_version"] == 2
    assert version(page_id) == 2 and len(feed(collection_id)) == seq
    # The phone resends the same own page on the current version (ios #324).
    r = save(client, editor, collection_id, page_id, stale, base=r.json()["current_version"])
    assert r.status_code == 200 and r.json()["version"] == 3
    assert page_row(page_id)[1] == "from the other phone"


def test_two_saves_on_one_base_version_give_one_200_and_one_409(clean_db):
    with TestClient(main.app) as client:
        collection_id, users, _ = party(client)
        editor = users["editor"]
        page_id = own_page(client, editor, collection_id)
    body = {"base_version": 1, "mode": "own", "doc": make_doc(editor, [item()]), "snapshot_asset_id": None}
    url = path(collection_id, "pages", page_id)
    answers = race(collection_id, ("PUT", url, editor, body), ("PUT", url, editor, body))
    assert [r.status_code for r in answers] == [200, 409], [r.text for r in answers]
    assert answers[1].json()["current_version"] == 2
    assert version(page_id) == 2


def test_a_save_of_a_page_that_is_gone_is_404_and_mode_is_kept(client):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    r = save(client, editor, collection_id, uuid.uuid4(), make_doc(editor), base=3)
    assert r.status_code == 404 and r.json() == NOT_FOUND
    page_id = own_page(client, editor, collection_id)
    r = save(client, editor, collection_id, page_id, make_doc(editor), base=1, mode="together")
    assert r.status_code == 409 and reason(r) == "mode_mismatch"
    other, _, _ = party(client)
    r = save(client, editor, other, page_id, make_doc(editor), base=1)
    assert r.status_code in (403, 404)  # another collection's page id: never written there
    assert version(page_id) == 1


def _bad_docs(user):
    def edit(change):
        doc = make_doc(user, [item()])
        change(doc)
        return doc

    element = item("image", uuid.uuid4())
    element["content"]["image"]["fileName"] = "photo.jpg"
    no_zone = make_doc(user, date="2026-12-08T09:00:00.000")
    return {
        "format 2": edit(lambda d: d.update(format=2)),
        "format text": edit(lambda d: d.update(format="1")),
        "format true": edit(lambda d: d.update(format=True)),
        "no memory": edit(lambda d: d.pop("memory")),
        "isDraft": edit(lambda d: d["memory"].update(isDraft=False)),
        "hasBeenSaved": edit(lambda d: d["memory"].update(hasBeenSaved=True)),
        "savedAt": edit(lambda d: d["memory"].update(savedAt="2026-12-09T10:30:00.123Z")),
        "title not text": edit(lambda d: d["memory"].update(title=None)),
        "no memoryDate": edit(lambda d: d["memory"].pop("memoryDate")),
        "memoryDate no zone": no_zone,
        "memoryDate not a date": edit(lambda d: d["memory"].update(memoryDate="yesterday")),
        "items not a list": edit(lambda d: d["memory"].update(items={})),
        "item id not a uuid": edit(lambda d: d["memory"]["items"][0].update(id="51A0")),
        "item id twice": edit(lambda d: d["memory"]["items"].append(dict(d["memory"]["items"][0]))),
        "unknown kind": edit(lambda d: d["memory"]["items"][0]["content"].update(kind="drawing")),
        "kind not text": edit(lambda d: d["memory"]["items"][0]["content"].update(kind=["image"])),
        "image without payload": edit(lambda d: d["memory"]["items"][0].update(content={"kind": "image"})),
        "file name not <asset_id>.<ext>": make_doc(user, [element]),
        "backdrop name": edit(lambda d: d["memory"].update(backgroundFileName="sky.jpg")),
        "authors not an object": edit(lambda d: d.update(authors=[])),
        "author not a uuid": edit(lambda d: d.update(authors={k: "Ann" for k in d["authors"]})),
        "NUL in text": edit(lambda d: d["memory"].update(body="a\u0000b")),
    }


@pytest.mark.parametrize("case", sorted(_bad_docs(uuid.uuid4())))
def test_a_doc_that_breaks_design_4_2_is_422_invalid_doc(client, case):
    collection_id, users, _ = party(client)
    doc = _bad_docs(users["editor"])[case]
    r = save(client, users["editor"], collection_id, uuid.uuid4(), doc)
    assert r.status_code == 422 and reason(r) == "invalid_doc", r.text
    assert run_sql("SELECT count(*) FROM shared_pages") == [(0,)]


@pytest.mark.parametrize(
    "body",
    [
        {"base_version": -1, "mode": "own"},
        {"base_version": "0", "mode": "own"},
        {"base_version": 0, "mode": "shared"},
        {"base_version": 0, "mode": "own", "doc": "page"},
        {"base_version": 0, "mode": "own", "snapshot_asset_id": "not-a-uuid"},
        {"base_version": 0, "mode": "own", "snapshot_stale": "yes"},
    ],
)
def test_a_body_that_does_not_parse_is_422_invalid_request(client, body):
    collection_id, users, _ = party(client)
    body = dict({"doc": make_doc(users["editor"])}, **body)
    r = client.put(path(collection_id, "pages", uuid.uuid4()), headers=auth(users["editor"]), json=body)
    assert r.status_code == 422 and reason(r) == "invalid_request", r.text
    assert "page" not in r.json()["detail"]  # where and what kind, not the input


def test_json_that_does_not_parse_or_holds_nan_is_422_invalid_request(client):
    collection_id, users, _ = party(client)
    headers = dict(auth(users["editor"]), **{"Content-Type": "application/json"})
    url = path(collection_id, "pages", uuid.uuid4())
    doc = json.dumps(make_doc(users["editor"], [item()]))
    assert '"rotation": 0' in doc
    for raw in ("{", '{"base_version": 0, "mode": "own", "doc": ' + doc.replace('"rotation": 0', '"rotation": NaN') + "}"):
        r = client.put(url, headers=headers, content=raw)
        assert r.status_code == 422 and reason(r) == "invalid_request", r.text


def test_the_doc_is_at_most_256_kb_and_the_body_1_mb(client):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    doc = make_doc(editor, [item()])
    doc["memory"]["body"] = ""
    size = len(json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode())
    doc["memory"]["body"] = "x" * (256_000 - size)
    assert save(client, editor, collection_id, uuid.uuid4(), doc).status_code == 201
    doc["memory"]["body"] += "é"  # two bytes: one over
    r = save(client, editor, collection_id, uuid.uuid4(), doc)
    assert r.status_code == 413 and reason(r) == "doc_too_large"
    padded = '{"base_version": 0, "mode": "own", "doc": {}' + " " * 1_000_000 + "}"
    r = client.put(path(collection_id, "pages", uuid.uuid4()), content=padded,
                   headers=dict(auth(editor), **{"Content-Type": "application/json"}))
    assert r.status_code == 413 and reason(r) == "doc_too_large"


def test_a_page_holds_200_elements(client):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    assert save(client, editor, collection_id, uuid.uuid4(), make_doc(editor, [item() for _ in range(200)])).status_code == 201
    r = save(client, editor, collection_id, uuid.uuid4(), make_doc(editor, [item() for _ in range(201)]))
    assert r.status_code == 422 and reason(r) == "invalid_doc"


@pytest.mark.parametrize(
    "stamp, expected",
    [
        ("2026-12-08T09:00:00.123Z", dt.datetime(2026, 12, 8, 9, 0, 0, 123000, tzinfo=dt.timezone.utc)),
        ("2026-12-08T09:00:00Z", dt.datetime(2026, 12, 8, 9, tzinfo=dt.timezone.utc)),
        ("2026-12-08T10:00:00.123456789+01:00", dt.datetime(2026, 12, 8, 9, 0, 0, 123456, tzinfo=dt.timezone.utc)),
        ("2026-12-08T09:00:00+00:00", dt.datetime(2026, 12, 8, 9, tzinfo=dt.timezone.utc)),
    ],
)
def test_memory_date_is_read_from_the_phone_and_isoformat_spellings(client, stamp, expected):
    collection_id, users, _ = party(client)
    page_id = uuid.uuid4()
    assert save(client, users["editor"], collection_id, page_id, make_doc(users["editor"], date=stamp)).status_code == 201
    assert page_row(page_id)[2] == expected


def test_uuids_are_read_in_either_case(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    photo = upload(client, r2, editor, collection_id)
    doc = make_doc(editor, [item("image", photo)])
    doc["memory"]["items"][0]["content"]["image"]["fileName"] = "{}.jpg".format(str(photo).lower())
    doc["authors"] = {k.lower(): str(editor).upper() for k in doc["authors"]}
    r = client.put(path(collection_id, "pages", up(uuid.uuid4())), headers=auth(editor),
                   json={"base_version": 0, "mode": "own", "doc": doc, "snapshot_asset_id": None})
    assert r.status_code == 201, r.text


def test_the_page_limit_is_1000_per_collection(client):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    run_sql(
        "INSERT INTO shared_pages (id, collection_id, author_id, mode, title, memory_date, doc) "
        "SELECT gen_random_uuid(), :c, :u, 'own', '', now(), '{}' FROM generate_series(1, 998)",
        c=collection_id, u=editor,
    )
    last = own_page(client, editor, collection_id)  # the 999th
    assert save(client, editor, collection_id, uuid.uuid4(), make_doc(editor)).status_code == 201  # 1,000th
    r = save(client, editor, collection_id, uuid.uuid4(), make_doc(editor))
    assert r.status_code == 409 and reason(r) == "page_limit"
    assert save(client, editor, collection_id, last, make_doc(editor, [item()]), base=1).status_code == 200


# --- 13: files in the doc -------------------------------------------------------------------


def test_a_pending_file_is_headed_once_made_ready_and_claimed_by_the_page(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    photo, clip = upload(client, r2, editor, collection_id), upload(client, r2, editor, collection_id, kind="audio")
    backdrop = upload(client, r2, editor, collection_id, kind="backdrop")
    assert asset(photo)[0] == "pending" and r2.requests == []  # registering signs locally
    page_id = uuid.uuid4()
    doc = make_doc(editor, [item("image", photo), item("sound", clip)], background=backdrop)
    assert save(client, editor, collection_id, page_id, doc).status_code == 201
    assert sorted(r2.calls("HEAD")) == sorted(
        "/{}/{}".format(fake_r2.BUCKET, key(collection_id, a)) for a in (photo, clip, backdrop)
    )
    for a in (photo, clip, backdrop):
        assert asset(a)[:3] == ("ready", page_id, False)
    assert save(client, editor, collection_id, page_id, doc, base=1).status_code == 200
    assert len(r2.calls("HEAD")) == 3  # ready files are not checked again


def test_a_file_not_uploaded_or_of_another_size_is_422_asset_missing(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    missing = uuid.uuid4()
    assert register(client, editor, collection_id, missing).status_code == 201  # never PUT
    wrong = upload(client, r2, editor, collection_id, size=1000)
    r2.objects[key(collection_id, wrong)] = 999
    page_id = own_page(client, editor, collection_id)
    seq = len(feed(collection_id))
    for bad in (missing, wrong):
        r = save(client, editor, collection_id, page_id, photos(editor, bad), base=1)
        assert r.status_code == 422 and reason(r) == "asset_missing", r.text
        assert asset(bad)[0] == "pending"
    assert version(page_id) == 1 and len(feed(collection_id)) == seq


def test_a_file_of_another_collection_or_page_or_none_is_422_asset_missing(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    elsewhere = create(client, editor, "Elsewhere")
    theirs = upload(client, r2, editor, elsewhere)
    first = own_page(client, editor, collection_id)
    claimed = upload(client, r2, editor, collection_id)
    assert save(client, editor, collection_id, first, photos(editor, claimed), base=1).status_code == 200
    for bad in (theirs, claimed, uuid.uuid4()):
        r = save(client, editor, collection_id, uuid.uuid4(), photos(editor, bad))
        assert r.status_code == 422 and reason(r) == "asset_missing", r.text
    assert asset(theirs)[:2] == ("pending", None)


def test_a_snapshot_must_be_a_snapshot_file_and_stale_is_kept(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    photo = upload(client, r2, editor, collection_id)
    r = save(client, editor, collection_id, uuid.uuid4(), make_doc(editor), snapshot=photo)
    assert r.status_code == 422 and reason(r) == "asset_missing"
    snap = upload(client, r2, editor, collection_id, kind="snapshot")
    page_id = uuid.uuid4()
    assert save(client, editor, collection_id, page_id, make_doc(editor), snapshot=snap, snapshot_stale=True).status_code == 201
    assert page_row(page_id)[6:8] == [snap, True] and asset(snap)[:2] == ("ready", page_id)


def test_files_a_save_drops_are_marked_and_a_later_save_clears_the_mark(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    page_id = uuid.uuid4()
    a, b = upload(client, r2, editor, collection_id, page_id=page_id), upload(client, r2, editor, collection_id)
    waiting = upload(client, r2, editor, collection_id, page_id=page_id)  # registered for the page, not saved yet
    assert save(client, editor, collection_id, page_id, photos(editor, a, b)).status_code == 201
    assert asset(a)[2] is False and asset(b)[2] is False
    assert save(client, editor, collection_id, page_id, photos(editor, a), base=1).status_code == 200
    assert asset(a)[2] is False and asset(b)[2] is True and asset(waiting)[:3] == ("pending", page_id, False)
    first_mark = run_sql("SELECT unreferenced_since FROM shared_assets WHERE id = :b", b=b)
    assert save(client, editor, collection_id, page_id, photos(editor, a), base=2).status_code == 200
    assert run_sql("SELECT unreferenced_since FROM shared_assets WHERE id = :b", b=b) == first_mark  # kept, not moved
    assert save(client, editor, collection_id, page_id, photos(editor, a, b), base=3).status_code == 200
    assert asset(b)[:3] == ("ready", page_id, False)


def test_a_save_that_must_head_a_file_is_503_when_storage_fails_or_is_missing(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    photo = upload(client, r2, editor, collection_id)
    r2.down = True
    r = save(client, editor, collection_id, uuid.uuid4(), photos(editor, photo))
    assert r.status_code == 503 and reason(r) == "storage_unavailable"
    r2.down = False
    ready_page = uuid.uuid4()
    assert save(client, editor, collection_id, ready_page, photos(editor, photo)).status_code == 201
    pending = upload(client, r2, editor, collection_id)
    main.app.state.storage = None
    r = save(client, editor, collection_id, uuid.uuid4(), photos(editor, pending))
    assert r.status_code == 503 and reason(r) == "storage_unavailable"
    # Ready files need no storage.
    assert save(client, editor, collection_id, ready_page, photos(editor, photo), base=1).status_code == 200


# --- 13: authors (design 4.2) -----------------------------------------------------------


def test_an_own_page_has_its_author_on_every_element_and_no_other_entry(client):
    collection_id, users, _ = party(client)
    editor, other = users["editor"], users["target"]
    one, two = item(), item()
    cases = [
        make_doc(editor, [one, two], authors={one["id"]: str(editor), two["id"]: str(other)}),  # a forged author
        make_doc(editor, [one, two], authors={one["id"]: str(editor)}),  # one missing
        make_doc(editor, [one], authors={one["id"]: str(editor), up(uuid.uuid4()): str(editor)}),  # one too many
    ]
    for doc in cases:
        r = save(client, editor, collection_id, uuid.uuid4(), doc)
        assert r.status_code == 422 and reason(r) == "author_mismatch", r.text
    assert save(client, editor, collection_id, uuid.uuid4(), make_doc(editor, [one, two])).status_code == 201


def test_on_a_page_made_together_new_elements_are_the_savers_and_old_ones_keep_theirs(client):
    collection_id, users, _ = party(client)
    ann, sam = users["editor"], users["target"]
    first = item()
    page_id = uuid.uuid4()
    forged_start = make_doc(ann, [first], authors={first["id"]: str(sam)})
    r = save(client, ann, collection_id, page_id, forged_start, mode="together")
    assert r.status_code == 422 and reason(r) == "author_mismatch"
    assert save(client, ann, collection_id, page_id, make_doc(ann, [first]), mode="together").status_code == 201
    added = item()
    forged = [
        {first["id"]: str(ann), added["id"]: str(ann)},  # Sam's new element said to be Ann's
        {first["id"]: str(sam), added["id"]: str(sam)},  # Ann's element taken over
    ]
    for authors in forged:
        r = save(client, sam, collection_id, page_id, make_doc(sam, [first, added], authors=authors), base=1,
                 mode="together")
        assert r.status_code == 422 and reason(r) == "author_mismatch", r.text
    merged = make_doc(sam, [first, added], authors={first["id"]: str(ann), added["id"]: str(sam)})
    assert save(client, sam, collection_id, page_id, merged, base=1, mode="together").status_code == 200
    row = page_row(page_id)
    assert row[3] == ann and row[8] == sam and row[5]["authors"] == merged["authors"]


# --- 14, 15: read and delete ----------------------------------------------------------------


def test_get_answers_the_page_the_phone_reads(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    snap = upload(client, r2, editor, collection_id, kind="snapshot")
    page_id = uuid.uuid4()
    doc = make_doc(editor, [item()])
    saved = save(client, editor, collection_id, page_id, doc, snapshot=snap).json()
    run_sql("UPDATE shared_collections SET title = title")  # nothing else writes the feed
    r = client.get(path(collection_id, "pages", page_id), headers=auth(users["viewer"]))
    assert r.status_code == 200, r.text
    body = r.json()
    assert {k: body[k] for k in ("id", "seq", "deleted", "mode", "author_id", "version", "doc", "snapshot_asset_id")} == {
        "id": str(page_id), "seq": saved["seq"], "deleted": False, "mode": "own", "author_id": str(editor),
        "version": 1, "doc": doc, "snapshot_asset_id": str(snap),
    }
    assert body["title"] == "Tram 28" and body["memory_date"].startswith("2026-12-08T09:00:00")
    assert client.get(path(collection_id, "pages", uuid.uuid4()), headers=auth(editor)).json() == NOT_FOUND
    other = create(client, users["owner"], "Other")
    assert client.get(path(other, "pages", page_id), headers=auth(users["owner"])).status_code == 404


def test_deleting_a_page_queues_exactly_its_files_and_logs_a_change(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    page_id, other_page = uuid.uuid4(), uuid.uuid4()
    photo, snap = upload(client, r2, editor, collection_id), upload(client, r2, editor, collection_id, kind="snapshot")
    dropped = upload(client, r2, editor, collection_id)
    waiting = upload(client, r2, editor, collection_id, page_id=page_id)
    kept = upload(client, r2, editor, collection_id)
    assert save(client, editor, collection_id, page_id, photos(editor, photo, dropped), snapshot=snap).status_code == 201
    assert save(client, editor, collection_id, page_id, photos(editor, photo), base=1, snapshot=snap).status_code == 200
    assert save(client, editor, collection_id, other_page, photos(editor, kept)).status_code == 201
    run_sql("UPDATE shared_collections SET cover_page_id = :p WHERE id = :c", p=page_id, c=collection_id)
    run_sql("INSERT INTO shared_asset_deletions (r2_key) VALUES (:k)", k=key(collection_id, photo))  # already queued
    seq = len(feed(collection_id))
    r = client.delete(path(collection_id, "pages", page_id), headers=auth(editor))
    assert r.status_code == 204, r.text
    assert queued() == {key(collection_id, a) for a in (photo, snap, dropped, waiting)}
    assert all(asset(a) is None for a in (photo, snap, dropped, waiting)) and asset(kept)[0] == "ready"
    assert page_row(page_id) is None and page_row(other_page) is not None
    assert feed(collection_id)[seq:] == [(seq + 1, "page", page_id), (seq + 2, "collection", collection_id)]
    assert run_sql("SELECT cover_page_id FROM shared_collections WHERE id = :c", c=collection_id) == [(None,)]
    assert client.delete(path(collection_id, "pages", page_id), headers=auth(editor)).status_code == 404
    assert r2.calls("POST") == []  # R2 is the hourly pass's


def test_a_demoted_author_can_no_longer_save_or_delete_their_page(client):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    page_id = own_page(client, editor, collection_id)
    run_sql("UPDATE shared_members SET role = 'viewer' WHERE user_id = :u", u=editor)
    r = save(client, editor, collection_id, page_id, make_doc(editor, [item()]), base=1)
    assert r.status_code == 403 and reason(r) == "forbidden_role"
    r = client.delete(path(collection_id, "pages", page_id), headers=auth(editor))
    assert r.status_code == 403 and reason(r) == "forbidden_role"
    assert version(page_id) == 1


# --- 16: presence -------------------------------------------------------------------------


def test_presence_holds_45_seconds_and_false_deletes_it(client):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    page_id = uuid.uuid4()
    assert save(client, editor, collection_id, page_id, make_doc(editor), mode="together").status_code == 201
    url = path(collection_id, "pages", page_id, "presence")
    for _ in range(2):
        assert client.put(url, headers=auth(editor), json={"editing": True}).status_code == 204
    rows = run_sql("SELECT user_id, until - now() FROM shared_presence WHERE page_id = :p", p=page_id)
    assert len(rows) == 1 and rows[0][0] == editor and 40 < rows[0][1].total_seconds() <= 45
    assert client.put(url, headers=auth(editor), json={"editing": False}).status_code == 204
    assert run_sql("SELECT count(*) FROM shared_presence") == [(0,)]
    r = client.put(path(collection_id, "pages", uuid.uuid4(), "presence"), headers=auth(editor), json={"editing": True})
    assert r.status_code == 404
    r = client.put(url, headers=auth(editor), json={"editing": "yes"})
    assert r.status_code == 422 and reason(r) == "invalid_request"


# --- 17: register a file ------------------------------------------------------------------


def test_registering_answers_201_with_a_presigned_put(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    asset_id, page_id = uuid.uuid4(), uuid.uuid4()
    r = client.post(path(collection_id, "assets"), headers=auth(editor), json={
        "asset_id": up(asset_id), "page_id": up(page_id), "kind": "photo", "content_type": "image/jpeg",
        "byte_size": 123456, "sha256": SHA.upper(),
    })
    assert r.status_code == 201, r.text
    upload_ = r.json()["upload"]
    assert set(r.json()) == {"upload"} and set(upload_) == {"url", "method", "headers", "expires_at"}
    assert upload_["method"] == "PUT"
    assert upload_["headers"] == {"Content-Type": "image/jpeg", "Content-Length": "123456"}
    assert soon(upload_["expires_at"], dt.timedelta(minutes=15))
    assert run_sql(
        "SELECT collection_id, page_id, uploader_id, kind, content_type, byte_size, sha256, state "
        "FROM shared_assets WHERE id = :a", a=asset_id,
    ) == [(collection_id, page_id, editor, "photo", "image/jpeg", 123456, SHA, "pending")]
    assert r2.requests == []


def test_the_presigned_put_signs_method_key_type_length_and_expiry(client, r2):
    collection_id, users, _ = party(client)
    asset_id = uuid.uuid4()
    target = register(client, users["owner"], collection_id, asset_id, kind="audio", size=4321).json()["upload"]
    url = urlsplit(target["url"])
    query = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert "{}://{}".format(url.scheme, url.netloc) == fake_r2.ENDPOINT
    assert url.path == "/{}/c/{}/{}".format(fake_r2.BUCKET, collection_id, asset_id)
    assert query["X-Amz-Algorithm"] == "AWS4-HMAC-SHA256" and query["X-Amz-Expires"] == "900"
    assert query["X-Amz-SignedHeaders"] == "content-length;content-type;host"
    assert query["X-Amz-Credential"].startswith(fake_r2.ACCESS_KEY_ID + "/")
    assert query["X-Amz-Credential"].endswith("/auto/s3/aws4_request")
    assert fake_r2.SECRET_ACCESS_KEY not in target["url"]
    headers = target["headers"]
    assert check_signature(target["url"], "PUT", headers)
    assert not check_signature(target["url"], "PUT", dict(headers, **{"Content-Length": "4322"}))
    assert not check_signature(target["url"], "PUT", dict(headers, **{"Content-Type": "image/jpeg"}))
    assert not check_signature(target["url"], "GET", headers)
    assert not check_signature(target["url"], "PUT", headers, secret="another-secret")


def test_a_ready_file_answers_ready_and_a_pending_one_a_new_url(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    photo = upload(client, r2, editor, collection_id)
    run_sql("UPDATE shared_assets SET created_at = now() - interval '23 hours' WHERE id = :a", a=photo)
    r = register(client, editor, collection_id, photo, size=2000)
    assert r.status_code == 201 and r.json()["upload"]["headers"]["Content-Length"] == "2000"
    assert asset(photo)[3] == 2000
    assert run_sql("SELECT now() - created_at < interval '1 minute' FROM shared_assets WHERE id = :a", a=photo) == [(True,)]
    r2.put(collection_id, photo, 2000)
    assert save(client, editor, collection_id, uuid.uuid4(), photos(editor, photo)).status_code == 201
    r = register(client, users["owner"], collection_id, photo)
    assert r.status_code == 200 and r.json() == {"ready": True}


def test_a_file_id_in_use_elsewhere_or_by_another_uploader_is_409(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    other = create(client, editor, "Other")
    photo = upload(client, r2, editor, collection_id)
    r = register(client, editor, other, photo)
    assert r.status_code == 409 and reason(r) == "asset_conflict"
    r = register(client, users["owner"], collection_id, photo)
    assert r.status_code == 409 and reason(r) == "asset_conflict"
    assert asset(photo)[3] == 1000


def test_registering_a_queued_file_again_takes_it_out_of_the_queue(client, r2):
    collection_id, users, _ = party(client)
    asset_id = uuid.uuid4()
    run_sql("INSERT INTO shared_asset_deletions (r2_key) VALUES (:k)", k=key(collection_id, asset_id))
    assert register(client, users["editor"], collection_id, asset_id).status_code == 201
    assert queued() == set()


@pytest.mark.parametrize("kind, limit", [("photo", 8), ("sticker", 8), ("backdrop", 8), ("audio", 20), ("snapshot", 12)])
def test_each_kind_has_its_size_limit(client, r2, kind, limit):
    collection_id, users, _ = party(client)
    assert register(client, users["editor"], collection_id, kind=kind, size=limit * 1_000_000).status_code == 201
    r = register(client, users["editor"], collection_id, kind=kind, size=limit * 1_000_000 + 1)
    assert r.status_code == 413 and reason(r) == "too_large", r.text


@pytest.mark.parametrize(
    "kind, content_type",
    [("photo", "image/gif"), ("photo", "audio/mp4"), ("sticker", "image/heic"), ("audio", "audio/mpeg"),
     ("audio", "image/png"), ("snapshot", "image/png"), ("video", "image/jpeg"), ("photo", None),
     ("photo", "image/jpeg; charset=binary"), (["photo"], "image/jpeg")],
)
def test_types_outside_the_list_are_422_unsupported_type(client, r2, kind, content_type):
    collection_id, users, _ = party(client)
    r = client.post(path(collection_id, "assets"), headers=auth(users["editor"]), json={
        "asset_id": str(uuid.uuid4()), "kind": kind, "content_type": content_type, "byte_size": 10, "sha256": SHA,
    })
    assert r.status_code == 422 and reason(r) == "unsupported_type", r.text


@pytest.mark.parametrize("kind, content_type", [("photo", "image/png"), ("sticker", "image/jpeg"), ("backdrop", "IMAGE/PNG")])
def test_images_may_be_jpeg_or_png(client, r2, kind, content_type):
    collection_id, users, _ = party(client)
    r = register(client, users["editor"], collection_id, kind=kind, content_type=content_type)
    assert r.status_code == 201 and r.json()["upload"]["headers"]["Content-Type"] == content_type.lower()


@pytest.mark.parametrize(
    "change",
    [{"sha256": "xyz"}, {"sha256": "ab" * 31}, {"byte_size": 0}, {"byte_size": -5}, {"byte_size": True},
     {"byte_size": "10"}, {"asset_id": "A7D2"}],
)
def test_a_registration_that_does_not_parse_is_422_invalid_request(client, r2, change):
    collection_id, users, _ = party(client)
    body = dict({"asset_id": str(uuid.uuid4()), "kind": "photo", "content_type": "image/jpeg", "byte_size": 10,
                 "sha256": SHA}, **change)
    r = client.post(path(collection_id, "assets"), headers=auth(users["editor"]), json=body)
    assert r.status_code == 422 and reason(r) == "invalid_request", r.text


def test_the_quota_is_1_gb_per_uploader_with_pending_files_counted(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    elsewhere = create(client, editor, "Elsewhere")
    add_asset(collection_id, editor, 600_000_000, state="ready")
    add_asset(elsewhere, editor, 399_999_000, state="pending")
    add_asset(collection_id, users["owner"], 900_000_000)  # someone else's
    last = uuid.uuid4()
    assert register(client, editor, collection_id, last, size=1000).status_code == 201  # exactly 1 GB
    assert register(client, editor, collection_id, last, size=1000).status_code == 201  # itself is not counted twice
    r = register(client, editor, collection_id, size=1)
    assert r.status_code == 429, r.text
    assert r.json() == {"reason": "quota_exceeded", "detail": r.json()["detail"], "used": GB, "limit": GB}
    assert "Retry-After" not in r.headers
    r = register(client, editor, collection_id, last, size=1001)  # growing a pending one counts the difference
    assert r.status_code == 429 and r.json()["used"] == GB - 1000
    assert register(client, users["owner"], collection_id, size=1000).status_code == 201


# --- 18: download URLs -------------------------------------------------------------------


def test_urls_are_1_hour_gets_for_ready_files_of_the_collection_only(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    photo, clip = upload(client, r2, editor, collection_id), upload(client, r2, editor, collection_id, kind="audio")
    assert save(client, editor, collection_id, uuid.uuid4(), make_doc(editor, [item("image", photo), item("sound", clip)])).status_code == 201
    pending = upload(client, r2, editor, collection_id)
    elsewhere = create(client, editor, "Elsewhere")
    theirs = add_asset(elsewhere, editor, 10)
    asked = [up(photo), str(clip), str(pending), str(theirs), str(uuid.uuid4()), str(photo)]
    sent = len(r2.requests)
    r = client.post(path(collection_id, "assets", "urls"), headers=auth(users["viewer"]), json={"asset_ids": asked})
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"urls", "expires_at"} and set(r.json()["urls"]) == {str(photo), str(clip)}
    assert soon(r.json()["expires_at"], dt.timedelta(hours=1))
    url = r.json()["urls"][str(photo)]
    query = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
    assert urlsplit(url).path == "/{}/c/{}/{}".format(fake_r2.BUCKET, collection_id, photo)
    assert query["X-Amz-Expires"] == "3600" and query["X-Amz-SignedHeaders"] == "host"
    assert check_signature(url, "GET", {}) and not check_signature(url, "PUT", {})
    assert len(r2.requests) == sent  # signed here, with no call to R2
    r = client.post(path(collection_id, "assets", "urls"), headers=auth(editor),
                    json={"asset_ids": [str(uuid.uuid4()) for _ in range(101)]})
    assert r.status_code == 422 and reason(r) == "invalid_request"
    r = client.post(path(collection_id, "assets", "urls"), headers=auth(editor), json={"asset_ids": []})
    assert r.status_code == 200 and r.json()["urls"] == {}


# --- rights by role (sharing.RIGHTS, design 3) ------------------------------------------------

RIGHT_CASES = {
    # case: (the RIGHTS action, or a rule; the answer when allowed)
    "create_page": ("add_page", 201),
    "save_own_page": ("author", 200),  # the editor's own page: only its author
    "save_together_page": ("edit_together_pages", 200),
    "get_page": ("view", 200),
    "delete_own_page": ("author_or_any", 204),
    "delete_together_page": ("author_or_any", 204),  # the creator, or the owner
    "presence_on": ("edit_together_pages", 204),
    "presence_off": ("view", 204),
    "register_asset": ("add_page", 201),
    "asset_urls": ("view", 200),
}


def _expected(case, role):
    rights = sharing.RIGHTS.get(role)
    if rights is None:
        return 403, "not_member"
    rule, ok = RIGHT_CASES[case]
    if rule == "author":
        allowed = role == "editor" and "edit_own_pages" in rights
    elif rule == "author_or_any":
        allowed = "delete_any_page" in rights or (role == "editor" and "edit_own_pages" in rights)
    else:
        allowed = rule in rights
    return (ok, None) if allowed else (403, "forbidden_role")


def _everything(collection_id):
    return (
        feed(collection_id),
        run_sql("SELECT id, version FROM shared_pages ORDER BY id"),
        run_sql("SELECT id, state FROM shared_assets ORDER BY id"),
        run_sql("SELECT page_id, user_id FROM shared_presence ORDER BY user_id"),
        queued(),
    )


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("case", sorted(RIGHT_CASES))
def test_page_and_file_rights_by_role(client, r2, case, role):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    photo = upload(client, r2, editor, collection_id)
    own_id, together_id = uuid.uuid4(), uuid.uuid4()
    element = item("image", photo)
    assert save(client, editor, collection_id, own_id, make_doc(editor, [element])).status_code == 201
    assert save(client, editor, collection_id, together_id, make_doc(editor, [item()]), mode="together").status_code == 201
    together_doc = page_row(together_id)[5]
    caller = users[role]
    if case == "presence_off":
        run_sql("INSERT INTO shared_presence (page_id, user_id, until) VALUES (:p, :u, now() + interval '45 seconds')",
                p=together_id, u=caller)
    before = _everything(collection_id)
    page = lambda p, *rest: path(collection_id, "pages", p, *rest)  # noqa: E731
    calls = {
        "create_page": lambda: save(client, caller, collection_id, uuid.uuid4(), make_doc(caller, [item()])),
        "save_own_page": lambda: save(client, caller, collection_id, own_id, make_doc(editor, [element]), base=1),
        "save_together_page": lambda: save(client, caller, collection_id, together_id, together_doc, base=1,
                                           mode="together"),
        "get_page": lambda: client.get(page(own_id), headers=auth(caller)),
        "delete_own_page": lambda: client.delete(page(own_id), headers=auth(caller)),
        "delete_together_page": lambda: client.delete(page(together_id), headers=auth(caller)),
        "presence_on": lambda: client.put(page(together_id, "presence"), headers=auth(caller), json={"editing": True}),
        "presence_off": lambda: client.put(page(together_id, "presence"), headers=auth(caller), json={"editing": False}),
        "register_asset": lambda: register(client, caller, collection_id),
        "asset_urls": lambda: client.post(path(collection_id, "assets", "urls"), headers=auth(caller),
                                          json={"asset_ids": [str(photo)]}),
    }
    r = calls[case]()
    status, code = _expected(case, role)
    assert r.status_code == status, (case, role, r.text)
    if code is not None:
        assert reason(r) == code
        assert _everything(collection_id) == before
    elif case == "asset_urls":
        assert set(r.json()["urls"]) == {str(photo)}


def test_page_routes_are_404_for_an_unknown_collection_and_401_without_a_user(client, r2):
    user = new_user()
    unknown = uuid.uuid4()
    page = uuid.uuid4()
    calls = [
        ("PUT", path(unknown, "pages", page), {"base_version": 0, "mode": "own", "doc": make_doc(user)}),
        ("GET", path(unknown, "pages", page), None),
        ("DELETE", path(unknown, "pages", page), None),
        ("PUT", path(unknown, "pages", page, "presence"), {"editing": True}),
        ("POST", path(unknown, "assets"), {"asset_id": str(uuid.uuid4()), "kind": "photo",
                                           "content_type": "image/jpeg", "byte_size": 1, "sha256": SHA}),
        ("POST", path(unknown, "assets", "urls"), {"asset_ids": []}),
    ]
    for method, url, body in calls:
        r = client.request(method, url, headers=auth(user), json=body)
        assert r.status_code == 404 and r.json() == NOT_FOUND, (method, url, r.text)
        assert client.request(method, url, json=body).status_code == 401


# --- limits ---------------------------------------------------------------------------------


def test_60_page_writes_a_minute_per_user_then_429_and_file_registrations_do_not_count(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    clock = Clock()
    main.app.state.share_limits.writes.clock = clock
    page_id = own_page(client, editor, collection_id)  # 1
    presence = path(collection_id, "pages", page_id, "presence")
    for n in range(59):
        assert client.put(presence, headers=auth(editor), json={"editing": n % 2 == 0}).status_code == 204
        assert register(client, editor, collection_id).status_code == 201  # not a write
    for _ in range(3):  # reads do not count
        assert client.get(path(collection_id, "pages", page_id), headers=auth(editor)).status_code == 200
    r = save(client, editor, collection_id, page_id, make_doc(editor, [item()]), base=1)
    assert r.status_code == 429 and reason(r) == "rate_limited" and r.headers["Retry-After"] == "60"
    assert client.delete(path(collection_id, "pages", page_id), headers=auth(editor)).status_code == 429
    assert client.put(presence, headers=auth(editor), json={"editing": False}).status_code == 429
    assert register(client, editor, collection_id).status_code == 201  # still: registrations are not limited
    owner_page = own_page(client, users["owner"], collection_id)  # per user
    assert client.delete(path(collection_id, "pages", owner_page), headers=auth(users["owner"])).status_code == 204
    clock.now += 60
    assert save(client, editor, collection_id, page_id, make_doc(editor, [item()]), base=1).status_code == 200


# --- route 11: the cover --------------------------------------------------------------------


def test_the_preview_cover_is_a_1_hour_get_of_the_cover_or_newest_snapshot(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    token = token_for(add_link_row(collection_id))
    assert preview(client, token).json()["collection"]["cover_url"] is None
    own_page(client, editor, collection_id)  # no snapshot
    assert preview(client, token).json()["collection"]["cover_url"] is None
    first_snap, second_snap = (upload(client, r2, editor, collection_id, kind="snapshot") for _ in range(2))
    first, second = uuid.uuid4(), uuid.uuid4()
    assert save(client, editor, collection_id, first, make_doc(editor), snapshot=first_snap).status_code == 201
    run_sql("UPDATE shared_pages SET created_at = now() - interval '1 day' WHERE id = :p", p=first)
    assert save(client, editor, collection_id, second, make_doc(editor), snapshot=second_snap).status_code == 201
    sent = len(r2.requests)
    url = preview(client, token).json()["collection"]["cover_url"]
    assert urlsplit(url).path == "/{}/c/{}/{}".format(fake_r2.BUCKET, collection_id, second_snap)
    assert parse_qs(urlsplit(url).query)["X-Amz-Expires"] == ["3600"] and check_signature(url, "GET", {})
    run_sql("UPDATE shared_collections SET cover_page_id = :p WHERE id = :c", p=first, c=collection_id)
    url = preview(client, token).json()["collection"]["cover_url"]
    assert urlsplit(url).path.endswith("/{}".format(first_snap))
    main.app.state.storage = None
    assert preview(client, token).json()["collection"]["cover_url"] is None
    assert len(r2.requests) == sent


# --- storage settings ------------------------------------------------------------------------


def test_without_storage_the_file_routes_are_503_and_the_rest_runs(client):
    assert main.app.state.storage is None  # the tests' environment has no R2_* setting
    collection_id, users, _ = party(client)
    editor = users["editor"]
    r = register(client, editor, collection_id)
    assert r.status_code == 503 and r.json() == {
        "reason": "storage_unavailable", "detail": "File storage is not available; try again later."
    }
    r = client.post(path(collection_id, "assets", "urls"), headers=auth(editor), json={"asset_ids": []})
    assert r.status_code == 503 and reason(r) == "storage_unavailable"
    assert client.get("/health").status_code == 200
    assert client.get("/shared/profile", headers=auth(editor)).status_code == 200
    page_id = own_page(client, editor, collection_id)
    assert client.get(path(collection_id, "pages", page_id), headers=auth(editor)).status_code == 200
    assert client.delete(path(collection_id, "pages", page_id), headers=auth(editor)).status_code == 204
    token = token_for(add_link_row(collection_id))
    assert preview(client, token).json()["collection"]["cover_url"] is None


def test_storage_comes_from_the_four_settings(monkeypatch):
    import storage

    settings = {"R2_ENDPOINT": fake_r2.ENDPOINT, "R2_BUCKET": fake_r2.BUCKET,
                "R2_ACCESS_KEY_ID": fake_r2.ACCESS_KEY_ID, "R2_SECRET_ACCESS_KEY": fake_r2.SECRET_ACCESS_KEY}
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    store = storage.from_config()
    assert store is not None and store.bucket == fake_r2.BUCKET
    url, _ = store.presign_put("c/a/b", "image/jpeg", 1)
    assert url.startswith("{}/{}/c/a/b?".format(fake_r2.ENDPOINT, fake_r2.BUCKET))
    for name in settings:
        monkeypatch.setenv(name, "  ")
        assert storage.from_config() is None
        monkeypatch.setenv(name, settings[name])


# --- the hourly pass (design 6.4) --------------------------------------------------------------


def test_the_pass_deletes_queued_keys_and_keeps_one_r2_did_not_confirm(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    page_id = uuid.uuid4()
    files = [upload(client, r2, editor, collection_id) for _ in range(3)]
    assert save(client, editor, collection_id, page_id, photos(editor, *files)).status_code == 201
    assert client.delete(path(collection_id, "pages", page_id), headers=auth(editor)).status_code == 204
    keys = {key(collection_id, a) for a in files}
    assert queued() == keys and set(r2.objects) == keys
    refused = key(collection_id, files[0])
    r2.refuse = {refused}
    counts = sweep(r2.store)
    assert counts["r2_deleted"] == 2 and counts["r2_refused"] == 1 and counts["r2_queued"] == 1
    assert queued() == {refused} and set(r2.objects) == {refused}
    r2.refuse = set()
    assert sweep(r2.store)["r2_deleted"] == 1 and queued() == set() and r2.objects == {}
    assert len(r2.calls("POST")) == 2


def test_the_pass_queues_files_unreferenced_for_7_days_and_pending_for_24_hours(client, r2):
    collection_id, users, _ = party(client)
    editor = users["editor"]
    old_mark, new_mark = add_asset(collection_id, editor, 10), add_asset(collection_id, editor, 10)
    run_sql("UPDATE shared_assets SET unreferenced_since = now() - interval '7 days 1 minute' WHERE id = :a", a=old_mark)
    run_sql("UPDATE shared_assets SET unreferenced_since = now() - interval '6 days 23 hours' WHERE id = :a", a=new_mark)
    old_pending, new_pending = add_asset(collection_id, editor, 10, "pending"), add_asset(collection_id, editor, 10, "pending")
    run_sql("UPDATE shared_assets SET created_at = now() - interval '25 hours' WHERE id = :a", a=old_pending)
    run_sql("UPDATE shared_assets SET created_at = now() - interval '23 hours' WHERE id = :a", a=new_pending)
    in_use = add_asset(collection_id, editor, 10)
    run_sql("UPDATE shared_assets SET created_at = now() - interval '30 days' WHERE id = :a", a=in_use)
    counts = sweep(None)
    assert (counts["shared_files_unreferenced"], counts["shared_files_pending"]) == (1, 1)
    assert counts["r2_deleted"] == 0 and counts["r2_queued"] == 2  # no storage: the queue waits
    assert queued() == {key(collection_id, old_mark), key(collection_id, old_pending)}
    assert [asset(a) is None for a in (old_mark, new_mark, old_pending, new_pending, in_use)] == [
        True, False, True, False, False
    ]
    counts = sweep(r2.store)
    assert counts["r2_deleted"] == 2 and queued() == set()


def test_an_r2_outage_keeps_the_queue_and_does_not_fail_the_pass(client, r2):
    collection_id, users, _ = party(client)
    old = add_asset(collection_id, users["editor"], 10, "pending")
    run_sql("UPDATE shared_assets SET created_at = now() - interval '2 days' WHERE id = :a", a=old)
    run_sql("INSERT INTO shared_asset_deletions (r2_key) VALUES ('c/x/1'), ('c/x/2')")
    r2.down = True
    counts = sweep(r2.store)  # returns: nothing raised
    assert counts["r2_failed_batches"] == 1 and counts["r2_deleted"] == 0
    assert queued() == {"c/x/1", "c/x/2", key(collection_id, old)} and asset(old) is None
    r2.down = False
    assert sweep(r2.store)["r2_deleted"] == 3 and queued() == set()


def test_the_pass_sends_1000_keys_per_delete_and_tries_each_key_once(client, r2):
    run_sql("INSERT INTO shared_asset_deletions (r2_key) SELECT 'c/x/' || lpad(n::text, 5, '0') "
            "FROM generate_series(1, 2500) n")
    r2.refuse = {"c/x/00001", "c/x/02500"}
    counts = sweep(r2.store)
    assert counts["r2_deleted"] == 2498 and counts["r2_refused"] == 2
    assert len(r2.calls("POST")) == 3 and queued() == {"c/x/00001", "c/x/02500"}


QUEUED = {"c/x/1", "c/x/2", "c/x/3"}


def queue_three(r2):
    run_sql("INSERT INTO shared_asset_deletions (r2_key) VALUES ('c/x/1'), ('c/x/2'), ('c/x/3')")
    r2.objects.update({"c/x/1": 10, "c/x/2": 10})  # c/x/3 has no object: gone all the same


class PurgeLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def __enter__(self):
        logging.getLogger("accounts.purge").addHandler(self)
        return self

    def __exit__(self, *exc):
        logging.getLogger("accounts.purge").removeHandler(self)


@pytest.mark.parametrize(
    "status, code", [(501, "NotImplemented"), (400, "InvalidRequest"), (400, "InvalidArgument"), (400, "BadDigest")]
)
def test_a_batch_r2_refuses_is_deleted_one_key_at_a_time(client, r2, status, code):
    queue_three(r2)
    r2.batch_error = (status, code)
    with PurgeLog() as logged:
        counts = sweep(r2.store)
    assert (counts["r2_one_by_one_batches"], counts["r2_deleted"], counts["r2_failed_batches"]) == (1, 3, 0)
    assert queued() == set() and r2.objects == {}
    assert len(r2.calls("POST")) == 1
    assert sorted(r2.calls("DELETE")) == ["/{}/{}".format(fake_r2.BUCKET, k) for k in sorted(QUEUED)]
    fallback = [r for r in logged.records if "one by one" in r.getMessage()]
    assert len(fallback) == 1 and fallback[0].error == code
    assert not any("c/x/" in json.dumps(vars(r), default=str) for r in logged.records)  # no keys in the log


def test_one_key_refused_one_by_one_stays_queued_alone(client, r2):
    queue_three(r2)
    r2.batch_error = (501, "NotImplemented")
    r2.refuse = {"c/x/2"}
    counts = sweep(r2.store)
    assert (counts["r2_deleted"], counts["r2_refused"], counts["r2_failed_batches"]) == (2, 1, 0)
    assert queued() == {"c/x/2"} and set(r2.objects) == {"c/x/2"}
    r2.refuse = set()
    assert sweep(r2.store)["r2_deleted"] == 1 and queued() == set()


@pytest.mark.parametrize(
    "status, code",
    [(403, "AccessDenied"), (403, "SignatureDoesNotMatch"), (400, "InvalidAccessKeyId"), (429, "SlowDown"),
     (500, "InternalError")],
)
def test_an_auth_error_or_outage_on_the_batch_does_not_go_one_by_one(client, r2, status, code):
    queue_three(r2)
    r2.batch_error = (status, code)
    counts = sweep(r2.store)
    assert (counts["r2_failed_batches"], counts["r2_one_by_one_batches"], counts["r2_deleted"]) == (1, 0, 0)
    assert queued() == QUEUED and r2.calls("DELETE") == []


def test_a_failing_purge_does_not_stop_the_file_sweep_nor_the_other_way(monkeypatch):
    sleeps, done = [], []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            raise asyncio.CancelledError

    async def failing(*args):
        done.append("called")
        raise RuntimeError("down")

    monkeypatch.setattr(purge.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(purge, "purge_accounts", failing)
    monkeypatch.setattr(purge, "sweep_shared_files", failing)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(purge.run_forever(None, None))
    assert done == ["called"] * 4  # both steps, in both passes
