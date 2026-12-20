"""POST /chat's tools reach their services as the caller (#136).

The text and image services sit behind the same ai_auth gate as /chat and
answer 401 missing_token to a call without a token. Each test drives the
real /chat endpoint and run_turn with a scripted fake model; the text tools
and canvas mode's look_at_page go to fake services with the real gate in
front of them, through a fake accounts service, so nothing leaves the
process. find_quote is offered only when the retrieval service answered
at startup; the startup tests fake its /health.
"""

from __future__ import annotations

import base64
import json
import os
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

os.environ.setdefault("BETA_TOKENS", "test-token")

import ai_auth  # noqa: E402
from fake_accounts import INTERNAL_SECRET, FakeAccounts  # noqa: E402
from poc.chatbot import main, retrieval_client, text_client  # noqa: E402
from poc.chatbot.image_client import ImageClient  # noqa: E402
from poc.chatbot.retrieval_client import RetrievalClient  # noqa: E402
from poc.chatbot.text_client import TextClient  # noqa: E402

BETA = {"Authorization": "Bearer test-token"}
TEXT_URL = "http://text.test"
IMAGE_URL = "http://image.test"

PAGE = {
    "width": 390,
    "height": 844,
    "elements": [{"handle": "t1", "kind": "text", "x": 20, "y": 40, "w": 300, "h": 40, "says": "Beach day"}],
    "image": base64.b64encode(b"jpeg").decode(),
}


def _call(call_id, name, args):
    return SimpleNamespace(
        id=call_id, type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


def _calls(*tool_calls):
    return SimpleNamespace(content=None, tool_calls=list(tool_calls))


def _says(text):
    return SimpleNamespace(content=text, tool_calls=None)


class ScriptedModel:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=self.script.pop(0))])


def _text_service(reached):
    """The text routes the chat calls, behind the gate with the metered map
    poc/text-clean-expand/main.py installs (/clean, /expand and /polish all
    meter `expand`; api #151 follow-up). The chatbot's text_client attaches
    X-Internal-Secret to every call, so the gate never charges these calls
    separately from the turn's own `chat` unit (api #153 fix)."""
    app = FastAPI()
    ai_auth.install(app, metered={
        "/clean": ai_auth.Metered("expand"),
        "/expand": ai_auth.Metered("expand"),
        "/polish": ai_auth.Metered("expand"),
    })

    def route(path, field):
        async def handler(request: Request):
            reached.append({"path": path, **{
                k: request.headers.get(k) for k in ("Authorization", "X-Request-ID", "X-Internal-Secret")}})
            text = (await request.json())["text"]
            return {"original": text, field: text + " (done)"}
        app.post(path)(handler)

    route("/clean", "cleaned")
    route("/expand", "expanded")
    route("/polish", "polished")
    return app


def _image_service(reached):
    """The route canvas mode's look_at_page calls, behind the gate with the
    metered map poc/image-generation/main.py installs (/generate, /stylize,
    /border's ai_outline mode and /describe all meter; api #151 follow-up)."""
    app = FastAPI()
    ai_auth.install(app, metered={
        "/generate": ai_auth.Metered("image_generate"),
        "/stylize": ai_auth.Metered("image_edit"),
        "/border": ai_auth.Metered("image_edit", applies=lambda r: r.query_params.get("mode") == "ai_outline"),
        "/describe": ai_auth.Metered("describe"),
    })

    @app.post("/describe")
    async def describe(request: Request):
        reached.append({"path": "/describe", **{k: request.headers.get(k) for k in ("Authorization", "X-Request-ID")}})
        return {"description": "a calm page with room at the bottom"}

    return app


@pytest.fixture
def svc(monkeypatch):
    import beta_auth

    beta_auth._limiter._hits.clear()
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    accounts = FakeAccounts()
    accounts.install(monkeypatch)
    monkeypatch.setenv("METER_BETA_TOKENS", "1")  # the metered beta path (api #41; off by default)

    reached = []
    services = {TEXT_URL: TestClient(_text_service(reached)), IMAGE_URL: TestClient(_image_service(reached))}

    # text_client and image_client both call httpx.post.
    def post(url, json=None, files=None, params=None, headers=None, timeout=None):
        base = next(b for b in services if url.startswith(b))
        return services[base].post(url[len(base):], json=json, files=files, params=params, headers=headers)

    monkeypatch.setattr(text_client.httpx, "post", post)
    monkeypatch.setattr(main.config, "text_client", TextClient(TEXT_URL))
    monkeypatch.setattr(main, "image_client", ImageClient(IMAGE_URL))

    def chat(script, headers, **body):
        monkeypatch.setattr(main, "client", ScriptedModel(script))
        r = TestClient(main.app).post("/chat", json=dict(message="tidy this", **body), headers=headers)
        assert r.status_code == 200, r.text
        return r.json()

    return chat, reached, accounts


# Canvas mode does not offer the text tools (miranote-ios#166).
@pytest.mark.parametrize("mode", [{"notes": []}, {}], ids=["journal", "plain"])
def test_a_text_tool_reaches_the_text_route_with_the_callers_header(svc, mode):
    chat, reached, _ = svc
    body = chat([_calls(_call("c1", "clean_text", {"text": "mesy note"})), _says("Cleaned.")], BETA, **mode)
    assert [(r["path"], r["Authorization"]) for r in reached] == [("/clean", BETA["Authorization"])]
    assert json.loads(body["tool_trace"][0]["result_preview"]) == {"original": "mesy note", "cleaned": "mesy note (done)"}


def test_a_text_tool_never_reaches_the_text_route_from_the_canvas(svc):
    chat, reached, _ = svc
    body = chat([_calls(_call("c1", "clean_text", {"text": "mesy note"})), _says("Cleaned.")], BETA, page=PAGE)
    assert reached == []
    assert json.loads(body["tool_trace"][0]["result_preview"]) == {"error": "unknown tool: clean_text"}


def test_a_signed_in_writers_token_reaches_the_text_route(svc):
    chat, reached, accounts = svc
    headers = accounts.headers()
    chat([_calls(_call("c1", "clean_text", {"text": "mesy note"})), _says("Cleaned.")], headers, notes=[])
    assert [r["Authorization"] for r in reached] == [headers["Authorization"]]


def test_two_tool_calls_in_one_turn_carry_different_request_ids(svc):
    chat, reached, accounts = svc
    headers = accounts.headers()
    chat([
        _calls(_call("c1", "clean_text", {"text": "mesy note"}), _call("c2", "expand_text", {"text": "a note"})),
        _says("Done."),
    ], headers, notes=[])
    ids = [r["X-Request-ID"] for r in reached]
    assert [r["path"] for r in reached] == ["/clean", "/expand"]
    assert len({uuid.UUID(i) for i in ids}) == 2
    # Never the chat turn's own id: the gate reserved `chat` under it.
    assert headers["X-Request-ID"] not in ids


def test_a_writers_tool_calls_do_not_draw_from_the_expand_bucket(svc):
    """The turn is already metered as chat; a forwarded tool call must not
    also charge the text service's own expand bucket (api #153 fix)."""
    chat, reached, accounts = svc
    headers = accounts.headers()
    chat([
        _calls(_call("c1", "clean_text", {"text": "mesy note"})),
        _calls(_call("c2", "expand_text", {"text": "a note"})),
        _calls(_call("c3", "polish_text", {"text": "a note"})),
        _says("Done."),
    ], headers, notes=[])
    assert [r["path"] for r in reached] == ["/clean", "/expand", "/polish"]
    accounts.wait_for_settle("chat")
    assert accounts.rows[headers["X-Request-ID"]] == {"feature": "chat", "status": "ok", "account": None}
    assert accounts.statuses("expand") == []


def test_a_writer_over_the_expand_cap_can_still_use_a_text_tool(svc):
    """Tool calls do not draw from expand (api #153 fix), so a writer
    already out of that cap must not be blocked from a chat tool call."""
    chat, reached, accounts = svc
    accounts.caps = {"expand": 0}
    headers = accounts.headers()
    body = chat([_calls(_call("c1", "expand_text", {"text": "a note"})), _says("Expanded.")], headers, notes=[])
    assert [r["path"] for r in reached] == ["/expand"]
    assert json.loads(body["tool_trace"][0]["result_preview"]) == {"original": "a note", "expanded": "a note (done)"}
    # The chat turn still answered, so its own unit is charged.
    accounts.wait_for_settle("chat")
    assert accounts.statuses("chat") == ["ok"]
    assert accounts.statuses("expand") == []


def _look_then_edit():
    return [
        _calls(_call("c1", "look_at_page", {})),
        _calls(_call("c2", "edit_page", {"changes": [{"id": "t1", "size": 36}]})),
        _says("Made the title bigger."),
    ]


def test_look_at_page_reaches_describe_with_the_callers_header(svc):
    chat, reached, _ = svc
    body = chat(_look_then_edit(), BETA, page=PAGE)
    look = body["tool_trace"][0]
    assert look["name"] == "look_at_page"
    # The description, not {"status": "could not look at the page"}.
    assert look["result_preview"].startswith('{"description": "a calm page with room at the bottom')
    assert [(r["path"], r["Authorization"]) for r in reached] == [("/describe", BETA["Authorization"])]


def test_a_signed_in_writers_look_reaches_describe_and_is_metered(svc):
    chat, reached, accounts = svc
    headers = accounts.headers()
    chat(_look_then_edit(), headers, page=PAGE)
    assert [r["Authorization"] for r in reached] == [headers["Authorization"]]
    describe_request_id = reached[0]["X-Request-ID"]
    assert uuid.UUID(describe_request_id) != uuid.UUID(headers["X-Request-ID"])
    # /describe is metered as "describe" (api #151 follow-up): the turn's own
    # chat unit and the look's describe unit are each their own row.
    accounts.wait_for_settle("chat")
    accounts.wait_for_settle("describe")
    assert accounts.rows[headers["X-Request-ID"]] == {"feature": "chat", "status": "ok", "account": None}
    assert accounts.rows[describe_request_id] == {"feature": "describe", "status": "ok", "account": None}


# -- METER_BETA_TOKENS off, the default (api #41) ---------------------------


class _NoModel:
    def __getattr__(self, name):
        raise AssertionError("the model client was touched: " + name)


def _beta_metering_off(monkeypatch, accounts, live_host):
    """live_host: as on the live beta host today -- ACCOUNTS_INTERNAL_SECRET
    empty and nothing answering on ACCOUNTS_URL."""
    monkeypatch.delenv("METER_BETA_TOKENS", raising=False)
    if live_host:
        monkeypatch.delenv("ACCOUNTS_INTERNAL_SECRET")
        accounts.reachable = False


def _text_tools():
    return [
        _calls(_call("c1", "expand_text", {"text": "a note"})),
        _calls(_call("c2", "polish_text", {"text": "a note"})),
        _says("Done."),
    ]


@pytest.mark.parametrize("live_host", [False, True], ids=["accounts-up", "no-secret-accounts-down"])
def test_beta_metering_off_a_turn_and_its_tool_calls_never_reach_accounts(svc, monkeypatch, live_host):
    """The turn, and the text tools it forwards to the text service's
    metered /expand and /polish, all served with no accounts call. With no
    secret the tool calls carry no X-Internal-Secret, and the text service
    serves them all the same."""
    chat, reached, accounts = svc
    _beta_metering_off(monkeypatch, accounts, live_host)
    body = chat(_text_tools(), BETA, notes=[])
    assert [(r["path"], r["Authorization"]) for r in reached] == [
        ("/expand", BETA["Authorization"]), ("/polish", BETA["Authorization"])]
    assert [r["X-Internal-Secret"] for r in reached] == [None if live_host else INTERNAL_SECRET] * 2
    assert json.loads(body["tool_trace"][0]["result_preview"]) == {"original": "a note", "expanded": "a note (done)"}
    assert json.loads(body["tool_trace"][1]["result_preview"]) == {"original": "a note", "polished": "a note (done)"}
    assert accounts.calls == [] and accounts.rows == {}


@pytest.mark.parametrize("live_host", [False, True], ids=["accounts-up", "no-secret-accounts-down"])
def test_beta_metering_off_a_canvas_look_never_reaches_accounts(svc, monkeypatch, live_host):
    chat, reached, accounts = svc
    _beta_metering_off(monkeypatch, accounts, live_host)
    chat(_look_then_edit(), BETA, page=PAGE)
    assert [r["path"] for r in reached] == ["/describe"]
    assert accounts.calls == []


def test_beta_metering_off_an_unknown_session_is_404_without_accounts(svc, monkeypatch):
    """The deploy smoke's /chat: 404 before any model call, no reserve."""
    _, _, accounts = svc
    _beta_metering_off(monkeypatch, accounts, live_host=True)
    monkeypatch.setattr(main, "client", _NoModel())
    r = TestClient(main.app).post("/chat", json={"session_id": "0" * 32, "message": "smoke"}, headers=BETA)
    assert r.status_code == 404 and r.json() == {"detail": "unknown session_id"}
    assert accounts.calls == []


def test_beta_metering_on_a_beta_turn_is_metered_once(svc, monkeypatch):
    """The other side of the switch: the turn reserves chat through
    reserve_beta, and its tool calls, which carry X-Internal-Secret, do not
    draw from expand (api #153 fix), as for a signed-in writer."""
    chat, reached, accounts = svc
    assert chat(_text_tools(), BETA, notes=[])
    assert [r["X-Internal-Secret"] for r in reached] == [INTERNAL_SECRET] * 2
    assert accounts.beta_charged("chat") == 1 and accounts.beta_charged("expand") == 0
    assert accounts.calls == ["/usage/reserve_beta", "/usage/settle"]


@pytest.fixture
def startup(monkeypatch):
    """main's app with its startup run (an entered TestClient runs the
    lifespan) against a fake retrieval /health, up or down."""
    import beta_auth

    beta_auth._limiter._hits.clear()
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    # /chat is metered (chat); the beta token now reserves against the
    # accounts service too (api #41).
    FakeAccounts().install(monkeypatch)
    monkeypatch.setenv("METER_BETA_TOKENS", "1")  # the metered beta path (api #41; off by default)
    # Put the tool sets back after the test: the startup check replaces them.
    monkeypatch.setattr(main, "TOOL_SETS", getattr(main, "TOOL_SETS", None), raising=False)
    checked = []

    def start(up):
        def get(url, timeout=None):
            checked.append((url, timeout))
            if not up:
                raise httpx.ConnectError("connection refused")
            return httpx.Response(200, json={"status": "ok"}, request=httpx.Request("GET", url))

        monkeypatch.setattr(retrieval_client.httpx, "get", get)
        monkeypatch.setattr(main.config, "retrieval_client", RetrievalClient(main.RETRIEVAL_API_URL))
        return TestClient(main.app)

    return start, checked


@pytest.mark.parametrize("up", [True, False], ids=["retrieval-up", "retrieval-down"])
def test_find_quote_is_offered_only_when_retrieval_answered_at_startup(startup, monkeypatch, up):
    start, checked = startup
    offered = {}
    with start(up) as http:
        for mode, body in [("plain", {}), ("journal", {"notes": []}), ("canvas", {"page": PAGE})]:
            model = ScriptedModel([_says("Hi.")])
            monkeypatch.setattr(main, "client", model)
            r = http.post("/chat", json=dict(message="hi", **body), headers=BETA)
            assert r.status_code == 200, r.text
            offered[mode] = {t["function"]["name"] for t in model.requests[0]["tools"]}
        health = http.get("/health").json()["tools"]
    for mode, names in offered.items():
        assert ("find_quote" in names) == up, mode
        # Canvas mode withholds the text tools (miranote-ios#166).
        assert ("clean_text" in names) == (mode != "canvas"), mode
    assert ("find_quote" in health) == up
    # Checked once, at startup, with a short timeout.
    (url, timeout), = checked
    assert url == main.RETRIEVAL_API_URL.rstrip("/") + "/health" and timeout <= 3


def test_an_unreachable_retrieval_service_logs_one_warning_naming_its_url(startup, capsys):
    start, _ = startup
    with start(False):
        pass
    lines = [line for line in capsys.readouterr().out.splitlines() if "retrieval" in line]
    assert lines == [
        "[chatbot] WARNING: retrieval service at {} did not answer /health -- "
        "find_quote is not offered".format(main.RETRIEVAL_API_URL)
    ]


def test_a_reachable_retrieval_service_logs_no_warning(startup, capsys):
    start, _ = startup
    with start(True):
        pass
    assert "retrieval" not in capsys.readouterr().out
