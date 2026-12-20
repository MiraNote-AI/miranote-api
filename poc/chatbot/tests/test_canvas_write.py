"""Canvas mode writes new words onto the page (miranote-ios#166).

A canvas request whose page says `"can": ["add_text"]` gets the add_text
tool; any other canvas request (every build installed before #166) gets
create_note with a canvas description, which those builds already land on
the page being edited. Neither mode offers the text tools: their results
never reach the page, and the model used to say it had added words that
only sat in the chat. Journal and plain mode keep them.
"""
from __future__ import annotations

import base64
import copy
import json
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from poc.chatbot import canvas, journal, tools

os.environ.setdefault("BETA_TOKENS", "test-token")

from poc.chatbot import main  # noqa: E402

BETA = {"Authorization": "Bearer test-token"}

TEXT_TOOLS = {
    "clean_text", "expand_text", "polish_text",
    "shorten_text", "extract_keywords", "generate_caption",
}

PAGE = {
    "width": 390,
    "height": 844,
    "elements": [
        {"handle": "t1", "kind": "text", "x": 20, "y": 40, "w": 300, "h": 40, "says": "Lake days"},
        {"handle": "p1", "kind": "photo", "x": 40, "y": 100, "w": 300, "h": 200, "says": "a pier at sunrise"},
    ],
    "image": base64.b64encode(b"jpeg").decode(),
}


def _page(**extra):
    page = copy.deepcopy(PAGE)
    page.update(extra)
    return page


PAGE_A = _page(can=["add_text"])


def _named(tool_list, name):
    return next(t for t in tool_list if t["function"]["name"] == name)


def _names(tool_list):
    return {t["function"]["name"] for t in tool_list}


def _refuse(name, args):
    raise AssertionError("a canvas write must not reach the ordinary dispatcher: " + name)


class _Vision:
    def describe(self, image, prompt):
        return "a calm page with room at the bottom"


# --- the tool sets -------------------------------------------------------


def test_without_the_flag_canvas_writes_through_create_note():
    names = _names(canvas.canvas_tools(tools.TOOLS))
    assert "create_note" in names
    assert "add_text" not in names
    assert {"edit_page", "set_background", "clear_background", "look_at_page", "restyle_photo"} <= names


def test_with_the_flag_canvas_writes_through_add_text_only():
    names = _names(canvas.canvas_tools(tools.TOOLS, add_text=True))
    assert "add_text" in names
    assert "create_note" not in names
    assert {"edit_page", "set_background", "clear_background", "look_at_page", "restyle_photo"} <= names


@pytest.mark.parametrize("add_text", [False, True])
def test_canvas_withholds_the_text_tools(add_text):
    # Their results only ever reached the chat, and the model then said it
    # had put the words on the page (#166, phase 1: c7, c8).
    names = _names(canvas.canvas_tools(tools.TOOLS, add_text=add_text))
    assert names.isdisjoint(TEXT_TOOLS)
    assert names.isdisjoint(journal.DOCS_TOOL_NAMES)


def test_journal_and_plain_keep_the_text_tools_and_never_get_add_text():
    for tool_list in (journal.journal_tools(tools.TOOLS), tools.TOOLS):
        names = _names(tool_list)
        assert TEXT_TOOLS <= names
        assert "add_text" not in names


def test_canvas_create_note_has_its_own_description_and_journal_keeps_its_own():
    journal_before = copy.deepcopy(journal.CREATE_NOTE_TOOL)
    on_canvas = _named(canvas.canvas_tools(tools.TOOLS), "create_note")
    in_journal = _named(journal.journal_tools(tools.TOOLS), "create_note")
    assert on_canvas["function"]["description"] != in_journal["function"]["description"]
    assert "page the user is editing" in on_canvas["function"]["description"]
    assert in_journal["function"]["description"].startswith("Create a draft MiraNote page")
    # Same arguments as journal's: installed builds decode title and body.
    params = on_canvas["function"]["parameters"]
    assert set(params["properties"]) == {"title", "body"}
    assert params["required"] == ["title", "body"]
    assert journal.CREATE_NOTE_TOOL == journal_before


def test_canvas_create_note_description_carries_chinese_triggers():
    desc = _named(canvas.canvas_tools(tools.TOOLS), "create_note")["function"]["description"]
    for phrase in ("写一段话", "加个标题", "配文"):
        assert phrase in desc


def test_add_text_schema():
    tool = canvas.ADD_TEXT_TOOL["function"]
    params = tool["parameters"]
    assert tool["name"] == "add_text"
    assert set(params["properties"]) == {"text", "role", "below"}
    assert params["required"] == ["text"]
    assert params["properties"]["text"]["type"] == "string"
    assert params["properties"]["role"]["enum"] == ["title", "caption", "text"]
    assert params["properties"]["role"]["default"] == "text"
    assert params["properties"]["below"]["type"] == "string"


def test_add_text_description_carries_english_and_chinese_triggers():
    desc = canvas.ADD_TEXT_TOOL["function"]["description"]
    for phrase in ("write", "add a title", "caption", "poem", "a few lines",
                   "写一段话", "加个标题", "写一句", "配文", "写首诗"):
        assert phrase in desc, phrase
    # A new block, not a layout change.
    assert "edit_page" in desc


def test_add_text_is_a_page_tool():
    assert "add_text" in canvas.CANVAS_TOOL_NAMES


@pytest.mark.parametrize("can, lands", [
    (None, False),
    ([], False),
    (["restyle_text"], False),
    (["add_text"], True),
    (["restyle_text", "add_text"], True),
])
def test_only_an_app_that_says_so_gets_add_text(can, lands):
    assert canvas.lands_add_text(can) is lands


# --- dispatch ------------------------------------------------------------


def test_add_text_is_a_pure_handoff():
    dispatch = canvas.build_dispatcher(b"jpeg", _Vision(), _refuse, add_text=True)
    result = dispatch("add_text", {"text": "Lake days", "role": "title"})
    assert result["placed"] is True
    # The model reads this, so the reply does not repeat the words.
    assert "do not repeat" in result["status"]


def test_create_note_on_the_canvas_is_acknowledged_as_placed():
    # Not "draft handed to the app for the user to shape": on the canvas it
    # is words on this page, not a new page.
    dispatch = canvas.build_dispatcher(b"jpeg", _Vision(), _refuse)
    result = dispatch("create_note", {"title": "Lake", "body": "Mist on the water."})
    assert result["placed"] is True


@pytest.mark.parametrize("add_text, writer", [(True, "add_text"), (False, "create_note")])
def test_the_look_result_names_the_tool_that_writes(add_text, writer):
    dispatch = canvas.build_dispatcher(b"jpeg", _Vision(), _refuse, add_text=add_text)
    described = dispatch("look_at_page", {})["description"]
    assert "apply the change now" in described
    assert writer in described


@pytest.mark.parametrize("add_text, writer, other", [
    (True, "add_text", "create_note"),
    (False, "create_note", "add_text"),
])
def test_the_action_guard_counts_the_tool_that_writes(add_text, writer, other):
    guard = canvas.action_guard(add_text)
    assert writer in guard.action_tools
    assert other not in guard.action_tools
    assert "look_at_page" not in guard.action_tools
    assert {"edit_page", "restyle_photo", "set_background", "clear_background"} <= set(guard.action_tools)
    assert writer in guard.nudge
    assert guard.keep == canvas.ACTION_KEEP


# --- the prompt variants -------------------------------------------------


def _base():
    return canvas.CANVAS_PROMPT_PATH.read_text(encoding="utf-8").rstrip("\n")


def _flat(text):
    """The prompt files wrap their lines; match on the words."""
    return " ".join(text.split())


def test_the_add_text_prompt_holds_its_rule():
    prompt = canvas.canvas_prompt(add_text=True)
    assert prompt.startswith(_base())
    rule = _flat(prompt[len(_base()):])
    assert "call add_text" in rule
    assert "below" in rule and "role" in rule
    assert "Never answer with the words only" in rule
    assert "unless you called add_text" in rule
    assert "Do not repeat the words" in rule
    assert "language the user wrote in" in rule
    assert "create_note" not in prompt


def test_the_create_note_prompt_holds_its_rule():
    prompt = canvas.canvas_prompt(add_text=False)
    assert prompt.startswith(_base())
    rule = _flat(prompt[len(_base()):])
    assert "call create_note" in rule
    assert "THIS page" in rule
    assert "Never answer with the words only" in rule
    assert "unless you called create_note" in rule
    assert "language the user wrote in" in rule
    assert "add_text" not in prompt


@pytest.mark.parametrize("add_text", [False, True])
def test_neither_prompt_carries_the_quote_rule(add_text):
    # Option C (quote the words for the app's place chip) is not part of
    # this: the words go on the page through a tool.
    assert "double quotes" not in canvas.canvas_prompt(add_text=add_text)


@pytest.mark.parametrize("name", ["canvas_add_text.txt", "canvas_create_note.txt"])
def test_each_rule_lives_in_prompts(name):
    assert (canvas.CANVAS_PROMPT_PATH.parent / name).is_file()


# --- through /chat -------------------------------------------------------


def _call(call_id, name, args):
    return SimpleNamespace(
        id=call_id, type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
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

    def offered(self):
        return _names(self.requests[0]["tools"])

    def system(self):
        return self.requests[0]["messages"][0]["content"]


class _Looks:
    def for_caller(self, authorization):
        return self

    def describe(self, image, prompt):
        return "a calm page with room at the bottom"


class _NoTextService:
    """Stands in for the text service, so a text tool that is wrongly
    offered fails here instead of calling TEXT_API_URL."""

    def for_caller(self, authorization):
        return self

    def __getattr__(self, name):
        raise AssertionError("the text service must not be called: " + name)


@pytest.fixture
def chat(monkeypatch):
    import beta_auth
    from fake_accounts import FakeAccounts

    beta_auth._limiter._hits.clear()
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    FakeAccounts().install(monkeypatch)
    monkeypatch.setenv("METER_BETA_TOKENS", "1")
    monkeypatch.setattr(main, "image_client", _Looks())
    monkeypatch.setattr(main.config, "text_client", _NoTextService())

    def post(script, message="hello", **body):
        model = ScriptedModel(script)
        monkeypatch.setattr(main, "client", model)
        r = TestClient(main.app).post("/chat", json=dict(message=message, **body), headers=BETA)
        assert r.status_code == 200, r.text
        assert model.script == []
        return r.json(), model

    return post


@pytest.mark.parametrize("extra, lands", [
    ({}, False),
    ({"can": None}, False),
    ({"can": []}, False),
    ({"can": ["restyle_text"]}, False),
    ({"can": ["add_text"]}, True),
    ({"can": ["restyle_text", "add_text"]}, True),
], ids=["no-can", "can-null", "can-empty", "can-unknown", "can-add-text", "can-mixed"])
def test_the_canvas_offer_and_prompt_follow_page_can(chat, extra, lands):
    _, model = chat([_says("Hi.")], page=_page(**extra))
    names = model.offered()
    assert ("add_text" in names) is lands
    assert ("create_note" in names) is not lands
    assert names.isdisjoint(TEXT_TOOLS)
    writer = "add_text" if lands else "create_note"
    assert "call " + writer in _flat(model.system())


@pytest.mark.parametrize("body", [{}, {"notes": []}], ids=["plain", "journal"])
def test_plain_and_journal_are_unchanged(chat, body):
    _, model = chat([_says("Hi.")], **body)
    names = model.offered()
    assert "add_text" not in names
    assert TEXT_TOOLS <= names
    if "notes" in body:
        note = _named(model.requests[0]["tools"], "create_note")
        assert note == journal.CREATE_NOTE_TOOL


def test_add_text_calls_reach_the_app_in_order_with_their_arguments(chat):
    title = {"text": "Lake days", "role": "title"}
    line = {"text": "湖面还没醒，我们的小船先醒了。", "role": "caption", "below": "p1"}
    body, model = chat([
        _calls(_call("c1", "add_text", title), _call("c2", "add_text", line)),
        _says("Added a title and a line under the photo."),
    ], message="add a title, and a line under the photo", page=PAGE_A)
    assert body["reply"] == "Added a title and a line under the photo."
    assert [(t["name"], t["args"]) for t in body["tool_trace"]] == [
        ("add_text", title), ("add_text", line),
    ]
    ack = json.loads(body["tool_trace"][0]["result_preview"])
    assert ack["placed"] is True
    # One call per step, no nudge: writing is the change.
    assert len(model.requests) == 2


@pytest.mark.parametrize("page, writer, args", [
    (PAGE_A, "add_text", {"text": "Mist over the water, oars still.", "below": "p1"}),
    (PAGE, "create_note", {"title": "Morning", "body": "Mist over the water, oars still."}),
], ids=["add_text", "create_note"])
def test_a_look_then_a_write_raises_no_nudge(chat, page, writer, args):
    body, model = chat([
        _calls(_call("c1", "look_at_page", {})),
        _calls(_call("c2", writer, args)),
        _says("Put a quiet line under the photo."),
    ], message="write a sentence under the photo", page=page)
    assert body["reply"] == "Put a quiet line under the photo."
    assert [t["name"] for t in body["tool_trace"]] == ["look_at_page", writer]
    assert len(model.requests) == 3
    told = [m["content"] for m in model.requests[2]["messages"] if m["role"] == "user"]
    assert not any("have not changed it" in m for m in told)


@pytest.mark.parametrize("page, writer", [(PAGE_A, "add_text"), (PAGE, "create_note")],
                         ids=["add_text", "create_note"])
def test_a_look_then_prose_is_nudged_toward_the_tool_that_writes(chat, page, writer):
    _, model = chat([
        _calls(_call("c1", "look_at_page", {})),
        _says("Here is a line: mist over the water."),
        _says("KEEP"),
    ], message="write a sentence under the photo", page=page)
    nudge = model.requests[2]["messages"][-1]
    assert nudge["role"] == "user" and "have not changed it" in nudge["content"]
    assert writer in nudge["content"]


@pytest.mark.parametrize("body, name, args", [
    ({"page": PAGE}, "add_text", {"text": "Lake days"}),
    ({"page": PAGE_A}, "create_note", {"title": "T", "body": "B"}),
    ({"page": PAGE_A}, "generate_caption", {"text": "a pier"}),
    ({"page": PAGE}, "expand_text", {"text": "Lake days"}),
    ({"notes": []}, "add_text", {"text": "Lake days"}),
    ({}, "add_text", {"text": "Lake days"}),
], ids=["add_text-no-flag", "create_note-flag", "caption-canvas", "expand-canvas", "add_text-journal",
        "add_text-plain"])
def test_a_write_tool_the_turn_did_not_offer_is_refused(chat, body, name, args):
    out, _ = chat([_calls(_call("c1", name, args)), _says("Done.")], **body)
    assert out["tool_trace"] == [{
        "name": name, "args": args,
        "result_preview": json.dumps({"error": "unknown tool: " + name}),
    }]
