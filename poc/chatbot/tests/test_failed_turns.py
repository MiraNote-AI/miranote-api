"""POST /chat leaves the stored session as it was when a turn fails (#142).

The phone sends no history -- only session_id and the message -- and the
Home chat's Try again (miranote-ios#274) sends the same message again. A
failed turn that left its message in the session showed the model that
message twice. Each test drives the real endpoint and run_turn with a
scripted fake model, then reads the session back through GET /sessions.
"""

from __future__ import annotations

import base64
import os
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("BETA_TOKENS", "test-token")

from poc.chatbot import main  # noqa: E402
from poc.chatbot.session import SessionStore  # noqa: E402

BETA = {"Authorization": "Bearer test-token"}

PAGE = {
    "width": 390,
    "height": 844,
    "elements": [{"handle": "t1", "kind": "text", "x": 20, "y": 40, "w": 300, "h": 40, "says": "Beach day"}],
    "image": base64.b64encode(b"jpeg").decode(),
}

# Every mode stores its turns through the same /chat route and run_turn.
MODES = [{}, {"notes": []}, {"page": PAGE}]
MODE_IDS = ["plain", "journal", "canvas"]


def _says(text):
    return SimpleNamespace(content=text, tool_calls=None)


class ScriptedModel:
    """Plays its script in order; an exception in it is raised, as a model
    or network error would be."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return SimpleNamespace(choices=[SimpleNamespace(message=step)])


class _Looks:
    def for_caller(self, authorization):
        return self

    def describe(self, image, prompt):
        return "a calm page"


@pytest.fixture
def svc(monkeypatch):
    import beta_auth
    from fake_accounts import FakeAccounts

    beta_auth._limiter._hits.clear()
    monkeypatch.setenv("BETA_TOKENS", "test-token")
    monkeypatch.delenv("ACCEPT_BETA_TOKENS", raising=False)
    # /chat is metered (chat); the beta token now reserves against the
    # accounts service too (api #41).
    FakeAccounts().install(monkeypatch)
    monkeypatch.setenv("METER_BETA_TOKENS", "1")  # the metered beta path (api #41; off by default)
    monkeypatch.setattr(main, "image_client", _Looks())
    # A store of this test's own: no session leaks into the next test.
    monkeypatch.setattr(main, "sessions", SessionStore(ttl_seconds=3600))
    http = TestClient(main.app)

    def chat(script, **body):
        model = ScriptedModel(script)
        monkeypatch.setattr(main, "client", model)
        return http.post("/chat", json=body, headers=BETA), model

    def stored(sid):
        r = http.get("/sessions/" + sid, headers=BETA)
        assert r.status_code == 200, r.text
        return r.json()["messages"]

    return chat, stored


def _one_exchange(chat, stored, mode):
    """A session holding one finished exchange, and what it holds."""
    r, _ = chat([_says("first answer")], message="first question", **mode)
    assert r.status_code == 200, r.text
    sid = r.json()["session_id"]
    return sid, stored(sid)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_try_again_after_a_502_sends_the_message_once(svc, mode):
    chat, stored = svc
    sid, before = _one_exchange(chat, stored, mode)

    r, _ = chat([RuntimeError("upstream 503")], message="and then?", session_id=sid, **mode)
    assert r.status_code == 502, r.text
    assert stored(sid) == before

    r, model = chat([_says("second answer")], message="and then?", session_id=sid, **mode)
    assert r.status_code == 200, r.text
    assert r.json()["reply"] == "second answer"
    sent = [m["content"] for m in model.requests[0]["messages"] if m["role"] == "user"]
    assert [m for m in sent if m.endswith("and then?")] == sent[-1:]
    after = stored(sid)
    assert after[:len(before)] == before
    assert [m["role"] for m in after[len(before):]] == ["user", "assistant"]
    assert after[-1]["content"] == "second answer"


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_an_empty_reply_is_a_502_and_leaves_the_session_unchanged(svc, mode):
    chat, stored = svc
    sid, before = _one_exchange(chat, stored, mode)

    # run_turn asks twice more after an empty reply, then gives up.
    r, model = chat([_says(""), _says(None), _says(" ")], message="and then?", session_id=sid, **mode)

    assert r.status_code == 502, r.text
    assert r.json()["detail"] == "the model returned an empty reply"
    assert model.script == []
    assert stored(sid) == before



def test_a_reply_with_nothing_drawable_is_a_502_and_leaves_the_session_unchanged(svc):
    # The route strips what no font can draw. A reply that is nothing else
    # used to go out as a blank 200, which the app treats as a failure and
    # offers Try again for, with the turn already stored.
    chat, stored = svc
    sid, before = _one_exchange(chat, stored, {})

    r, _ = chat([_says(chr(0xE000) + chr(0xFFFD))], message="and then?", session_id=sid)

    assert r.status_code == 502, r.text
    assert r.json()["detail"] == "the model returned an empty reply"
    assert stored(sid) == before

def test_a_key_error_inside_the_turn_is_a_502_not_an_unknown_session(svc):
    # The app reads a 404 "unknown session_id" as "start a new session"
    # (miranote-ios#281): a KeyError from the model client must not end
    # the conversation.
    chat, stored = svc
    sid, before = _one_exchange(chat, stored, {})

    r, _ = chat([KeyError("choices")], message="and then?", session_id=sid)

    assert r.status_code == 502, r.text
    assert r.json()["detail"].startswith("chat failed")
    assert stored(sid) == before


def test_an_unknown_session_id_is_still_a_404(svc):
    chat, _ = svc
    r, model = chat([], message="hi", session_id="no-such-session")
    assert r.status_code == 404, r.text
    assert r.json()["detail"] == "unknown session_id"
    assert model.requests == []
