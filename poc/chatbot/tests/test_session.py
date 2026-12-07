from __future__ import annotations
import sys
import threading
import time
from typing import List

import pytest

from poc.chatbot.session import SessionStore


def test_create_returns_uuid():
    clock = [0.0]
    store = SessionStore(ttl_seconds=60, clock=lambda: clock[0])
    sid = store.create(seed=[{"role": "system", "content": "hi"}])
    assert isinstance(sid, str) and len(sid) >= 32
    assert store.get(sid) == [{"role": "system", "content": "hi"}]


def test_append_extends_history():
    clock = [0.0]
    store = SessionStore(ttl_seconds=60, clock=lambda: clock[0])
    sid = store.create(seed=[{"role": "system", "content": "hi"}])
    store.append(sid, {"role": "user", "content": "hello"})
    msgs = store.get(sid)
    assert msgs[-1] == {"role": "user", "content": "hello"}


def test_replace_overwrites_history():
    clock = [0.0]
    store = SessionStore(ttl_seconds=60, clock=lambda: clock[0])
    sid = store.create(seed=[{"role": "system", "content": "hi"}])
    new = [{"role": "system", "content": "hi"}, {"role": "user", "content": "x"}]
    store.replace(sid, new)
    assert store.get(sid) == new


def test_delete_removes_session():
    clock = [0.0]
    store = SessionStore(ttl_seconds=60, clock=lambda: clock[0])
    sid = store.create(seed=[])
    store.delete(sid)
    with pytest.raises(KeyError):
        store.get(sid)


def test_unknown_session_raises():
    store = SessionStore(ttl_seconds=60)
    with pytest.raises(KeyError):
        store.get("bogus")


def test_ttl_evicts_old_sessions():
    clock = [0.0]
    store = SessionStore(ttl_seconds=10, clock=lambda: clock[0])
    sid = store.create(seed=[{"role": "system", "content": "hi"}])
    clock[0] = 5
    assert store.get(sid)  # still alive
    clock[0] = 20  # past TTL
    with pytest.raises(KeyError):
        store.get(sid)


def test_access_refreshes_ttl():
    clock = [0.0]
    store = SessionStore(ttl_seconds=10, clock=lambda: clock[0])
    sid = store.create(seed=[])
    clock[0] = 8
    store.get(sid)        # refresh
    clock[0] = 15         # 7 since last touch -> alive
    assert store.get(sid) == []


def test_concurrent_create_get_replace_during_eviction():
    # A tiny ttl keeps _evict_expired's dead-list non-empty, and a short GIL
    # switch interval makes a thread swap land inside its list
    # comprehension almost every time, racing against other threads'
    # create() calls that resize the same dict.
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        store = SessionStore(ttl_seconds=0.01)
        sids: List[str] = []
        errors: List[Exception] = []
        stop = threading.Event()

        def creator() -> None:
            while not stop.is_set():
                sid = store.create(seed=[{"role": "system", "content": "hi"}])
                sids.append(sid)

        def accessor() -> None:
            while not stop.is_set():
                if not sids:
                    continue
                sid = sids[-1]
                try:
                    store.get(sid)
                    store.replace(sid, [{"role": "user", "content": "x"}])
                except KeyError:
                    pass  # expired between calls; expected with such a tiny ttl
                except Exception as exc:  # the race under test
                    errors.append(exc)

        # Daemon threads, so a thread stuck on the lock cannot hold the
        # interpreter open at exit: the test fails by name below instead.
        threads = (
            [threading.Thread(target=creator, daemon=True) for _ in range(6)]
            + [threading.Thread(target=accessor, daemon=True) for _ in range(6)]
        )
        for t in threads:
            t.start()
        time.sleep(0.5)
        stop.set()
        deadline = time.monotonic() + 5
        for t in threads:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
    finally:
        sys.setswitchinterval(old_interval)

    # The lock is not reentrant: a locked method that calls another one
    # (replace -> get, _evict_expired -> delete) blocks every thread forever.
    stuck = [t.name for t in threads if t.is_alive()]
    assert not stuck, "threads stuck on the SessionStore lock: %s" % stuck
    assert not errors, errors
