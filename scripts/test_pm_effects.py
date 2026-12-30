from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from procedural_memory.effects import Effects


def uid():
    return uuid4().hex


def test_two_processes_claim_once_and_crash_requires_reconciliation(tmp_path):
    path = tmp_path / "effects.sqlite"
    task, obj, profile = uid(), uid(), uid()
    effects = Effects(path)

    def claim(_):
        try:
            Effects(path, create=False).begin(task, obj, profile, None, now=1)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(claim, range(2))) == 1
    effects.reserve(task, "invoke", 0)
    after_crash = Effects(path, create=False)
    with pytest.raises(ValueError):
        after_crash.begin(task, obj, uid(), None, now=2)
    with pytest.raises(ValueError):
        after_crash.begin(uid(), obj, profile, uid(), now=3)
    with pytest.raises(ValueError):
        after_crash.finish(task, "verified", reason="ok")
    with pytest.raises(ValueError):
        after_crash.reconcile(task, confirmed=False)
    after_crash.reconcile(task, confirmed=True)
    assert after_crash.recent()[0]["status"] == "reviewed"
    with pytest.raises(ValueError):
        effects.require_pending(task, "invoke", 0)
    assert not claim(None)
    after_crash.begin(uid(), obj, profile, None, now=4)


def test_persisted_evidence_and_order(tmp_path):
    db = Effects(tmp_path / "effects.sqlite")
    task, obj, profile, mid, guard = [uid() for _ in range(5)]
    db.begin(task, obj, profile, mid, now=0)
    db.note(task, "guard", guard)
    db.note(task, "guard", guard)
    with pytest.raises(ValueError):
        db.note(task, "user@example.com")
    db.reserve(task, "edit", 0)
    with pytest.raises(ValueError):
        db.reserve(task, "invoke", 1)
    db.confirm(task, "edit", 0)
    with pytest.raises(ValueError):
        db.reserve(task, "edit", 0)
    db.reserve(task, "invoke", 1)
    db.require_pending(task, "invoke", 1)
    db.confirm(task, "invoke", 1)
    with pytest.raises(ValueError):
        db.reserve(task, "invoke", 0)
    db.finish(task, "verified", reason="ok")
    (row,) = db.recent()
    assert row["program"] == mid and row["task"] == task and row["status"] == "verified"
    assert row["notes"] == [{"reason": "guard", "memory": guard}]
    with pytest.raises(ValueError):
        db.reconcile(task, confirmed=True)


def test_pending_cannot_become_certain_and_noop_is_distinct(tmp_path):
    db = Effects(tmp_path / "effects.sqlite")
    task, obj, profile = uid(), uid(), uid()
    db.begin(task, obj, profile, None, now=1)
    db.finish(task, "noop", reason="satisfied")
    other = uid()
    db.begin(other, obj, profile, None, now=1)
    db.reserve(other, "invoke", 0)
    assert db.finish(other, "blocked", reason="blocked") == "unknown"
    assert [r["status"] for r in db.recent()] == ["unknown", "noop"]
    with pytest.raises(ValueError):
        db.confirm(other, "invoke", 0)
