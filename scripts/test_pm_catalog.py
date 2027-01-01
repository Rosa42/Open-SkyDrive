"""A3 publication semantics. All data is synthetic and all stores are disposable."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

import pytest

from procedural_memory.catalog import Catalog
from procedural_memory.contract import Draft, Pattern


def uid():
    return uuid4().hex


@pytest.fixture
def archive(tmp_path):
    return Catalog(tmp_path / "memory.sqlite")


@pytest.fixture
def draft():
    return Draft(uid(), Pattern("program", (0,), 0, "valid", "any"), (uid(), uid()))


def publish(c, draft, *, now=0, replace=None):
    return c.publish(draft, approved=True, validation=uid(), now=now, replace=replace)


def test_immutable_content_and_fences(tmp_path, draft):
    path = tmp_path / "archive.sqlite"
    with pytest.raises((OSError, sqlite3.Error, ValueError)):
        Catalog(path, create=False)
    assert not path.exists()
    a = Catalog(path)
    b = Catalog(path, create=False)
    identity, epoch = a.identity(), a.epoch()
    assert b.check_epoch(identity, epoch)
    validation = uid()
    for approved in [False, 1, "yes", None]:
        with pytest.raises(ValueError):
            b.publish(draft, approved=approved, validation=validation, now=11)
    with pytest.raises(ValueError):
        a.publish(draft, approved=True, validation="personal title", now=11)
    assert a.entries() == []
    assert a.epoch() == epoch
    mid = a.publish(draft, approved=True, validation=validation, now=11)
    assert not b.check_epoch(identity, epoch)
    assert not b.check_epoch(uid(), b.epoch())
    row = b.get(mid)
    assert (row.profile, row.mid, row.version, row.status) == (draft.profile, mid, 1, "active")
    assert row.pattern == draft.pattern
    assert set(row.sources) == set(draft.sources)
    assert row.validation == validation
    assert b.publish(draft, approved=True, validation=validation, now=21) == mid
    assert b.stats(mid, now=22)["created_at"] == 11
    with pytest.raises(ValueError):
        publish(a, draft, now=23)
    with pytest.raises(ValueError):
        b.publish(Draft(uid(), row.pattern, row.sources), approved=True, validation=validation, now=24)


def test_usage_feedback_and_replay(archive, draft):
    c = archive
    mid = publish(c, draft, now=8)
    epoch = c.epoch()
    s = c.stats(mid, now=8)
    assert s["use_count"] == 0
    assert s["last_used_at"] is None
    assert s["feedback_rate"] is s["verified_success_rate"] is None
    assert s["created_at"] == s["updated_at"] == s["last_verified_at"] == 8
    r = uid()
    with pytest.raises(ValueError):
        c.feedback(mid, r, True, now=9)
    assert c.record(mid, r, "unknown", now=10)
    assert c.stats(mid, now=10)["verified_success_rate"] is None
    assert c.record(mid, uid(), "failure", now=11)
    assert c.record(mid, uid(), "success", now=12)
    assert c.record(mid, uid(), "success", now=13)
    assert not c.record(mid, r, "unknown", now=14)
    with pytest.raises(ValueError):
        c.record(mid, r, "success", now=15)
    with pytest.raises(ValueError):
        c.feedback(mid, r, 1, now=15)
    assert c.feedback(mid, r, False, now=16)
    assert not c.feedback(mid, r, False, now=17)
    assert c.stats(mid, now=18)["negative_feedback_count"] == 1
    assert c.feedback(mid, r, True, now=19)
    assert not c.feedback(mid, r, True, now=20)
    s = c.stats(mid, now=30)
    assert s["last_used_at"] == s["last_verified_at"] == 13
    assert s["created_at"] == 8 and s["updated_at"] == 19
    assert s["use_count"] == s["recent_use_count"] == 4
    assert s["success_count"] == 2 and s["failure_count"] == s["unknown_count"] == 1
    assert s["verified_success_rate"] == pytest.approx(2 / 3)
    assert s["feedback_rate"] == 1
    assert s["positive_feedback_count"] == 1 and s["negative_feedback_count"] == 0
    assert s["independent_evidence_count"] == 2
    assert s["status"] == "active" and 0 < s["confidence"] < 1 and s["explanation"]
    assert json.loads(json.dumps(s)) == s
    assert c.epoch() == epoch  # usage never expands or silently invalidates existing authorization


def test_replace_rollback_and_no_cross_profile(archive, draft):
    c = archive
    v1 = publish(c, draft)
    c.record(v1, uid(), "success", now=1)
    other = Draft(draft.profile, Pattern("program", (0,), 0, "none", "any"), (uid(),))
    with pytest.raises(ValueError):
        publish(c, Draft(uid(), other.pattern, other.sources), now=2, replace=v1)
    with pytest.raises(ValueError):
        publish(c, Draft(draft.profile, Pattern("semantic", (), 0, "none", "any"), (uid(),)), now=2, replace=v1)
    v2 = publish(c, other, now=2, replace=v1)
    assert c.get(v1).status == "superseded" and c.get(v2).version == 2
    assert c.stats(v2, now=2)["use_count"] == 0
    with pytest.raises(ValueError):
        publish(c, other, now=3, replace=v1)
    with pytest.raises(ValueError):
        c.rollback(v2, approved=False, now=3)
    c.record(v2, uid(), "failure", now=4)
    assert c.rollback(v2, approved=True, now=5) == v1
    assert c.rank(draft.profile, now=5) == [c.get(v1)]
    assert c.stats(v1, now=5)["success_count"] == 1
    assert c.stats(v2, now=5)["failure_count"] == 1
    v3 = publish(c, other, now=6, replace=v1)
    assert c.get(v3).version == 3
    c.revoke(v1)
    with pytest.raises(ValueError):
        c.rollback(v3, approved=True, now=7)
    assert c.get(v3).status == "active"
    c.revoke(v3)
    assert c.rank(draft.profile, now=8) == []
    with pytest.raises(ValueError):
        c.revalidate(v3, approved=True, validation=uid(), now=9)


def test_source_tombstone_invalidates_all_revisions(tmp_path, draft):
    path = tmp_path / "archive.sqlite"
    c = Catalog(path)
    sid = draft.sources[0]
    v1 = publish(c, draft)
    v2 = publish(c, Draft(draft.profile, draft.pattern, (uid(),)), replace=v1)
    guard = publish(c, Draft(draft.profile, Pattern("guard", (), 0, "valid", "checking"), (sid,)))
    c.record(guard, uid(), "failure", now=1)
    c.withdraw(sid)
    c = Catalog(path, create=False)
    assert c.revoked_source(sid)
    assert c.get(guard).status == c.get(v1).status == "withdrawn"
    assert c.get(v1).pattern is None and c.get(v1).sources == ()
    assert c.withdrawn_sources() == [sid]
    assert c.entries() == [c.get(v2)]
    assert draft.sources[1].encode() not in path.read_bytes()
    assert draft.pattern.encode().encode() in path.read_bytes()  # v2 retains independently validated steps
    assert c.guards(draft.profile, 0) == []
    assert c.get(v2).status == "active"
    with pytest.raises(ValueError):
        c.rollback(v2, approved=True, now=2)
    with pytest.raises(ValueError):
        publish(c, draft, now=3)
    with pytest.raises(ValueError):
        c.record(guard, uid(), "success", now=4)
    late = uid()
    c.withdraw(late)
    with pytest.raises(ValueError):
        publish(c, Draft(draft.profile, draft.pattern, (late,)), now=5, replace=v2)


def test_serialization_with_two_clients(tmp_path, draft):
    path = tmp_path / "memory.sqlite"
    c = Catalog(path)
    validation, run = uid(), uid()

    def submit(_):
        db = Catalog(path, create=False)
        mid = db.publish(draft, approved=True, validation=validation, now=10)
        return mid, db.record(mid, run, "success", now=11)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(submit, range(6)))
    assert len(set(mid for mid, _ in results)) == 1
    assert sum(int(changed) for _, changed in results) == 1
    assert c.stats(results[0][0], now=12)["use_count"] == 1


def test_bad_parameters_never_reach_storage(tmp_path, draft):
    path = tmp_path / "memory.sqlite"
    c = Catalog(path)
    mid = publish(c, draft)
    sentinel = "SENSITIVE_SENTINEL-42"
    for args in [
        (mid, uid(), sentinel, 10),
        (mid, sentinel, "success", 10),
        (mid, uid(), "success", True),
        (mid, uid(), "success", -1),
        (mid, uid(), "success", 0.3),
    ]:
        with pytest.raises(ValueError):
            c.record(*args[:3], now=args[3])
    with pytest.raises(ValueError):
        c.rank(sentinel, now=2)
    with pytest.raises(ValueError):
        c.rank(draft.profile, now=2, policy=sentinel)
    with pytest.raises(ValueError):
        c.guards(draft.profile, True)
    assert c.stats(mid, now=12)["use_count"] == 0
    assert all(sentinel.encode() not in p.read_bytes() for p in Path(tmp_path).glob("memory.sqlite*"))


def test_withdraw_purges_retired_body_and_votes(archive, draft):
    c = archive
    mid, run = publish(c, draft), uid()
    c.record(mid, run, "failure", now=1)
    c.feedback(mid, run, False, now=2)
    assert draft.pattern.encode().encode() in c.path.read_bytes()
    c.withdraw(draft.sources[0], now=3)
    assert draft.pattern.encode().encode() not in c.path.read_bytes()
    assert run.encode() not in c.path.read_bytes()
    assert c.stats(mid, now=4)["use_count"] == 0


def test_guard_never_silently_weakened(archive, draft):
    c = archive
    old = Draft(draft.profile, Pattern("guard", (), 0, "valid", "checking"), draft.sources)
    mid = publish(c, old)
    epoch = c.epoch()
    for replacement in [
        draft,
        Draft(uid(), old.pattern, (uid(),)),
        Draft(draft.profile, Pattern("guard", (), 0, "none", "invalid"), draft.sources),
        Draft(draft.profile, Pattern("guard", (), 1, "valid", "checking"), draft.sources),
    ]:
        with pytest.raises(ValueError):
            publish(c, replacement, replace=mid)
    assert c.epoch() == epoch
    assert c.guards(draft.profile, 0) == [c.get(mid)]
    new = publish(c, Draft(draft.profile, old.pattern, (uid(),)), replace=mid)
    assert not c.check_epoch(c.identity(), epoch)
    assert c.guards(draft.profile, 0) == [c.get(new)]


def test_manifest_unavailable_or_replaced_stops_stale_readers(archive, draft):
    c = archive
    publish(c, Draft(draft.profile, Pattern("guard", (), 0, "valid", "checking"), draft.sources))
    token = c.identity(), c.epoch()
    c.path.unlink()
    with pytest.raises(sqlite3.Error):
        c.guards(draft.profile, 0)
    assert not c.path.exists()
    b = Catalog(c.path)
    publish(b, draft)  # newly initialized with identical revision counter
    assert b.epoch() == token[1] and not b.check_epoch(*token)
    with pytest.raises(ValueError):
        c.guards(draft.profile, 0)
    with pytest.raises(ValueError):
        c.check_epoch(*token)


def test_rejected_replacement_is_atomic(archive, draft):
    c = archive
    mid = publish(c, draft)
    other = Draft(draft.profile, Pattern("program", (), 0, "valid", "any"), (uid(),))
    another = publish(c, other)
    epoch = c.epoch()
    with pytest.raises(ValueError):
        publish(c, other, replace=mid)
    assert c.epoch() == epoch
    assert c.get(mid).status == c.get(another).status == "active"


def test_stale_rating_and_future_result_cannot_bias_rank(archive, draft):
    c = archive
    mid = publish(c, draft)
    other = publish(c, Draft(draft.profile, Pattern("program", (0,), 1, "none", "any"), (uid(),)))
    run = uid()
    c.record(other, run, "success", now=4)
    c.feedback(other, run, True, now=5)
    assert c.rank(draft.profile, now=3)[0].mid == mid
    with pytest.raises(ValueError):
        c.feedback(other, run, False, now=4)
    with pytest.raises(ValueError):
        c.feedback(other, run, False, now=5)
    assert c.stats(other, now=5)["feedback_rate"] == 1


def test_vote_corrections_preserve_historical_ranking(archive, draft):
    c = archive
    first = publish(c, draft)
    second = publish(c, Draft(draft.profile, Pattern("program", (0,), 1, "valid", "any"), draft.sources))
    run = uid()
    for mid in (first, second):
        c.record(mid, run, "success", now=1)
    c.feedback(second, run, True, now=2)
    c.feedback(second, run, False, now=3)
    assert c.rank(draft.profile, now=2)[0].mid == second
    assert [c.stats(second, now=t)["feedback_rate"] for t in (1, 2, 3)] == [None, 1.0, 0.0]
    assert c.rank(draft.profile, now=3)[0].mid == first
    c.withdraw(draft.sources[0])
    with sqlite3.connect(c.path) as db:
        assert not db.execute("select * from vote").fetchall()


def test_cold_preview_is_fair_without_changing_automatic_choice(archive, draft):
    from itertools import permutations

    c = archive
    mids = []
    for order in permutations(range(4)):
        mid = publish(c, Draft(draft.profile, Pattern("program", order, 0, "valid", "any"), draft.sources))
        mids.append(mid)
        if len(mids) <= 20:
            c.record(mid, uid(), "success", now=1)
    assert c.rank(draft.profile, now=2)[0].mid == mids[0]
    assert {c.cold_preview(draft.profile, now=2, turn=i).mid for i in range(4)} == set(mids[20:])
    assert c.rank(draft.profile, now=2)[0].mid == mids[0]
    c.maintain(now=31 * 86400000)
    assert c.cold_preview(draft.profile, now=31 * 86400000, turn=0).mid in mids[20:]


def test_forget_one_derived_artifact_preserves_other_retained_revision(archive, draft):
    p = publish(archive, draft)
    g = publish(archive, Draft(draft.profile, Pattern("guard", (), 0, "valid", "checking"), draft.sources))
    epoch = archive.epoch()
    archive.forget(p, now=10)
    assert archive.get(p).pattern is None
    assert archive.get(g).status == "active"
    assert not archive.check_epoch(archive.identity(), epoch)
    with pytest.raises(ValueError):
        with archive.publication_lock(archive.identity(), epoch):
            pytest.fail("stale snapshot")
