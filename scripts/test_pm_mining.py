"""Independent user, correction, automatic and ambiguous trajectories."""

from dataclasses import replace

import pytest

from procedural_memory.contract import Profile, Pattern
from procedural_memory.mining import Miner
from procedural_memory.trace import TraceStore


APP = Profile(
    "sample.exe/window",
    "v1",
    "run",
    ("Input",),
    ("Run", "Preview"),
    {name: name.title() for name in ("idle", "checking", "valid", "invalid", "ready")},
)
EDIT = ("edit", 0, "idle")
CHECK = ("state", -1, "checking")
VALID = ("state", -1, "valid")
INVOKE = ("invoke", 0, "valid")
EARLY = ("invoke", 0, "checking")
READY = ("state", -1, "ready")
INVALID = ("state", -1, "invalid")
GAP = ("gap", -1, "unknown")
CLEAN = (EDIT, CHECK, VALID, INVOKE, READY)


@pytest.fixture
def db(tmp_path):
    return TraceStore(tmp_path / "events.db")


def record(db, events, mode="demo", *, origin=None, parent=None, app=APP, start=0):
    sid = db.start(app, mode, consent=True, now=start, origin=origin, parent=parent)
    for seq, (kind, slot, state) in enumerate(events, 1):
        db.append(sid, seq, kind, slot, state, now=start + seq, actor="skydive" if mode == "skydive" else "unknown")
    db.finish(sid, now=start + len(events) + 1)
    return sid


def test_draft_shape_incremental_restart_and_retraction(db, tmp_path):
    first = record(db, CLEAN)
    miner = Miner(db)
    drafts = miner.process()
    assert {d.pattern.kind for d in drafts} == {"program", "semantic"}
    assert all(d.profile == APP.key and d.sources == (first,) for d in drafts)
    assert Pattern("program", (0,), 0, "valid", "any") in [d.pattern for d in drafts]
    assert [(e.first_seq, e.last_seq) for e in miner.evidence(first) if e.pattern.kind == "program"] == [(1, 5)]
    assert miner.last_processed == 1
    miner = Miner(TraceStore(tmp_path / "events.db"))
    assert miner.process() == drafts
    assert miner.last_processed == 0
    assert not miner.process(now=604_800_000)
    db.delete(first)
    assert not miner.process()
    assert not miner.evidence(first)


def test_routine_boundaries_origins_and_scope_do_not_leak(db):
    both = (*CLEAN, EDIT, VALID, ("invoke", 1, "valid"), READY)
    group = "3" * 32
    sid = record(db, both, "routine", origin=group)
    record(db, both, "routine", origin=group)
    record(db, both, "routine", app=replace(APP, version="v2"))
    miner = Miner(db)
    assert miner.process() == []
    sid2 = record(db, both, "routine", start=16)
    programs = [d for d in miner.process() if d.pattern.kind == "program"]
    assert {d.pattern.button for d in programs} == {0, 1}
    assert all(d.profile == APP.key and set(d.sources) == {sid, sid2} for d in programs)
    assert miner.last_processed == 1
    db.delete(sid2)
    assert miner.process() == []


def test_correction_separates_failure_recovery_and_clean_path(db):
    correction = record(db, (EDIT, CHECK, EARLY, INVALID, VALID, INVOKE, READY), "correction")
    miner = Miner(db)
    patterns = {d.pattern for d in miner.process()}
    assert Pattern("guard", (), 0, "valid", "checking") in patterns
    assert Pattern("recovery", (), 0, "valid", "checking") in patterns
    assert not any(p.kind == "program" for p in patterns)
    clean = record(db, CLEAN)
    drafts = miner.process()
    (program,) = (d for d in drafts if d.pattern.kind == "program")
    assert program.sources == (clean,)
    assert correction not in program.sources


def test_failed_skydive_then_user_correction(db):
    parent = record(db, (EDIT, CHECK, EARLY, INVALID), "skydive")
    correction = record(db, CLEAN, "correction", start=10, parent=parent)
    miner = Miner(db)
    drafts = miner.process()
    # The explicit correction contains a new edit, so the cause cannot be
    # inferred as waiting with unchanged inputs.
    assert {d.pattern.kind for d in drafts} == {"program", "semantic", "guard"}
    assert all(d.sources == (correction,) for d in drafts if d.pattern.kind in ("program", "semantic"))
    assert all(d.sources == (parent,) for d in drafts if d.pattern.kind == "guard")
    db.delete(parent)
    assert not miner.process()


def test_multiple_auto_runs_never_inflate_demo_count(db):
    for i in range(4):
        record(db, CLEAN, mode="skydive", start=i * 10)
    miner = Miner(db)
    assert all(len(d.sources) <= 1 for d in miner.process())
    manual = record(db, CLEAN, mode="demo", start=50)
    assert all(d.sources == (manual,) for d in miner.process())


@pytest.mark.parametrize(
    "events",
    [
        (EDIT, VALID, INVOKE, INVOKE, READY),  # ambiguous result of two calls
        (EDIT, VALID, INVOKE, GAP, READY),
        (EDIT, VALID, INVOKE),  # only a receipt
        (EDIT, VALID, INVOKE, ("state", -1, "unknown"), READY),
        (EDIT, READY, INVOKE, READY),  # stale result
        (EDIT, VALID, READY),
        (EDIT, VALID, INVOKE, EDIT, READY),
        (EDIT, ("invoke", 0, "unknown"), READY),
        (EDIT, CHECK, EARLY, INVALID, READY),  # spontaneous change
    ],
)
def test_no_success_when_outcome_is_ambiguous(db, events):
    record(db, events)
    assert not any(d.pattern.kind in ("program", "recovery") for d in Miner(db).process())


def test_pause_and_late_resolution_are_never_joined(db):
    sid = db.start(APP, "demo", consent=True, now=0)
    for i, row in enumerate(CLEAN[:-1], 1):
        db.append(sid, i, *row, now=i)
    db.pause(sid)
    db.resume(sid, consent=True, now=5)
    db.append(sid, 5, *READY, now=6)
    db.finish(sid, now=7)
    assert not Miner(db).process()


def test_different_edit_order_is_preserved(db):
    p = replace(APP, fields=("Alpha", "Beta"))
    record(db, (("edit", 1, "idle"), *CLEAN), app=p)
    (program,) = (d for d in Miner(db).process() if d.pattern.kind == "program")
    assert program.pattern.fields == (1, 0)


def test_do_not_join_an_unrelated_late_ready(db):
    sid = db.start(APP, "demo", consent=True, now=0)
    for n, event in enumerate(CLEAN[:-1], 1):
        db.append(sid, n, *event, now=n)
    db.append(sid, 5, *READY, now=120_000)
    db.finish(sid, now=120_001)
    assert not Miner(db).process()


def test_expiry_and_backtest_exclude_future_or_expired_parent(db):
    sid = record(db, (EDIT, CHECK, EARLY, INVALID), "skydive")
    record(db, CLEAN, "correction", parent=sid, start=100)
    miner = Miner(db)
    assert not miner.process(now=0)
    assert miner.process(now=200)
    assert not miner.process(now=604_800_001)


def test_gap_only_preserves_closed_prefix_and_resume_cannot_bridge_it(db):
    record(db, (*CLEAN, GAP, VALID, ("invoke", 1, "valid"), READY))
    drafts = Miner(db).process()
    assert {d.pattern.kind for d in drafts} == {"program", "semantic"}
    assert all(d.pattern.button == 0 for d in drafts)


def test_crash_before_commit_reprocesses_once(db):
    sid = record(db, CLEAN)
    miner = Miner(db)
    with db.transaction(write=True) as sql:
        sql.execute("CREATE TRIGGER crash BEFORE INSERT ON pm_span BEGIN SELECT raise(ABORT, 'test'); END")
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        miner.process()
    assert not miner.evidence(sid)
    with db.transaction(write=True) as sql:
        assert not sql.execute("SELECT * FROM pm_cursor").fetchall()
        sql.execute("DROP TRIGGER crash")
    assert len(miner.process()) == 2
    assert miner.last_processed == 1
    assert len(miner.process()) == 2
    assert miner.last_processed == 0


def test_withdrawal_during_mining_wins_over_late_writer(db, monkeypatch):
    sid = record(db, CLEAN)
    miner = Miner(db)
    original = miner._process_one

    def withdraw(info):
        db.delete(sid)
        original(info)

    monkeypatch.setattr(miner, "_process_one", withdraw)
    assert not miner.process()
    assert not miner.evidence(sid)
    assert not db.exists(sid)


def test_independent_actor_and_snapshot_are_required(db):
    sid = db.start(APP, "demo", consent=True, now=0)
    for seq, event in enumerate(CLEAN, 1):
        db.append(sid, seq, *event, now=seq, actor="app" if event[0] == "invoke" else "unknown")
    db.finish(sid, now=6)
    assert not Miner(db).process()


def test_overlapping_workers_issue_same_provenance(db):
    from concurrent.futures import ThreadPoolExecutor

    sid = record(db, CLEAN)
    workers = [Miner(db) for _ in range(4)]
    with ThreadPoolExecutor(4) as threads:
        results = list(threads.map(lambda worker: worker.process(), workers))
    assert all(result == results[0] for result in results)
    assert sum(worker.last_processed for worker in workers) == 1
    assert len(workers[0].evidence(sid)) == 2


def test_reediting_input_disproves_wait_only_recovery(db):
    sid = record(db, (EDIT, CHECK, EARLY, INVALID, *CLEAN), "correction")
    miner = Miner(db)
    drafts = miner.process()
    assert {d.pattern.kind for d in drafts} == {"program", "semantic", "guard"}
    assert {s.first_seq for s in miner.evidence(sid) if s.pattern.kind == "program"} == {5}


def test_linked_parent_does_not_prove_same_input_in_new_window(db):
    parent = record(db, (EDIT, CHECK, EARLY, INVALID), "skydive")
    record(db, (VALID, INVOKE, READY), "correction", start=9, parent=parent)
    assert {d.pattern.kind for d in Miner(db).process()} == {"guard"}
