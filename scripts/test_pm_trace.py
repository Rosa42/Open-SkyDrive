"""Event-store boundaries tested without a desktop, model, network, or personal data."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import sqlite3

import pytest

from procedural_memory.contract import Profile
from procedural_memory.trace import TraceStore


@pytest.fixture
def app():
    return Profile(
        "sample.exe/window",
        "v1",
        "run",
        ("FieldCanary",),
        ("ButtonCanary",),
        {s: s + "Canary" for s in ("idle", "checking", "valid", "invalid", "ready")},
    )


@pytest.fixture
def db(tmp_path):
    return TraceStore(tmp_path / "events.db")


def test_explicit_consent_closed_enums_and_opaque_storage(db, app, tmp_path):
    for consent in (False, 1, "yes", None):
        with pytest.raises(ValueError):
            db.start(app, "routine", consent=consent, now=0)
    with pytest.raises(ValueError):
        db.start(app, "SkyCanary", consent=True, now=0)
    assert not db.sessions()
    sid = db.start(app, "demo", consent=True, now=10)
    assert not db.exists(sid)
    bad = [
        ("edit", False, "idle", "unknown"),
        ("edit", 1, "idle", "user"),
        ("invoke", 1, "valid", "user"),
        ("state", 0, "checking", "unknown"),
        ("state", -1, "DataCanary", "app"),
        ("invoke", 0, "checking", "ActorCanary"),
        ("EventCanary", -1, "idle", "unknown"),
        ("gap", -1, "ready", "unknown"),
    ]
    for kind, slot, state, actor in bad:
        with pytest.raises(ValueError) as err:
            db.append(sid, 1, kind, slot, state, actor=actor, now=11)
        assert "Canary" not in str(err.value)
    assert db.append(sid, 1, "edit", 0, "idle", now=12)
    assert not db.append(sid, 1, "edit", 0, "idle", now=12)
    assert db.events(sid)[0].actor == "unknown"
    db.finish(sid, now=13)
    assert db.exists(sid)
    assert asdict(db.sessions()[0])["profile"] == app.key
    with pytest.raises(ValueError):
        db.append(sid, 2, "invoke", 0, "valid", now=14)
    assert len(db.events(sid)) == 1
    for p in tmp_path.iterdir():
        if p.is_file():
            assert b"Canary" not in p.read_bytes()


def test_pause_fences_resume_and_stale_callbacks(db, app):
    sid = db.start(app, "routine", consent=True, now=0)
    db.append(sid, 1, "edit", 0, "idle", now=1)
    db.pause(sid)
    with pytest.raises(ValueError):
        db.append(sid, 2, "invoke", 0, "valid", now=2)
    with pytest.raises(ValueError):
        db.resume(sid, consent=False, now=2)
    db.resume(sid, consent=True, now=4)
    db.append(sid, 2, "state", -1, "ready", now=5)
    db.pause(sid)
    db.finish(sid, now=6)
    assert [event.segment for event in db.events(sid)] == [0, 1]
    with pytest.raises(ValueError):
        db.resume(sid, consent=True, now=7)


@pytest.mark.parametrize("seq,at", [(3, 12), (1, 12), (2, 8)])
def test_gap_collision_or_retrograde_time_prevents_promotion(db, app, seq, at):
    sid = db.start(app, "demo", consent=True, now=7)
    db.append(sid, 1, "edit", 0, "idle", now=9)
    with pytest.raises(ValueError):
        db.append(sid, seq, "invoke", 0, "valid", now=at)
    db.finish(sid, now=13)
    assert not db.exists(sid)


def test_session_expiry_immutable_across_pause_and_resume(db, app):
    sid = db.start(app, "demo", consent=True, now=0)
    db.pause(sid)
    with pytest.raises(ValueError):
        db.resume(sid, consent=True, now=1_800_000)
    sid2 = db.start(app, "demo", consent=True, now=1)
    with pytest.raises(ValueError):
        db.append(sid2, 1, "edit", 0, "idle", now=1_800_001)
    assert not db.due(now=604_799_999)
    assert set(db.due(now=604_800_001)) == {sid, sid2}


def test_idempotent_concurrent_input_and_no_restart_of_live_recording(db, app, tmp_path):
    sid = db.start(app, "demo", consent=True, now=1)

    def publish(_):
        return db.append(sid, 1, "edit", 0, "idle", now=2)

    with ThreadPoolExecutor(4) as threads:
        assert sum(threads.map(publish, range(12))) == 1
    reopened = TraceStore(tmp_path / "events.db")
    assert len(reopened.events(sid)) == 1
    with pytest.raises(ValueError):
        reopened.append(sid, 2, "invoke", 0, "valid", now=3)
    db.finish(sid, now=4)
    assert reopened.exists(sid)


def test_revocation_covers_linked_fragments_dedup_and_late_arrivals(db, app):
    origin = "f" * 32
    a = db.start(app, "skydive", consent=True, now=1, origin=origin)
    db.append(a, 1, "invoke", 0, "checking", now=2, actor="skydive")
    db.append(a, 2, "state", -1, "invalid", now=3)
    db.finish(a, now=4)
    b = db.start(app, "correction", consent=True, now=5, parent=a)
    c = db.start(app, "demo", consent=True, now=6, origin=origin)
    assert set(db.related(a)) == {a, b, c}
    db.delete(b)
    db.delete(b)
    assert not db.sessions()
    assert not db.events(a)
    for kwargs in [dict(parent=a), dict(origin=origin), dict(origin=b)]:
        with pytest.raises(ValueError):
            db.start(app, "correction", consent=True, now=7, **kwargs)
    with pytest.raises(ValueError):
        db.append(c, 1, "edit", 0, "idle", now=8)
    assert db.start(app, "routine", consent=True, now=9)


def test_storage_limit_stops_instead_of_silent_loss(tmp_path, app, monkeypatch):
    db = TraceStore(tmp_path / "events.db")
    monkeypatch.setattr("procedural_memory.trace.LIMIT_BYTES", 1)
    with pytest.raises((ValueError, sqlite3.Error)):
        db.start(app, "routine", consent=True, now=1)


def test_termination_after_deadline_does_not_drop_previously_closed_observations(db, app):
    sid = db.start(app, "demo", consent=True, now=0)
    db.append(sid, 1, "state", -1, "idle", now=10)
    db.finish(sid, now=1_800_020)
    assert db.exists(sid)
    assert db.sessions()[0].ended_at == 1_800_000


def test_origin_alias_cannot_earn_another_support_vote(db, app):
    root = "1" * 32
    first = db.start(app, "routine", consent=True, now=0, origin=root)
    alias = db.start(app, "routine", consent=True, now=0, origin=first)
    assert set(db.related(first)) == {first, alias}
    db.delete(first)
    assert not db.sessions()


def test_link_requires_closed_same_scope_and_explicit_correction(db, app):
    from dataclasses import replace

    sid = db.start(app, "demo", consent=True, now=10)
    with pytest.raises(ValueError):
        db.start(app, "correction", consent=True, now=11, parent=sid)
    db.finish(sid, now=20)
    for profile, mode, now in [
        (app, "demo", 21),
        (replace(app, version="v2"), "correction", 21),
        (app, "correction", 19),
    ]:
        with pytest.raises(ValueError):
            db.start(profile, mode, consent=True, now=now, parent=sid)


def test_storage_error_during_capture_is_not_a_normal_stop(db, app):
    sid = db.start(app, "demo", consent=True, now=0)
    db.append(sid, 1, "edit", 0, "idle", now=1)
    with db.transaction(write=True) as sql:
        sql.execute("CREATE TRIGGER crash BEFORE INSERT ON pm_event BEGIN SELECT raise(ABORT, 'test'); END")
    with pytest.raises(sqlite3.Error):
        db.append(sid, 2, "invoke", 0, "valid", now=2)
    with db.transaction(write=True) as sql:
        sql.execute("DROP TRIGGER crash")
    with pytest.raises(ValueError):
        db.append(sid, 2, "invoke", 0, "valid", now=3)
    db.finish(sid, now=4)
    assert not db.exists(sid)
    assert db.sessions()[0].has_gap


def test_deleting_last_session_reuses_nonshrinking_database(db, app, monkeypatch):
    sid = db.start(app, "demo", consent=True, now=0)
    db.append(sid, 1, "edit", 0, "idle", now=1)
    db.finish(sid, now=2)
    size = db.path.stat().st_size
    monkeypatch.setattr("procedural_memory.trace.LIMIT_BYTES", size)
    db.delete(sid)
    assert db.path.stat().st_size == size
    new = db.start(app, "demo", consent=True, now=3)
    assert db.append(new, 1, "edit", 0, "idle", now=4)
    db.finish(new, now=5)
    assert db.exists(new)
    with pytest.raises(ValueError):
        db.start(app, "demo", consent=True, now=6, origin=sid)
    assert db.path.stat().st_size == size


def test_hard_page_limit_reserves_tombstones_for_active_origins(db, app, monkeypatch):
    sid = db.start(app, "demo", consent=True, now=0)
    size = db.path.stat().st_size
    monkeypatch.setattr("procedural_memory.trace.LIMIT_BYTES", size)
    count = 0
    for i in range(1, 200):
        try:
            db.append(sid, i, "edit", 0, "idle", now=i)
        except sqlite3.OperationalError as exc:
            assert exc.sqlite_errorcode == sqlite3.SQLITE_FULL
            break
        count += 1
    assert 0 < count < 199
    db.delete(sid)
    assert not db.events(sid)
    with pytest.raises(ValueError):
        db.start(app, "demo", consent=True, now=210, origin=sid)
    assert db.start(app, "demo", consent=True, now=211)
    assert db.path.stat().st_size <= size


def test_active_checks_writer_time_pause_and_cross_process_delete(db, app, tmp_path):
    sid = db.start(app, "demo", consent=True, now=10)
    other = TraceStore(tmp_path / "events.db")
    assert db.active(sid, now=10)
    assert not other.active(sid, now=10)
    assert not db.active(sid, now=9)
    assert not db.active(sid, now=1_800_010)
    db.pause(sid)
    assert not db.active(sid, now=12)
    db.resume(sid, consent=True, now=13)
    assert db.active(sid, now=13)
    other.delete(sid)
    assert not db.active(sid, now=14)
    with pytest.raises(ValueError):
        db.append(sid, 1, "state", -1, "idle", now=15)
