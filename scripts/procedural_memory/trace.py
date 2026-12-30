"""Opt-in symbolic event log. No UI, action, network, or model imports.

A writable session belongs to the instance that obtained consent. The recorded
view epoch is local to that session. A resumed observation starts a new epoch.
A business receipt or proof of intent can never be manufactured from this log.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import uuid

from .contract import Profile, STATES, assert_id

SESSION_MS = 30 * 60 * 1000
RETENTION_MS = 7 * 24 * 60 * 60 * 1000
LIMIT_BYTES = 256 * 1024 * 1024
_MODES = ("routine", "demo", "correction", "skydive")
_ACTORS = ("unknown", "user", "skydive", "app")


@dataclass(frozen=True)
class Session:
    session: str
    profile: str
    mode: str
    origin: str
    parent: str | None
    started_at: int
    ended_at: int | None
    status: str
    segment: int
    nfields: int
    nbuttons: int
    last_seq: int
    last_at: int
    has_gap: bool

    @classmethod
    def read(cls, row):
        return cls(*row[:-1], bool(row[-1]))


@dataclass(frozen=True)
class Event:
    session: str
    seq: int
    kind: str
    slot: int
    state: str
    actor: str
    at: int
    segment: int


_SCHEMA = """
CREATE TABLE IF NOT EXISTS pm_session(
    session TEXT PRIMARY KEY, profile TEXT NOT NULL, mode TEXT NOT NULL, origin TEXT NOT NULL,
    parent TEXT, started_at INTEGER NOT NULL, ended_at INTEGER, status TEXT NOT NULL,
    segment INTEGER NOT NULL, nfields INTEGER NOT NULL, nbuttons INTEGER NOT NULL,
    last_seq INTEGER NOT NULL, last_at INTEGER NOT NULL, has_gap INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS pm_origin ON pm_session(origin);
CREATE INDEX IF NOT EXISTS pm_completed ON pm_session(status,started_at);
CREATE TABLE IF NOT EXISTS pm_event(
    session TEXT REFERENCES pm_session(session) ON DELETE CASCADE,
    seq INTEGER, kind TEXT NOT NULL, slot INTEGER NOT NULL, state TEXT NOT NULL,
    actor TEXT NOT NULL, at INTEGER NOT NULL, segment INTEGER NOT NULL,
    PRIMARY KEY(session,seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS pm_tombstone(id TEXT PRIMARY KEY) WITHOUT ROWID;
"""


def _time(now):
    if type(now) is not int or not 0 <= now < (1 << 63) - RETENTION_MS:
        raise ValueError("expected UTC milliseconds")
    return now


def _load(db, sid):
    row = db.execute("SELECT * FROM pm_session WHERE session=?", (assert_id(sid),)).fetchone()
    if not row:
        raise ValueError("unknown or withdrawn session")
    return Session.read(row)


def _symbol(value, choices):
    if type(value) is not str or value not in choices:
        raise ValueError("unknown symbol")


class TraceStore:
    """One file per user in the application's private data directory.

    Time is explicitly supplied so recorded, replay and test clocks cannot mix.
    Call due() from the retention coordinator, which also withdraws versions
    before calling delete(). Limit exhaustion stops capture; it never evicts
    evidence without revocation. Missing end markers are not training evidence.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._writers: set[str] = set()
        self._lost: set[str] = set()
        with self.transaction() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def transaction(self, *, write=False):
        with closing(sqlite3.connect(self.path, timeout=2)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA secure_delete=ON")
            page = db.execute("PRAGMA page_size").fetchone()[0]
            db.execute(f"PRAGMA max_page_count={max(1, LIMIT_BYTES // page)}")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def start(self, profile: Profile, mode: str, *, consent: bool, now: int, parent=None, origin=None) -> str:
        if consent is not True or type(profile) is not Profile:
            raise ValueError("scope and explicit consent required")
        _symbol(mode, _MODES)
        _time(now)
        sid = uuid.uuid4().hex
        with self.transaction(write=True) as db:
            # A delete frees space inside an existing page without shrinking
            # the file. At the limit SQLite may still place a row there. Let
            # max_page_count enforce growth and propagate SQLITE_FULL.
            if self.path.stat().st_size > LIMIT_BYTES:
                raise ValueError("trace storage limit")
            if parent is not None:
                source = _load(db, parent)
                if (
                    mode != "correction"
                    or source.profile != profile.key
                    or source.status != "finished"
                    or source.has_gap
                    or now < source.ended_at
                    or now - source.started_at >= RETENTION_MS
                    or origin is not None
                    and origin != source.origin
                ):
                    raise ValueError("invalid correction parent")
                origin = source.origin
            origin = sid if origin is None else assert_id(origin)
            # A replay may identify its source by a previous session's ID instead
            # of its canonical group. Resolve before either quorum or deletion.
            alias = db.execute("SELECT origin FROM pm_session WHERE session=?", (origin,)).fetchone()
            if alias:
                origin = alias[0]
            if db.execute(
                "SELECT 1 FROM pm_tombstone WHERE id=? AND NOT EXISTS (SELECT 1 FROM pm_session WHERE origin=? AND status!='withdrawn')",
                (origin, origin),
            ).fetchone():
                raise ValueError("withdrawn source")
            if db.execute("SELECT 1 FROM pm_session WHERE origin=? AND profile<>?", (origin, profile.key)).fetchone():
                raise ValueError("cross-profile source")
            # Preallocate opaque tombstones before accepting any data, in the
            # same transaction. A reserved key becomes a tombstone when the
            # last session is removed; revocation needs no extra DB pages.
            db.executemany("INSERT OR IGNORE INTO pm_tombstone VALUES(?)", [(sid,), (origin,)])
            db.execute(
                "INSERT INTO pm_session VALUES(?,?,?,?,?,?,NULL,'active',0,?,?,0,?,0)",
                (sid, profile.key, mode, origin, parent, now, len(profile.fields), len(profile.buttons), now),
            )
        self._writers.add(sid)
        return sid

    @contextmanager
    def _owner(self, session, statuses, now=None):
        """Persist a clock discontinuity or expiry even when refusing its event."""
        if assert_id(session) not in self._writers:
            raise ValueError("not the recording owner")
        if session in self._lost and "interrupted" not in statuses:
            raise ValueError("capture interrupted by a storage error")
        try:
            with self.transaction(write=True) as db:
                info = _load(db, session)
                if info.status not in statuses:
                    raise ValueError("not recording in requested state")
                if now is None or info.last_at <= _time(now) < info.started_at + SESSION_MS:
                    yield db, info
                    return
                db.execute("UPDATE pm_session SET status='expired',has_gap=1 WHERE session=?", (session,))
        except (sqlite3.Error, OSError):
            # Persisting a gap may itself fail. The writer cannot continue
            # after a lost event. A crash leaves an unsealed session.
            self._lost.add(session)
            raise
        raise ValueError("session expired or clock moved backwards")

    def append(self, session, seq: int, kind: str, slot: int, state: str, *, now: int, actor="unknown") -> bool:
        """Append once. Duplicate delivery returns False. Conflicting events seal a gap."""
        _symbol(kind, ("edit", "invoke", "state", "gap"))
        _symbol(state, STATES)
        _symbol(actor, _ACTORS)
        _time(now)
        if type(seq) is not int or not 1 <= seq < 1 << 63 or type(slot) is not int:
            raise ValueError("invalid sequence or slot")
        with self._owner(session, ("active",)) as (db, info):
            limit = {"edit": info.nfields, "invoke": info.nbuttons}.get(kind)
            if (limit is None and slot != -1) or (limit is not None and not 0 <= slot < limit):
                raise ValueError("unbound slot")
            if kind == "gap" and state != "unknown":
                raise ValueError("a gap cannot have a known state")
            event = (session, seq, kind, slot, state, actor, now, info.segment)
            if seq <= info.last_seq:
                old = db.execute("SELECT * FROM pm_event WHERE session=? AND seq=?", (session, seq)).fetchone()
                if old == event:
                    return False
            if seq == info.last_seq + 1 and info.last_at <= now < info.started_at + SESSION_MS:
                db.execute("INSERT INTO pm_event VALUES(?,?,?,?,?,?,?,?)", event)
                db.execute(
                    "UPDATE pm_session SET last_seq=?,last_at=?,has_gap=has_gap OR ? WHERE session=?",
                    (seq, now, kind == "gap", session),
                )
                return True
            db.execute("UPDATE pm_session SET has_gap=1,status='interrupted' WHERE session=?", (session,))
        raise ValueError("sequence conflict or expired consent")

    def active(self, session, *, now: int) -> bool:
        """The live source polls this even while no new events are arriving.

        A positive answer is not a lease. append() still checks every write
        in its own transaction, including concurrent user-initiated deletion.
        """
        _time(now)
        if assert_id(session) not in self._writers or session in self._lost:
            return False
        with self.transaction() as db:
            row = db.execute(
                "SELECT last_at,started_at FROM pm_session WHERE session=? AND status='active'", (session,)
            ).fetchone()
            return row is not None and row[0] <= now < row[1] + SESSION_MS

    def pause(self, session):
        with self._owner(session, ("active",)) as (db, _):
            db.execute("UPDATE pm_session SET status='paused' WHERE session=?", (session,))

    def resume(self, session, *, consent: bool, now: int):
        if consent is not True:
            raise ValueError("renewed consent required")
        with self._owner(session, ("paused",), _time(now)) as (db, _):
            db.execute(
                "UPDATE pm_session SET status='active',segment=segment+1,last_at=? WHERE session=?", (now, session)
            )

    def finish(self, session, *, now: int):
        """Closing an interrupted session permits review only, never promotion."""
        _time(now)
        with self._owner(session, ("active", "paused", "expired", "interrupted")) as (db, info):
            interrupted = session in self._lost or info.status in ("expired", "interrupted") or now < info.last_at
            # A stop timer can fire slightly late. append() already rejected
            # events at or after the deadline. Do not discard the valid prefix.
            closed_at = min(now, info.started_at + SESSION_MS)
            db.execute(
                "UPDATE pm_session SET status=?,ended_at=?,has_gap=? WHERE session=?",
                ("interrupted" if interrupted else "finished", closed_at, info.has_gap or interrupted, session),
            )
        self._writers.discard(session)
        self._lost.discard(session)

    def visible(self, *, now: int, session=None):
        """Apply the same group deadline and withdrawal filter in a single snapshot."""
        cutoff = _time(now) - RETENTION_MS
        with self.transaction() as db:
            query = """SELECT * FROM pm_session s WHERE s.status NOT IN ('withdrawn','expired')
                 AND NOT EXISTS (SELECT 1 FROM pm_session g WHERE g.origin=s.origin AND g.started_at<=?)"""
            if session is None:
                return tuple(Session.read(r) for r in db.execute(query + " ORDER BY started_at,rowid", (cutoff,)))
            if not db.execute(query + " AND session=?", (cutoff, assert_id(session))).fetchone():
                raise ValueError("unavailable trace")
            rows = db.execute("SELECT * FROM pm_event WHERE session=? ORDER BY seq", (session,))
            return tuple(Event(*row) for row in rows)

    def sessions(self) -> tuple[Session, ...]:
        with self.transaction() as db:
            return tuple(Session.read(r) for r in db.execute("SELECT * FROM pm_session ORDER BY started_at,rowid"))

    def events(self, session) -> tuple[Event, ...]:
        with self.transaction() as db:
            query = "SELECT * FROM pm_event WHERE session=? ORDER BY seq"
            return tuple(Event(*row) for row in db.execute(query, (assert_id(session),)))

    def exists(self, session) -> bool:
        """Is this a sealed session eligible for offline review?"""
        with self.transaction() as db:
            return bool(
                db.execute(
                    "SELECT 1 FROM pm_session WHERE session=? AND status='finished'",
                    (assert_id(session),),
                ).fetchone()
            )

    def due(self, *, now: int) -> tuple[str, ...]:
        with self.transaction() as db:
            return tuple(
                r[0]
                for r in db.execute(
                    "SELECT session FROM pm_session WHERE started_at<=? ORDER BY started_at,rowid",
                    (_time(now) - RETENTION_MS,),
                )
            )

    def related(self, session) -> tuple[str, ...]:
        with self.transaction() as db:
            return tuple(
                r[0]
                for r in db.execute(
                    "SELECT session FROM pm_session WHERE origin=(SELECT origin FROM pm_session WHERE session=?)",
                    (assert_id(session),),
                )
            )

    def delete(self, session):
        """Revoke all copies and corrections of the same origin. Only opaque tombstones survive."""
        with self.transaction(write=True) as db:
            row = db.execute("SELECT origin FROM pm_session WHERE session=?", (assert_id(session),)).fetchone()
            if row is None:
                return
            ids = [r[0] for r in db.execute("SELECT session FROM pm_session WHERE origin=?", row)]
            db.execute("DELETE FROM pm_session WHERE origin=?", row)
        self._writers.difference_update(ids)
        self._lost.difference_update(ids)
