"""Incremental, purely symbolic discovery. Only reviewable hypotheses leave this module."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .contract import Draft, Pattern, assert_id
from .trace import Event, Session, TraceStore, RETENTION_MS, _time

# A change to segmentation must invalidate cached spans, including empty sessions.
_REVISION = 3
# Same result horizon as the existing desktop controller. Later notifications
# stay inspectable but are not assigned to the last action by proximity.
_RESULT_MS = 6_000
_ELIGIBLE = """
    s.status='finished' AND s.ended_at<=?
    AND NOT EXISTS (SELECT 1 FROM pm_session stale
                    WHERE stale.origin=s.origin AND stale.started_at<=?)
"""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pm_cursor(
    session TEXT PRIMARY KEY REFERENCES pm_session(session) ON DELETE CASCADE,
    revision INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS pm_span(
    session TEXT REFERENCES pm_session(session) ON DELETE CASCADE,
    first_seq INTEGER, last_seq INTEGER, pattern TEXT,
    PRIMARY KEY(session,first_seq,last_seq,pattern)
) WITHOUT ROWID;
"""


@dataclass(frozen=True)
class Span:
    session: str
    first_seq: int
    last_seq: int
    pattern: Pattern


def _episodes(info: Session, events):
    """Match bounded edit → invocation → changed result on a single object.

    State notifications have no execution authority. In particular a second
    attempt before a result, or an invalid result followed by a spontaneous
    change, cannot account for a successful call. After a discontinuity only
    an independently complete episode may be used.
    """
    segment = 0
    fields: list[int] = []
    first = None
    pending = None
    # A linked parent establishes provenance, never that input or object
    # identity survived across recording sessions.
    failed = None
    state = None
    damaged = False
    for event in events:
        action = event.kind in ("edit", "invoke")
        wrong_actor = action and event.actor not in ("unknown", "skydive" if info.mode == "skydive" else "user")
        gap = event.kind == "gap" or event.state == "unknown" or wrong_actor
        if gap or event.segment != segment:
            fields.clear()
            first = pending = failed = state = None
            segment = event.segment
            damaged = False
            if gap:
                continue

        if event.kind == "edit":
            # Editing is itself an intervention. Once inputs may have
            # changed, a recovery cannot be attributed to waiting alone.
            failed = None
            if pending:
                # There was no unambiguous final result before this new input.
                damaged = True
                pending = None
            if first is None:
                first = event.seq
            if not fields or fields[-1] != event.slot:
                if event.slot in fields:  # non-contiguous revisit: a hidden dependency
                    damaged = True
                else:
                    fields.append(event.slot)
            state = event.state
            continue

        if event.kind == "invoke":
            if pending or event.state == "ready" or state == "ready":
                damaged = True
            if pending is None:
                pending = event
            if first is None:
                first = event.seq
            state = event.state
            continue

        state = event.state
        if state not in ("invalid", "ready"):
            continue
        if pending is None:
            if state == "ready":
                # A result already present before a call cannot be its effect.
                fields.clear()
                first = failed = None
                damaged = False
            continue

        before, button = pending.state, pending.slot
        damaged |= event.at - pending.at > _RESULT_MS
        if not damaged and state == "invalid" and before in ("checking", "invalid"):
            wait = "valid" if before == "checking" else "none"
            guard = Pattern("guard", (), button, wait, before)
            yield Span(info.session, pending.seq, event.seq, guard)
            failed = pending if before == "checking" else None
        elif not damaged and state == "ready" and before in ("valid", "idle"):
            # A corrected attempt can suggest *observation*, never automatic retry.
            if failed and failed.slot == button and before == "valid":
                recovery = Pattern("recovery", (), button, "valid", "checking")
                yield Span(info.session, failed.seq, event.seq, recovery)
            if fields or (not info.nfields and failed is None):
                wait = "valid" if before == "valid" else "none"
                for kind in ("program", "semantic"):
                    condition = "any" if kind == "program" else before
                    yield Span(info.session, first, event.seq, Pattern(kind, tuple(fields), button, wait, condition))
            failed = None
        else:
            failed = None
        pending = first = None
        fields.clear()
        damaged = False


def _stream(db, sid):
    for row in db.execute("SELECT * FROM pm_event WHERE session=? ORDER BY seq", (sid,)):
        yield Event(*row)


class Miner:
    """A closed session is immutable. Its spans and cursor are committed together.

    The reader never holds a writer lock during analysis. Recheck session
    liveness in the write transaction so a deletion wins over a stalled worker.
    Multiple workers may examine a session but only one commits its spans.
    """

    def __init__(self, store: TraceStore):
        self.store = store
        self.last_processed = 0
        with self.store.transaction() as db:
            db.executescript(_SCHEMA)

    def evidence(self, session) -> tuple[Span, ...]:
        with self.store.transaction() as db:
            rows = db.execute(
                "SELECT first_seq,last_seq,pattern FROM pm_span JOIN pm_cursor USING(session)"
                " WHERE session=? AND revision=? ORDER BY first_seq,last_seq,pattern",
                (assert_id(session), _REVISION),
            )
            return tuple(Span(session, start, end, Pattern.decode(body)) for start, end, body in rows)

    def _process_one(self, info):
        sid = info.session
        with self.store.transaction() as db:
            spans = tuple(_episodes(info, _stream(db, sid)))
        with self.store.transaction(write=True) as db:
            changed = db.execute(
                "INSERT INTO pm_cursor SELECT session,? FROM pm_session WHERE session=? AND status='finished'"
                " ON CONFLICT(session) DO UPDATE SET revision=excluded.revision WHERE revision<>excluded.revision",
                (_REVISION, sid),
            ).rowcount
            if changed:
                db.execute("DELETE FROM pm_span WHERE session=?", (sid,))
                db.executemany(
                    "INSERT INTO pm_span VALUES(?,?,?,?)",
                    ((sid, s.first_seq, s.last_seq, s.pattern.encode()) for s in spans),
                )
        self.last_processed += changed

    def process(self, *, now=None) -> list[Draft]:
        """Rebuild only newly closed sessions. Pass the active clock for retention filtering."""
        self.last_processed = 0
        latest = (1 << 63) - 1 if now is None else _time(now)
        cutoff = -1 if now is None else latest - RETENTION_MS
        with self.store.transaction() as db:
            rows = db.execute(
                "SELECT s.* FROM pm_session s LEFT JOIN pm_cursor c USING(session)"
                f" WHERE {_ELIGIBLE} AND (revision IS NULL OR revision<>?)"
                " ORDER BY s.started_at,s.rowid",
                (latest, cutoff, _REVISION),
            )
            pending = [Session.read(row) for row in rows]
        for info in pending:
            self._process_one(info)

        groups = defaultdict(dict)
        automatic = {}
        with self.store.transaction() as db:
            rows = db.execute(
                "SELECT DISTINCT s.profile,p.pattern,s.origin,s.mode,s.session FROM pm_span p"
                " JOIN pm_session s USING(session) JOIN pm_cursor c USING(session)"
                f" WHERE {_ELIGIBLE} AND revision=?"
                " ORDER BY s.started_at,s.rowid",
                (latest, cutoff, _REVISION),
            )
            for profile, body, origin, mode, sid in rows:
                key = (profile, body)
                if mode == "skydive":
                    # Automatic repeats never augment human support or routine quorum.
                    automatic.setdefault(key, sid)
                    continue
                bucket = groups[key]
                if origin not in bucket or (bucket[origin][0] == "routine" and mode != "routine"):
                    bucket[origin] = mode, sid

        drafts = []
        for key in sorted(groups.keys() | automatic.keys()):
            profile, body = key
            group = groups[key]
            sources = tuple(sid for _, sid in group.values())
            if len(group) < 2 and not any(mode in ("demo", "correction") for mode, _ in group.values()):
                if key not in automatic:
                    continue
                sources = (automatic[key],)
            drafts.append(Draft(profile, Pattern.decode(body), sources))
        return drafts
