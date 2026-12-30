"""Durable, versioned projection of reviewed procedural memories, independent of traces."""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from time import time_ns
from uuid import uuid4

from .contract import Draft, Pattern, assert_id
from .ranking import DORMANT_MS, RECENT_LIMIT, RECENT_MS, estimate


@dataclass(frozen=True)
class Entry:
    mid: str
    profile: str
    pattern: Pattern | None  # irreversible withdrawal leaves a tombstone only
    sources: tuple[str, ...]
    status: str
    version: int
    validation: str


_SCHEMA = """
CREATE TABLE manifest(
 id INTEGER PRIMARY KEY CHECK(id=1), instance TEXT NOT NULL,
 epoch INTEGER NOT NULL, schema_version INTEGER NOT NULL
);
CREATE TABLE memory(
 mid TEXT PRIMARY KEY, family TEXT NOT NULL, version INTEGER NOT NULL,
 parent TEXT REFERENCES memory(mid), profile TEXT NOT NULL,
 kind TEXT NOT NULL, button INTEGER NOT NULL, body TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('active','sleeping','superseded','revoked','withdrawn')),
 validation TEXT NOT NULL UNIQUE, created INTEGER NOT NULL, updated INTEGER NOT NULL,
 checked INTEGER NOT NULL, UNIQUE(family,version)
);
CREATE INDEX active_items ON memory(profile,kind,status,button);
CREATE UNIQUE INDEX active_body ON memory(profile,body) WHERE status IN ('active','sleeping');
CREATE TABLE evidence(
 mid TEXT NOT NULL REFERENCES memory(mid), source TEXT NOT NULL,
 PRIMARY KEY(mid,source)
);
CREATE INDEX by_source ON evidence(source);
CREATE TABLE withdrawal(source TEXT PRIMARY KEY);
CREATE TABLE review(
 validation TEXT PRIMARY KEY, mid TEXT NOT NULL REFERENCES memory(mid),
 checked INTEGER NOT NULL
);
CREATE TABLE usage(
 mid TEXT NOT NULL REFERENCES memory(mid), run TEXT NOT NULL,
 outcome TEXT NOT NULL CHECK(outcome IN ('success','failure','unknown')),
 used INTEGER NOT NULL,
 PRIMARY KEY(mid,run)
);
CREATE INDEX by_time ON usage(mid,used);
CREATE TABLE vote(
 mid TEXT NOT NULL, run TEXT NOT NULL, rated INTEGER NOT NULL,
 positive INTEGER NOT NULL CHECK(positive IN (0,1)),
 PRIMARY KEY(mid,run,rated),
 FOREIGN KEY(mid,run) REFERENCES usage(mid,run) ON DELETE CASCADE
) WITHOUT ROWID;
"""


def _time(value: int) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("invalid UTC milliseconds")
    return value


def _approved(approved, validation, now):
    if approved is not True:
        raise ValueError("explicit approval required")
    assert_id(validation)
    _time(now)


def _one(db, mid):
    row = db.execute("SELECT * FROM memory WHERE mid=?", (assert_id(mid),)).fetchone()
    if row is None:
        raise ValueError("unknown memory")
    return row


def _entry(db, row):
    deleted = row["status"] == "withdrawn"
    pattern = None if deleted else Pattern.decode(row["body"])
    if pattern is not None and (pattern.kind != row["kind"] or pattern.button != row["button"]):
        raise ValueError("inconsistent memory index")
    sources = tuple(
        assert_id(r[0]) for r in db.execute("SELECT source FROM evidence WHERE mid=? ORDER BY source", (row["mid"],))
    )
    if not sources and not deleted:
        raise ValueError("missing memory evidence")
    return Entry(
        assert_id(row["mid"]),
        assert_id(row["profile"]),
        pattern,
        sources,
        row["status"],
        row["version"],
        assert_id(row["validation"]),
    )


def _estimate(db, entry, now):
    latest = db.execute(
        """SELECT used,outcome,
                  (SELECT positive FROM vote v WHERE v.mid=u.mid AND v.run=u.run AND rated<=?
                   ORDER BY rated DESC LIMIT 1)
           FROM usage u
           WHERE mid=? AND used<=? ORDER BY used DESC,rowid DESC LIMIT ?""",
        (now, entry.mid, now, RECENT_LIMIT),
    )
    return estimate(latest, len(entry.sources), now=now)


def _set_status(db, mid, status, now):
    db.execute("UPDATE memory SET status=?,updated=max(updated,?) WHERE mid=?", (status, now, mid))


def _advance(db):
    db.execute("UPDATE manifest SET epoch=epoch+1 WHERE id=1")


class Catalog:
    """Use create=False when opening a deployed library. Missing state must not mean allow.

    Changes to the published set and its epoch commit together. Recording or
    rating an already chosen program only influences later selections.
    """

    def __init__(self, path: Path, *, create=True):
        self.path = Path(path).resolve()
        self._uri = self.path.as_uri() + "?mode=rw"
        if create:
            with closing(sqlite3.connect(self.path, isolation_level=None)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").fetchone():
                    for ddl in _SCHEMA.split(";"):
                        if ddl.strip():
                            db.execute(ddl)
                    db.execute("INSERT INTO manifest VALUES(1,?,0,1)", (uuid4().hex,))
        with self._open() as db:
            self._instance = self._stamp(db)[0]

    @staticmethod
    def _stamp(db):
        row = db.execute("SELECT instance,epoch,schema_version FROM manifest WHERE id=1").fetchone()
        if row is None or row[2] != 1:
            raise ValueError("missing or incompatible publication manifest")
        return assert_id(row[0]), row[1]

    @contextmanager
    def _open(self, *, write=False):
        with closing(sqlite3.connect(self._uri, uri=True, isolation_level=None, timeout=1)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            if write:
                db.execute("PRAGMA secure_delete=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if hasattr(self, "_instance") and self._stamp(db)[0] != self._instance:
                raise ValueError("library was replaced")
            yield db

    def identity(self) -> str:
        return self._instance

    def epoch(self) -> int:
        with self._open() as db:
            return self._stamp(db)[1]

    def check_epoch(self, identity: str, epoch: int) -> bool:
        with self._open() as db:
            return self._stamp(db) == (assert_id(identity), _time(epoch))

    def entries(self) -> list[Entry]:
        with self._open() as db:
            rows = db.execute("SELECT * FROM memory WHERE status!='withdrawn' ORDER BY rowid")
            return [_entry(db, row) for row in rows]

    def get(self, mid: str) -> Entry:
        with self._open() as db:
            return _entry(db, _one(db, mid))

    def publish(self, draft: Draft, *, approved: bool, validation: str, now: int, replace: str | None = None) -> str:
        """Called after the reviewer has checked the evidence and bound the validation to this draft."""
        _approved(approved, validation, now)
        if type(draft) is not Draft or type(draft.pattern) is not Pattern:
            raise ValueError("invalid draft")
        if replace is not None:
            assert_id(replace)
        p = draft.pattern
        with self._open(write=True) as db:
            for source in draft.sources:
                if db.execute("SELECT 1 FROM withdrawal WHERE source=?", (source,)).fetchone():
                    raise ValueError("withdrawn evidence")
            existing = db.execute("SELECT mid FROM review WHERE validation=?", (validation,)).fetchone()
            if existing:
                row = _one(db, existing[0])
                e = _entry(db, row)
                if (
                    e.validation == validation
                    and e.status == "active"
                    and row["parent"] == replace
                    and e.profile == draft.profile
                    and e.pattern == p
                    and e.sources == tuple(sorted(draft.sources))
                ):
                    return e.mid
                raise ValueError("validation already used")

            mid = family = uuid4().hex
            version = 1
            if replace is not None:
                previous = _one(db, replace)
                if (
                    previous["status"] != "active"
                    or previous["profile"] != draft.profile
                    or previous["kind"] != p.kind
                    or now < previous["created"]
                    or (p.kind == "guard" and previous["body"] != p.encode())
                ):
                    raise ValueError("illegal supersession")
                family = previous["family"]
                version = db.execute("SELECT max(version)+1 FROM memory WHERE family=?", (family,)).fetchone()[0]
                _set_status(db, replace, "superseded", now)
            if db.execute(
                "SELECT mid FROM memory WHERE profile=? AND body=? AND status IN ('active','sleeping')",
                (draft.profile, p.encode()),
            ).fetchone():
                raise ValueError("duplicate pattern requires explicit replacement")
            db.execute(
                "INSERT INTO memory VALUES(?,?,?,?,?,?,?,?,'active',?,?,?,?)",
                (mid, family, version, replace, draft.profile, p.kind, p.button, p.encode(), validation, now, now, now),
            )
            db.executemany("INSERT INTO evidence VALUES(?,?)", ((mid, s) for s in draft.sources))
            db.execute("INSERT INTO review VALUES(?,?,?)", (validation, mid, now))
            _advance(db)
            return mid

    def guards(self, profile: str, button: int) -> list[Entry]:
        """Guards are conjoined. No score, age, rating or shortlist limit applies."""
        if type(button) is not int or not 0 <= button < 12:
            raise ValueError("invalid button")
        with self._open() as db:
            rows = db.execute(
                "SELECT * FROM memory WHERE profile=? AND kind='guard' AND status='active' AND button=? ORDER BY rowid",
                (assert_id(profile), button),
            )
            return [_entry(db, row) for row in rows]

    def related(self, profile: str, button: int) -> list[Entry]:
        with self._open() as db:
            rows = db.execute(
                """SELECT * FROM memory WHERE profile=? AND kind IN ('recovery','semantic')
                   AND status='active' AND button=? ORDER BY rowid""",
                (assert_id(profile), button),
            )
            return [_entry(db, row) for row in rows]

    def decision_inputs(self, profile, button, *, now):
        """One consistent snapshot. Reject overloaded buckets without hiding candidates."""
        with self._open() as db:
            check_capacity(db, profile, button)
            view = _DuringRead(db)
            programs = view.rank(profile, now=now, button=button)
            return self._stamp(db)[1], programs, view.guards(profile, button), view.related(profile, button)

    def uncertain(self, mid, *, now):
        with self._open() as db:
            return _uncertain(db, _one(db, mid), now)

    def rank(self, profile: str, *, now: int, policy="dynamic", button=None) -> list[Entry]:
        """Rank within one application/goal/version. Caller must still check live applicability."""
        _time(now)
        if policy not in ("static", "frequency", "dynamic"):
            raise ValueError("unknown ranking policy")
        with self._open() as db:
            rows = db.execute(
                """SELECT * FROM memory WHERE profile=? AND kind='program' AND status='active'
                   AND checked<=? AND (? IS NULL OR button=?) ORDER BY created,rowid""",
                (assert_id(profile), now, button, button),
            )
            entries = [_entry(db, row) for row in rows]
            if policy == "dynamic":
                entries.sort(key=lambda e: _estimate(db, e, now).score, reverse=True)
            elif policy == "frequency":

                def uses(e):
                    return db.execute("SELECT count(*) FROM usage WHERE mid=? AND used<=?", (e.mid, now)).fetchone()[0]

                entries.sort(key=uses, reverse=True)
            return entries

    def record(self, mid: str, run: str, outcome: str, *, now: int) -> bool:
        """One immutable outcome per version and run, independent of exposure."""
        if outcome not in ("success", "failure", "unknown"):
            raise ValueError("invalid outcome")
        _time(now)
        assert_id(run)
        with self._open(write=True) as db:
            row = _one(db, mid)
            if row["status"] != "active" or now < row["created"]:
                raise ValueError("inactive or future memory")
            old = db.execute("SELECT outcome FROM usage WHERE mid=? AND run=?", (mid, run)).fetchone()
            if old:
                if old[0] != outcome:
                    raise ValueError("inconsistent replay")
                return False
            db.execute("INSERT INTO usage(mid,run,outcome,used) VALUES(?,?,?,?)", (mid, run, outcome, now))
            db.execute("UPDATE memory SET updated=max(updated,?) WHERE mid=?", (now, mid))
            return True

    def feedback(self, mid: str, run: str, positive: bool, *, now: int) -> bool:
        if type(positive) is not bool:
            raise ValueError("explicit vote required")
        _time(now)
        assert_id(run)
        with self._open(write=True) as db:
            if _one(db, mid)["status"] != "active":
                raise ValueError("inactive memory")
            row = db.execute(
                """SELECT used,rated,positive FROM usage LEFT JOIN vote USING(mid,run)
                   WHERE mid=? AND run=? ORDER BY rated DESC LIMIT 1""",
                (mid, run),
            ).fetchone()
            if not row or row["used"] > now:
                raise ValueError("no prior use")
            if row["positive"] == positive:
                return False
            if row["rated"] is not None and row["rated"] >= now:
                raise ValueError("stale feedback revision")
            db.execute("INSERT INTO vote VALUES(?,?,?,?)", (mid, run, now, positive))
            db.execute("UPDATE memory SET updated=max(updated,?) WHERE mid=?", (now, mid))
            return True

    def cold_preview(self, profile: str, *, now: int, turn: int) -> Entry | None:
        """Review-only rotation outside the shortlist. Sleeping entries still need revalidation."""
        with self._open() as db:
            rows = db.execute(
                """SELECT * FROM memory m WHERE profile=? AND kind='program' AND checked<=?
                   AND status IN ('active','sleeping') AND NOT EXISTS
                   (SELECT 1 FROM usage u WHERE u.mid=m.mid AND used<=?)
                   ORDER BY created,rowid""",
                (assert_id(profile), _time(now), now),
            ).fetchall()
            return _entry(db, rows[_time(turn) % len(rows)]) if rows else None

    def stats(self, mid: str, *, now: int) -> dict:
        """Rates are undefined in the absence of known outcomes or explicit votes."""
        _time(now)
        with self._open() as db:
            row = _one(db, mid)
            e = _entry(db, row)
            estimate_now = _estimate(db, e, now)
            counts = db.execute(
                """SELECT count(*) AS uses, max(used) AS last_used,
                          max(CASE WHEN outcome='success' THEN used END) AS last_success,
                          count(*) FILTER(WHERE outcome='success') AS successes,
                          count(*) FILTER(WHERE outcome='failure') AS failures,
                          count(*) FILTER(WHERE outcome='unknown') AS unknowns,
                          count(*) FILTER(WHERE rated<=:now AND positive=1) AS up,
                          count(*) FILTER(WHERE rated<=:now AND positive=0) AS down,
                          count(*) FILTER(WHERE used>=:start) AS recent,
                          count(*) FILTER(WHERE used>=:start AND outcome='success') AS recent_ok,
                          count(*) FILTER(WHERE used>=:start AND outcome='failure') AS recent_failed
                   FROM usage u LEFT JOIN vote v ON v.mid=u.mid AND v.run=u.run AND
                         v.rated=(SELECT MAX(rated) FROM vote t WHERE t.mid=u.mid AND t.run=u.run AND rated<=:now)
                   WHERE u.mid=:mid AND used<=:now""",
                {"now": now, "start": now - RECENT_MS, "mid": mid},
            ).fetchone()
            verified = counts["successes"] + counts["failures"]
            votes = counts["up"] + counts["down"]
            recent_known = counts["recent_ok"] + counts["recent_failed"]
            return {
                "memory_id": mid,
                "version": e.version,
                "profile": e.profile,
                "kind": row["kind"],
                "status": e.status,
                "created_at": row["created"],
                "updated_at": row["updated"],
                "last_used_at": counts["last_used"],
                "last_verified_at": max(row["checked"], counts["last_success"] or 0),
                "use_count": counts["uses"],
                "success_count": counts["successes"],
                "failure_count": counts["failures"],
                "unknown_count": counts["unknowns"],
                "verified_success_rate": counts["successes"] / verified if verified else None,
                "positive_feedback_count": counts["up"],
                "negative_feedback_count": counts["down"],
                "feedback_rate": counts["up"] / votes if votes else None,
                "recent_window_ms": RECENT_MS,
                "recent_use_count": counts["recent"],
                "recent_success_count": counts["recent_ok"],
                "recent_failure_count": counts["recent_failed"],
                "recent_success_rate": counts["recent_ok"] / recent_known if recent_known else None,
                "independent_evidence_count": len(e.sources),
                "source_refs": list(e.sources),
                "confidence": estimate_now.confidence,
                "needs_review": _uncertain(db, row, now),
                "score": estimate_now.score,
                "explanation": estimate_now.details(),
            }

    def pause(self, mid: str, *, now: int):
        _time(now)
        with self._open(write=True) as db:
            row = _one(db, mid)
            if row["status"] != "active" or row["kind"] != "program":
                raise ValueError("only active programs can sleep")
            _set_status(db, mid, "sleeping", now)
            _advance(db)

    def maintain(self, *, now: int) -> int:
        """Put stale low-utility programs to sleep. No automatic deletion or promotion."""
        _time(now)
        with self._open(write=True) as db:
            changed = db.execute(
                """UPDATE memory SET status='sleeping',updated=max(updated,?)
                   WHERE kind='program' AND status='active' AND checked<=?
                     AND mid NOT IN (SELECT mid FROM usage WHERE used>?)
                     AND mid NOT IN (
                       SELECT mid FROM usage GROUP BY mid HAVING sum(outcome='success')>=3
                         AND sum(outcome='success')*2>count(*)
                     )""",
                (now, now - DORMANT_MS, now - DORMANT_MS),
            ).rowcount
            if changed:
                _advance(db)
            return changed

    def revalidate(self, mid: str, *, approved: bool, validation: str, now: int):
        _approved(approved, validation, now)
        with self._open(write=True) as db:
            row = _one(db, mid)
            if row["status"] not in ("active", "sleeping") or now < row["updated"]:
                raise ValueError("not eligible for revalidation")
            if db.execute("SELECT 1 FROM review WHERE validation=?", (validation,)).fetchone():
                raise ValueError("fresh validation required")
            db.execute("INSERT INTO review VALUES(?,?,?)", (validation, mid, now))
            db.execute(
                "UPDATE memory SET status='active',validation=?,checked=?,updated=? WHERE mid=?",
                (validation, now, now, mid),
            )
            _advance(db)

    def rollback(self, mid: str, *, approved: bool, now: int) -> str:
        """Return only to the immediate predecessor whose evidence is still authorized."""
        if approved is not True:
            raise ValueError("explicit approval required")
        _time(now)
        with self._open(write=True) as db:
            row = _one(db, mid)
            if not row["parent"] or row["status"] != "active" or now < row["updated"]:
                raise ValueError("no eligible rollback")
            parent = _one(db, row["parent"])
            if (
                parent["status"] != "superseded"
                or parent["family"] != row["family"]
                or parent["kind"] != row["kind"]
                or parent["profile"] != row["profile"]
                or (parent["kind"] == "guard" and parent["body"] != row["body"])
            ):
                raise ValueError("previous revision unavailable")
            e = _entry(db, parent)
            if (
                e.pattern is None
                or db.execute("SELECT 1 FROM evidence JOIN withdrawal USING(source) WHERE mid=?", (e.mid,)).fetchone()
            ):
                raise ValueError("previous revision withdrawn")
            if db.execute(
                """SELECT 1 FROM memory WHERE profile=? AND body=?
                   AND mid!=? AND status IN ('active','sleeping')""",
                (e.profile, e.pattern.encode(), mid),
            ).fetchone():
                raise ValueError("previous pattern already published separately")
            _set_status(db, mid, "superseded", now)
            _set_status(db, e.mid, "active", now)
            _advance(db)
            return e.mid

    def revoke(self, mid: str, *, now: int | None = None):
        """Explicit permanent disable, including a currently superseded revision."""
        now = time_ns() // 1_000_000 if now is None else _time(now)
        with self._open(write=True) as db:
            if _one(db, mid)["status"] not in ("withdrawn", "revoked"):
                _set_status(db, mid, "revoked", now)
                _advance(db)

    def withdrawn_sources(self) -> list[str]:
        with self._open() as db:
            return [assert_id(r[0]) for r in db.execute("SELECT source FROM withdrawal ORDER BY rowid")]

    def revoked_source(self, session: str) -> bool:
        with self._open() as db:
            return db.execute("SELECT 1 FROM withdrawal WHERE source=?", (assert_id(session),)).fetchone() is not None

    def withdraw(self, session: str, *, now: int | None = None):
        """Persist a source tombstone before the caller removes raw data.

        Even unpublished/deferred sources must be blocked from late publication.
        Keep version identity for auditing but forget source links and usage.
        """
        now = time_ns() // 1_000_000 if now is None else _time(now)
        assert_id(session)
        with self._open(write=True) as db:
            if db.execute("INSERT OR IGNORE INTO withdrawal VALUES(?)", (session,)).rowcount:
                mids = db.execute("SELECT mid FROM evidence WHERE source=?", (session,)).fetchall()
                for (mid,) in mids:
                    self._forget(db, mid, now)
                _advance(db)

    @staticmethod
    def _forget(db, mid, now):
        db.execute(
            """UPDATE memory SET status='withdrawn',kind='withdrawn',button=-1,body='',
               updated=max(updated,?) WHERE mid=?""",
            (now, mid),
        )
        db.execute("DELETE FROM usage WHERE mid=?", (mid,))
        db.execute("DELETE FROM evidence WHERE mid=?", (mid,))

    def forget(self, mid, *, now: int):
        """Expire a derivative without revoking separately retained artifacts."""
        _time(now)
        with self._open(write=True) as db:
            if _one(db, mid)["status"] != "withdrawn":
                self._forget(db, mid, now)
                _advance(db)

    @contextmanager
    def publication_lock(self, identity, epoch):
        """Serialize the final dispatch against all catalog mutations."""
        with self._open(write=True) as db:
            if self._stamp(db) != (assert_id(identity), _time(epoch)):
                raise ValueError("publication changed")
            yield


class _DuringRead(Catalog):
    def __init__(self, db):
        self.db = db

    @contextmanager
    def _open(self, *, write=False):
        if write:
            raise ValueError("read-only view")
        yield self.db


def check_capacity(db, profile, button):
    for kind in ("program", "semantic", "recovery"):
        if db.execute(
            """SELECT 1 FROM memory WHERE profile=? AND kind=? AND status='active'
                   AND button=? LIMIT 1 OFFSET 20""",
            (assert_id(profile), kind, button),
        ).fetchone():
            raise ValueError("review crowded publication bucket")


def _uncertain(db, row, now):
    # Missing outcomes can be selective. Never infer failures from missing
    # data, but require independent revalidation before automatic reuse.
    latest = db.execute(
        """SELECT outcome FROM usage WHERE mid=? AND used>=? AND used<=?
        ORDER BY used DESC,rowid DESC LIMIT 16""",
        (row["mid"], row["checked"], _time(now)),
    ).fetchall()
    return row["kind"] == "program" and len(latest) >= 6 and sum(r[0] == "unknown" for r in latest) * 2 >= len(latest)
