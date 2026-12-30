"""Business effects outlive a window, an adapter version, and the learning store.

A task is single-use. An unresolved write also prevents a fresh task on the
same business object. Human reconciliation never manufactures success.
"""

from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3

from .contract import assert_id

_SCHEMA = """
CREATE TABLE IF NOT EXISTS task(
 task TEXT PRIMARY KEY, object TEXT NOT NULL, profile TEXT NOT NULL, program TEXT,
 started INTEGER NOT NULL, status TEXT NOT NULL, reason TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS locked_object ON task(object) WHERE status IN ('active','unknown');
CREATE TABLE IF NOT EXISTS attempt(
 task TEXT REFERENCES task(task), kind TEXT, slot INTEGER, status TEXT NOT NULL,
 PRIMARY KEY(task,kind,slot)
);
CREATE UNIQUE INDEX IF NOT EXISTS pending ON attempt(task) WHERE status='pending';
CREATE TABLE IF NOT EXISTS note(
 task TEXT REFERENCES task(task), reason TEXT, memory TEXT, PRIMARY KEY(task,reason,memory)
);
"""

_REASONS = {
    "ok",
    "guard",
    "recovery",
    "blocked",
    "ambiguous",
    "invalid",
    "waiting",
    "changed",
    "stale",
    "missing",
    "unverified",
    "program",
    "fallback",
    "satisfied",
    "timeout",
    "unknown",
    "stopped",
    "recording_gap",
    "feedback_gap",
    "unavailable",
    "no_effect",
    "interrupted",
    "reviewed",
}


def _step(kind, slot):
    if kind not in ("edit", "invoke") or type(slot) is not int or not 0 <= slot < 12:
        raise ValueError("invalid action")


class Effects:
    def __init__(self, path: Path, *, create=True, identity=None):
        self.identity = None if identity is None else assert_id(identity)
        self.path = Path(path).resolve()
        if create:
            with closing(sqlite3.connect(self.path)) as db:
                db.executescript(_SCHEMA)
        elif not self.path.is_file():
            raise ValueError("missing effect journal")

    @classmethod
    def for_library(cls, path, catalog):
        """Pair once. After a missing or swapped journal, require manual recovery."""
        from uuid import uuid4

        path = Path(path)
        if path.is_symlink():
            raise ValueError("invalid journal")
        with catalog._open(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS dispatch_journal(identity TEXT PRIMARY KEY)")
            rows = db.execute("SELECT identity FROM dispatch_journal").fetchall()
            if not rows:
                if path.exists():
                    raise ValueError("unpaired journal")
                identity = uuid4().hex
                journal = cls(path)
                with journal._db() as effects:
                    effects.execute("CREATE TABLE library(identity TEXT PRIMARY KEY)")
                    effects.execute("INSERT INTO library VALUES(?)", (identity,))
                db.execute("INSERT INTO dispatch_journal VALUES(?)", (identity,))
            else:
                journal = cls(path, create=False)
                with journal._db(False) as effects:
                    if effects.execute("SELECT identity FROM library").fetchall() != rows:
                        raise ValueError("unrelated journal")
            journal.identity = assert_id(rows[0][0] if rows else identity)
            return journal

    @contextmanager
    def _db(self, write=True):
        uri = self.path.as_uri() + "?mode=rw"
        with closing(sqlite3.connect(uri, uri=True, timeout=1, isolation_level=None)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if self.identity is not None:
                found = [r[0] for r in db.execute("SELECT identity FROM library")]
                if found != [self.identity]:
                    raise ValueError("dispatch journal changed")
            yield db

    def begin(self, task, obj, profile, program, *, now):
        if type(now) is not int or not 0 <= now < 2**63:
            raise ValueError("invalid clock")
        if program is not None:
            assert_id(program)
        try:
            with self._db() as db:
                db.execute(
                    "INSERT INTO task VALUES(?,?,?,?,?,'active',NULL)",
                    (assert_id(task), assert_id(obj), assert_id(profile), program, now),
                )
        except sqlite3.IntegrityError:
            raise ValueError("task already claimed or object pending reconciliation") from None

    @staticmethod
    def _active(db, task):
        if not db.execute("SELECT 1 FROM task WHERE task=? AND status='active'", (assert_id(task),)).fetchone():
            raise ValueError("inactive task")

    def note(self, task, reason, memory=None):
        if reason not in _REASONS:
            raise ValueError("unknown decision reason")
        with self._db() as db:
            if reason not in ("recording_gap", "feedback_gap"):
                self._active(db, task)
            else:
                assert_id(task)
            db.execute(
                "INSERT OR IGNORE INTO note VALUES(?,?,?)",
                (task, reason, "" if memory is None else assert_id(memory)),
            )

    def reserve(self, task, kind, slot):
        _step(kind, slot)
        with self._db() as db:
            self._active(db, task)
            if db.execute("SELECT 1 FROM attempt WHERE task=? AND kind='invoke'", (task,)).fetchone():
                raise ValueError("invocation already reserved")
            try:
                db.execute("INSERT INTO attempt VALUES(?,?,?,'pending')", (task, kind, slot))
            except sqlite3.IntegrityError:
                raise ValueError("duplicate or outstanding effect") from None

    @contextmanager
    def sending(self, task, kind, slot):
        """Serialize final side effect against manual reconciliation."""
        _step(kind, slot)
        with self._db() as db:
            self._active(db, task)
            if not db.execute(
                "SELECT 1 FROM attempt WHERE task=? AND kind=? AND slot=? AND status='pending'", (task, kind, slot)
            ).fetchone():
                raise ValueError("no pending effect")
            yield

    def require_pending(self, task, kind, slot):
        with self.sending(task, kind, slot):
            return

    def confirm(self, task, kind, slot):
        _step(kind, slot)
        with self._db() as db:
            self._active(db, task)
            if not db.execute(
                "UPDATE attempt SET status='verified' WHERE task=? AND kind=? AND slot=? AND status='pending'",
                (task, kind, slot),
            ).rowcount:
                raise ValueError("not pending")

    def finish(self, task, status, *, reason):
        if status not in ("verified", "noop", "unknown", "blocked", "failed") or reason not in _REASONS:
            raise ValueError("invalid terminal result")
        with self._db() as db:
            self._active(db, task)
            rows = db.execute("SELECT kind,status FROM attempt WHERE task=?", (task,)).fetchall()
            pending = any(r["status"] == "pending" for r in rows)
            if status == "verified" and (pending or not any(r["kind"] == "invoke" for r in rows)):
                raise ValueError("missing confirmation")
            if status == "noop" and rows:
                raise ValueError("attempted run cannot be a no-op")
            if pending:
                status = "unknown"
            db.execute("UPDATE task SET status=?,reason=? WHERE task=?", (status, reason, task))
            return status

    def reconcile(self, task, *, confirmed):
        with self._db() as db:
            if (
                confirmed is not True
                or not db.execute(
                    "UPDATE task SET status='reviewed',reason='reviewed' WHERE task=? AND status IN ('active','unknown')",
                    (assert_id(task),),
                ).rowcount
            ):
                raise ValueError("manual reconciliation of an outstanding task required")

    def recent(self, limit=20):
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("invalid limit")
        with self._db(False) as db:
            result = []
            for row in db.execute("SELECT * FROM task ORDER BY started DESC,rowid DESC LIMIT ?", (limit,)):
                args = (row["task"],)
                notes = db.execute("SELECT reason,memory FROM note WHERE task=? ORDER BY rowid", args)
                attempts = db.execute("SELECT kind,slot,status FROM attempt WHERE task=? ORDER BY rowid", args)
                result.append({**dict(row), "notes": list(map(dict, notes)), "effects": list(map(dict, attempts))})
            return result
