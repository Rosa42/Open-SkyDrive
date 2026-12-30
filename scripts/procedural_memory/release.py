"""Offline publication boundary. Reports describe isolated controls, never user input.

The reviewer attests to the origin of the report and separately authorizes
long-term retention. A content ID binds the record; it is not a signature.
"""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3

from .catalog import Catalog, check_capacity
from .contract import Draft, Profile, STATES, _id, assert_id
from .mining import Miner
from .trace import RETENTION_MS, TraceStore, _time


@dataclass(frozen=True)
class Trial:
    run: str
    before: str
    action: str
    after: str
    effects: int

    def __post_init__(self):
        assert_id(self.run)
        if (
            self.before not in STATES[:-1]
            or self.after not in STATES[:-1]
            or self.action not in ("wait", "invoke")
            or type(self.effects) is not int
            or self.effects not in (0, 1)
        ):
            raise ValueError("invalid control trial")


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate report field")
    return result


@dataclass(frozen=True)
class Proof:
    profile: str
    pattern: str
    sources: tuple[str, ...]
    checked: int
    trials: tuple[Trial, ...]

    def __post_init__(self):
        assert_id(self.profile)
        assert_id(self.pattern)
        _time(self.checked)
        if (
            type(self.sources) is not tuple
            or not self.sources
            or len({assert_id(s) for s in self.sources}) != len(self.sources)
            or type(self.trials) is not tuple
            or not 2 <= len(self.trials) <= 4
            or any(type(t) is not Trial for t in self.trials)
        ):
            raise ValueError("invalid report")
        runs = {t.run for t in self.trials}
        if len(runs) != len(self.trials) or runs.intersection(self.sources):
            raise ValueError("controls require independent runs")

    @classmethod
    def for_draft(cls, draft: Draft, *, now: int, trials: tuple[Trial, ...]):
        return cls(draft.profile, draft.pattern.key, draft.sources, now, trials)

    @classmethod
    def _decode(cls, text: str):
        try:
            obj = json.loads(text, object_pairs_hook=_unique)
            if not isinstance(obj["trials"], list) or not isinstance(obj["sources"], list):
                raise ValueError
            obj["trials"] = tuple(Trial(**t) for t in obj["trials"])
            obj["sources"] = tuple(obj["sources"])
            return cls(**obj)
        except (KeyError, TypeError, ValueError, RecursionError):
            raise ValueError("invalid validation report") from None

    @classmethod
    def load(cls, path: Path):
        limit = 1024 * 1024
        with Path(path).open("rb") as src:
            raw = src.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("report too large")
        return cls._decode(raw.decode("utf-8-sig"))

    def dump(self, path: Path):
        Path(path).write_text(self._encode(), encoding="utf-8")

    def as_dict(self):
        return dict(
            profile=self.profile,
            pattern=self.pattern,
            sources=list(self.sources),
            checked=self.checked,
            trials=[asdict(t) for t in self.trials],
        )

    def _encode(self):
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))

    @property
    def key(self):
        return _id(self._encode())

    def check(self, draft: Draft, now: int):
        p = draft.pattern
        if (
            self.profile != draft.profile
            or self.pattern != p.key
            or set(self.sources) != set(draft.sources)
            or not 0 <= _time(now) - self.checked < RETENTION_MS
        ):
            raise ValueError("stale or mismatched validation")
        start = "idle" if p.wait_for == "none" and p.kind != "guard" else "valid"
        required = {(start, "invoke", "ready", 1), (start, "wait", start, 0)}
        if p.wait_for == "valid":
            required.add(("checking", "wait", "valid", 0))
        if p.kind in ("guard", "recovery"):
            required.add((p.when, "invoke", "invalid", 0))
        observed = {(t.before, t.action, t.after, t.effects) for t in self.trials}
        if observed != required or len(observed) != len(self.trials):
            raise ValueError("missing or contradictory control")


_SCHEMA = """
CREATE TABLE traces.pm_library(instance TEXT PRIMARY KEY);
CREATE TABLE audit.library(instance TEXT PRIMARY KEY);
CREATE TABLE audit.report(
 validation TEXT PRIMARY KEY, payload TEXT NOT NULL, approved_at INTEGER NOT NULL, retained INTEGER NOT NULL
);
CREATE TABLE audit.certificate(
 mid TEXT PRIMARY KEY, validation TEXT UNIQUE NOT NULL REFERENCES report(validation) ON DELETE CASCADE,
 expires INTEGER
);
CREATE TABLE audit.control(
 profile TEXT, pattern TEXT, run TEXT, validation TEXT REFERENCES report(validation) ON DELETE CASCADE,
 PRIMARY KEY(profile,pattern,run)
) WITHOUT ROWID;
CREATE INDEX audit.by_report ON control(validation);
CREATE TABLE audit.alias(session TEXT PRIMARY KEY, origin TEXT NOT NULL);
CREATE INDEX audit.by_origin ON alias(origin);
CREATE TABLE audit.pending(origin TEXT PRIMARY KEY, session TEXT NOT NULL);
"""


def ensure_current(root: Path, identity: str, mids: tuple[str, ...], *, now: int, entries=()) -> None:
    """Read only approval lifetimes, including when cleanup is offline.

    The caller checks the active catalog snapshot separately and holds its
    publication_lock across this check and dispatch. No opening the raw log,
    waiting on another catalog writer, mining, or creating missing files.
    """
    _time(now)
    assert_id(identity)
    if type(mids) is not tuple:
        raise ValueError("expected candidate identities")
    try:
        path = Path(root).resolve(strict=True) / "reviews.sqlite"
        if path.is_symlink() or not path.is_file():
            raise ValueError("review library missing")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.1, isolation_level=None)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN")
            if db.execute("SELECT instance FROM library").fetchall() != [(identity,)]:
                raise ValueError("review library changed")
            by_mid = {e.mid: e for e in entries}
            if entries and set(mids) != set(by_mid):
                raise ValueError("mismatched approval set")
            for mid in mids:
                row = db.execute(
                    """SELECT validation,approved_at,retained,expires,payload
                      FROM certificate JOIN report USING(validation) WHERE mid=?""",
                    (assert_id(mid),),
                ).fetchone()
                if not row or _time(row[1]) > now:
                    raise ValueError("missing approval")
                assert_id(row[0])
                if not (row[2] == 1 and row[3] is None or row[2] == 0 and type(row[3]) is int and now < row[3]):
                    raise ValueError("expired approval")
                if entries:
                    _bound(by_mid[mid], row[0], row[4])
    except (OSError, sqlite3.Error):
        raise ValueError("review library unavailable") from None


def _bound(entry, validation, payload):
    proof = Proof._decode(payload)
    if (
        proof.key != validation
        or validation != entry.validation
        or proof.profile != entry.profile
        or entry.pattern is None
        or proof.pattern != entry.pattern.key
        or sorted(proof.sources) != sorted(entry.sources)
    ):
        raise ValueError("approval does not cover current pattern")


class _Batch(Catalog):
    """Use Catalog's checks and epoch updates inside the caller's transaction."""

    def __init__(self, connection):
        self.connection = connection

    @contextmanager
    def _open(self, *, write=False):
        yield self.connection


class Release:
    """The caller supplies an existing private directory. Never recreate a broken library."""

    def __init__(self, root: Path):
        root = Path(root).resolve(strict=True)
        traces, catalog, reviews = (root / name for name in ("traces.sqlite", "catalog.sqlite", "reviews.sqlite"))
        new = not catalog.exists() and not reviews.exists()
        for path in (traces, catalog, reviews):
            if path.is_symlink() or (not new or path.exists()) and (not path.is_file() or not path.stat().st_size):
                raise ValueError("incomplete memory library")
        if new:
            if traces.exists():
                with closing(sqlite3.connect(traces.as_uri() + "?mode=rw", uri=True)) as db:
                    if db.execute("SELECT 1 FROM sqlite_master WHERE name='pm_library'").fetchone():
                        raise ValueError("published library missing")
            TraceStore(traces)
        self.catalog = Catalog(catalog, create=new)
        self._traces = traces.as_uri() + "?mode=rw"
        self._reviews = reviews.as_uri() + "?mode=rw"
        with self._transaction(initialize=new):
            pass
        self.store = TraceStore(traces)
        self.miner = Miner(self.store)

    @contextmanager
    def _transaction(self, *, initialize=False):
        # All publication, approval and revocation records share one SQLite
        # rollback-journal commit. Raw removal is a separately resumable step.
        with self.catalog._open(write=True) as db:
            db.execute("ATTACH DATABASE ? AS audit", (self._reviews + "c" if initialize else self._reviews,))
            db.execute("ATTACH DATABASE ? AS traces", (self._traces,))
            db.execute("PRAGMA secure_delete=ON")
            for schema in ("main", "audit", "traces"):
                if db.execute(f"PRAGMA {schema}.journal_mode").fetchone()[0] not in ("delete", "truncate", "persist"):
                    raise ValueError("rollback journal required")
            instance = self.catalog.identity()
            if initialize:
                for ddl in _SCHEMA.split(";"):
                    if ddl.strip():
                        db.execute(ddl)
                db.execute("INSERT INTO audit.library VALUES(?)", (instance,))
                db.execute("INSERT INTO traces.pm_library VALUES(?)", (instance,))
            for table in ("audit.library", "traces.pm_library"):
                if [r[0] for r in db.execute(f"SELECT instance FROM {table}")] != [instance]:
                    raise ValueError("inconsistent publication manifest")
            yield db, _Batch(db)

    def review(self, validation: str) -> Proof:
        with self._transaction() as (db, _):
            row = db.execute("SELECT payload FROM audit.report WHERE validation=?", (assert_id(validation),)).fetchone()
            if row:
                proof = Proof._decode(row[0])
                if proof.key == validation:
                    return proof
            raise ValueError("unknown or damaged validation report")

    def drafts(self, *, now: int) -> list[Draft]:
        candidates = self.miner.process(now=now)
        with self._transaction() as (db, _):
            eligible = {
                r[0]
                for r in db.execute("""
                SELECT session FROM traces.pm_session s WHERE status='finished'
                AND NOT EXISTS(SELECT 1 FROM withdrawal WHERE source IN (s.session,s.origin))
                AND NOT EXISTS(SELECT 1 FROM audit.pending WHERE origin=s.origin)""")
            }
        return [d for d in candidates if eligible.issuperset(d.sources)]

    @staticmethod
    def _approve(db, draft, profile, proof, approved, now, retain, *, previous=None):
        if (
            approved is not True
            or type(retain) is not bool
            or type(proof) is not Proof
            or type(profile) is not Profile
            or profile.key != draft.profile
        ):
            raise ValueError("explicit approval and matching scope required")
        draft.pattern.check(profile)
        proof.check(draft, now)
        if previous:
            row = db.execute("SELECT retained FROM audit.report WHERE validation=?", (previous,)).fetchone()
            if not row:
                raise ValueError("previous validation missing")
            retain = retain or bool(row[0])
        expires = (1 << 63) - 1
        for source in draft.sources:
            row = db.execute(
                """SELECT origin,ended_at,(SELECT min(started_at) FROM traces.pm_session g WHERE g.origin=s.origin)
                   FROM traces.pm_session s WHERE session=? AND profile=? AND status='finished'""",
                (source, profile.key),
            ).fetchone()
            if row is None:
                if (
                    previous
                    and retain
                    and db.execute("SELECT 1 FROM audit.alias WHERE session=?", (source,)).fetchone()
                ):
                    continue
                raise ValueError("source not available")
            expires = min(expires, row[2] + RETENTION_MS)
            if (
                row[1] > proof.checked
                or expires <= now
                or db.execute("SELECT 1 FROM audit.pending WHERE origin=?", (row[0],)).fetchone()
                or db.execute("SELECT 1 FROM withdrawal WHERE source IN (?,?)", (source, row[0])).fetchone()
            ):
                raise ValueError("expired, pending or withdrawn source")
        expires = None if retain else expires
        existing = db.execute("SELECT payload,retained FROM audit.report WHERE validation=?", (proof.key,)).fetchone()
        if existing:
            if previous or tuple(existing) != (proof._encode(), int(retain)):
                raise ValueError("validation already used")
            return expires
        db.execute("INSERT INTO audit.report VALUES(?,?,?,?)", (proof.key, proof._encode(), now, retain))
        for trial in proof.trials:
            if (
                db.execute("SELECT 1 FROM traces.pm_tombstone WHERE id=?", (trial.run,)).fetchone()
                or not db.execute(
                    "INSERT OR IGNORE INTO audit.control VALUES(?,?,?,?)",
                    (proof.profile, proof.pattern, trial.run, proof.key),
                ).rowcount
            ):
                raise ValueError("fresh independent trial required")
        return expires

    def publish(
        self,
        draft: Draft,
        profile: Profile,
        proof: Proof,
        *,
        approved: bool,
        now: int,
        replace: str | None = None,
        retain: bool = False,
    ) -> str:
        if type(draft) is not Draft or draft not in self.drafts(now=now):
            raise ValueError("not a current mined candidate")
        with self._transaction() as (db, catalog):
            expires = self._approve(db, draft, profile, proof, approved, now, retain)
            mid = catalog.publish(draft, approved=approved, validation=proof.key, now=now, replace=replace)
            check_capacity(db, draft.profile, draft.pattern.button)
            db.execute("INSERT OR REPLACE INTO audit.certificate VALUES(?,?,?)", (mid, proof.key, expires))
            return mid

    def revalidate(self, mid: str, profile: Profile, proof: Proof, *, approved: bool, now: int, retain: bool = False):
        with self._transaction() as (db, catalog):
            entry = catalog.get(mid)
            if (
                entry.pattern is None
                or type(proof) is not Proof
                or proof.checked < catalog.stats(mid, now=now)["updated_at"]
            ):
                raise ValueError("fresh review required")
            draft = Draft(entry.profile, entry.pattern, entry.sources)
            expires = self._approve(db, draft, profile, proof, approved, now, retain, previous=entry.validation)
            catalog.revalidate(mid, approved=approved, validation=proof.key, now=now)
            check_capacity(db, draft.profile, draft.pattern.button)
            db.execute("INSERT OR REPLACE INTO audit.certificate VALUES(?,?,?)", (mid, proof.key, expires))

    def rollback(self, mid, *, approved, now):
        with self._transaction() as (db, catalog):
            parent = catalog.rollback(mid, approved=approved, now=now)
            row = db.execute(
                """SELECT validation,approved_at,retained,expires,payload FROM audit.certificate
                JOIN audit.report USING(validation) WHERE mid=?""",
                (parent,),
            ).fetchone()
            if (
                not row
                or _time(row[1]) > now
                or not (row[2] == 1 and row[3] is None or row[2] == 0 and now < _time(row[3]))
            ):
                raise ValueError("rollback approval unavailable")
            entry = catalog.get(parent)
            _bound(entry, row[0], row[4])
            check_capacity(db, entry.profile, entry.pattern.button)
            return parent

    def _remove(self, session: str, now: int, *, expiry: bool):
        _time(now)
        assert_id(session)
        with self._transaction() as (db, catalog):
            row = db.execute(
                """SELECT origin FROM traces.pm_session WHERE session=?
                             UNION SELECT origin FROM audit.alias WHERE session=?""",
                (session, session),
            ).fetchone()
            origin = row[0] if row else session
            raw = [r[0] for r in db.execute("SELECT session FROM traces.pm_session WHERE origin=?", (origin,))]
            if expiry and not raw:
                return
            aliases = {r[0] for r in db.execute("SELECT session FROM audit.alias WHERE origin=?", (origin,))}
            group = aliases.union(raw, (session, origin))
            linked = {}
            for sid in group:
                linked.update(
                    db.execute(
                        """SELECT m.mid,coalesce(r.retained,0)
                           FROM evidence e JOIN memory m USING(mid)
                           LEFT JOIN audit.report r ON r.validation=m.validation
                           WHERE e.source=?""",
                        (sid,),
                    )
                )
            keep = False
            for mid, retained in linked.items():
                if expiry and retained:
                    keep = True
                else:
                    db.execute(
                        """DELETE FROM audit.report WHERE validation IN
                                  (SELECT validation FROM review WHERE mid=?)""",
                        (mid,),
                    )
                    if expiry:
                        catalog.forget(mid, now=now)
            if keep:
                # Keep only opaque deletion handles, including correction and
                # replay aliases that were not counted towards the quorum.
                db.executemany("INSERT OR IGNORE INTO audit.alias VALUES(?,?)", ((s, origin) for s in group))
            if not expiry:
                for sid in group:
                    catalog.withdraw(sid, now=now)
                db.execute("""DELETE FROM audit.alias WHERE origin NOT IN (
                    SELECT a.origin FROM audit.alias a JOIN evidence e ON a.session=e.source)""")
            if raw:
                # Close every recorder before starting fallible physical erasure.
                db.execute("UPDATE traces.pm_session SET status='withdrawn',has_gap=1 WHERE origin=?", (origin,))
                db.execute("INSERT OR IGNORE INTO audit.pending VALUES(?,?)", (origin, raw[0]))
        if raw:
            self._finish(origin, raw[0])

    def _finish(self, origin, session):
        self.store.delete(session)
        with self._transaction() as (db, _):
            db.execute("DELETE FROM audit.pending WHERE origin=?", (origin,))

    def delete(self, session: str, *, now: int):
        """Revoke all linked versions first. The raw log is never the deletion journal."""
        self._remove(session, now, expiry=False)

    def maintain(self, *, now: int) -> dict:
        _time(now)
        with self._transaction() as (db, _):
            pending = db.execute("SELECT origin,session FROM audit.pending").fetchall()
        for origin, session in pending:
            self._finish(origin, session)
        with self._transaction() as (db, _):
            expired = db.execute(
                """SELECT min(session) FROM traces.pm_session
                               WHERE started_at<=? GROUP BY origin""",
                (now - RETENTION_MS,),
            ).fetchall()
        for (session,) in expired:
            self._remove(session, now, expiry=True)
        return dict(expired=len(expired), resumed=len(pending), sleeping=self.catalog.maintain(now=now))
