"""Durable repair-workflow contract, independent of the interactive task list.

Only trusted adapters may supply receipts. Scope includes the actor's allocated
session and turn. A model, a screenshot or an ACK cannot certify completion.
The journal returns newly reserved intents, never executes them. After a crash
query the external system by correlation ID before any further write.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Scope:
    run: str
    issue: str
    revision: str
    repo: str
    branch: str
    target: str
    session: str
    turn: str
    suite: str


@dataclass(frozen=True)
class Receipt:
    eid: str
    kind: str
    head: str = ""
    build: str = ""
    sequence: int = 0
    pr: str = ""
    version: int = 0


@dataclass(frozen=True)
class State:
    phase: str = "FETCH"
    version: int = 0
    base: str = ""
    head: str = ""
    build: str = ""
    sequence: int = 0
    check: str = ""
    pr: str = ""
    hold: str = ""


@dataclass(frozen=True)
class Decision:
    state: State
    disposition: str
    intent: str = ""


def _advance(state: State, event: Receipt) -> Decision:
    """Validate phase and evidence before consuming an event or claiming work."""
    phase, kind = state.phase, event.kind
    reject = Decision(state, "rejected")

    def move(to: str, intent: str = "", **changes) -> Decision:
        updated = replace(state, phase=to, version=state.version + 1, **changes)
        return Decision(updated, "applied", intent)

    if phase in {"DONE", "CANCELLED", "STALE", "INSPECT"}:
        return reject

    # Once a write may have happened, even cancellation must not hide it.
    if kind == "user.cancel" or (kind == "git.changed" and state.head and event.head and event.head != state.head):
        if phase == "RECONCILE":
            return move(phase, hold=kind) if not state.hold else reject
        return move("CANCELLED" if kind == "user.cancel" else "STALE")

    if phase == "FETCH" and kind == "ticket.loaded":
        return move("PREPARE")
    if phase == "PREPARE" and kind == "git.ready" and event.head:
        return move("WAIT_AGENT", "start_agent", base=event.head)
    if phase == "WAIT_AGENT" and kind == "agent.needs_input":
        return move("WAIT_INPUT")
    if (
        phase == "WAIT_INPUT"
        and kind == "user.resumed"
        and type(event.version) is int
        and event.version == state.version
    ):
        return move("WAIT_AGENT")
    if phase == "WAIT_AGENT" and kind == "agent.finished":
        return move("CHECK_DIFF")
    if phase == "CHECK_DIFF" and kind == "git.diff" and event.head and event.head != state.base:
        return move("TEST", head=event.head)

    if kind in {"ci.started", "ci.pass", "ci.fail"}:
        if not event.build or not event.head or type(event.sequence) is not int or event.sequence < 1:
            return reject
        if event.sequence < state.sequence:
            return reject
        if event.sequence == state.sequence:
            # For one build, started -> green -> red is monotonic. Reordered
            # notifications cannot turn a failure green again.
            order = ("ci.started", "ci.pass", "ci.fail")
            if event.build != state.build or order.index(kind) <= order.index(state.check):
                return reject
        if phase in {"WAIT_AGENT", "WAIT_INPUT", "CHECK_DIFF"}:
            # Persist until Git identifies the actual commit.
            return Decision(state, "deferred")
        if event.head != state.head:
            return reject
        if phase == "RECONCILE":
            return move(phase, hold=kind) if not state.hold else reject
        # Every newer build invalidates previous approval, even a green rerun.
        return move("REVIEW" if kind == "ci.pass" else "TEST", build=event.build, sequence=event.sequence, check=kind)

    proof = (state.head, state.build, state.sequence)
    if not state.build or type(event.sequence) is not int or (event.head, event.build, event.sequence) != proof:
        return reject
    if phase == "REVIEW" and kind == "user.approved":
        return move("CHECK_REMOTE")
    if type(event.version) is not int or event.version != state.version:
        return reject
    if phase == "CHECK_REMOTE" and kind == "forge.absent":
        return move("RECONCILE", "create_draft")
    if phase == "RECONCILE" and kind == "forge.ack" and event.pr and not state.pr:
        return move(phase, pr=event.pr)
    # A fresh read must match the scope, run marker, head and known PR number.
    # The adapter emits this receipt only for a verified, open draft.
    if phase in {"CHECK_REMOTE", "RECONCILE"} and kind == "forge.verified" and event.pr:
        if state.pr and state.pr != event.pr:
            return reject
        return move("INSPECT" if state.hold else "DONE", pr=event.pr)
    return reject


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class RepairJournal:
    """One SQLite file per sandbox, one transaction per transition.

    A reservation is intentionally conservative. A lost reply or temporarily
    empty search result does not allow a second creation on the same branch.
    """

    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS repair_runs (
                    run TEXT PRIMARY KEY, scope TEXT NOT NULL, state TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS repair_receipts (
                    run TEXT, eid TEXT, payload TEXT NOT NULL, disposition TEXT NOT NULL,
                    PRIMARY KEY (run, eid));
                CREATE TABLE IF NOT EXISTS repair_intents (
                    effect TEXT PRIMARY KEY, run TEXT NOT NULL, intent TEXT NOT NULL);
            """)

    def start(self, scope: Scope) -> None:
        if not all(v.strip() for v in asdict(scope).values()) or scope.branch == scope.target:
            raise ValueError("incomplete or unsafe task scope")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO repair_runs VALUES (?,?,?)", (scope.run, _json(asdict(scope)), _json(asdict(State())))
            )

    def read(self, run: str) -> State:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM repair_runs WHERE run=?", (run,)).fetchone()
            if not row:
                raise KeyError(run)
            return State(**json.loads(row[0]))

    def registered(self, run: str) -> Scope:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT scope FROM repair_runs WHERE run=?", (run,)).fetchone()
            if not row:
                raise KeyError(run)
            return Scope(**json.loads(row[0]))

    @staticmethod
    def _drain_ci(db: sqlite3.Connection, run: str, state: State) -> State:
        # Resolve early builds atomically with the diff. In particular a late
        # green result cannot race a newer red result sitting in the inbox.
        rows = db.execute("SELECT payload FROM repair_receipts WHERE run=? AND disposition='deferred'", (run,))
        pending = [Receipt(**json.loads(payload)) for (payload,) in rows]
        for receipt in sorted(pending, key=lambda r: (r.sequence, r.kind == "ci.fail"), reverse=True):
            result = _advance(state, receipt)
            db.execute(
                "UPDATE repair_receipts SET disposition=? WHERE run=? AND eid=?",
                (result.disposition, run, receipt.eid),
            )
            state = result.state
        return state

    def apply(self, scope: Scope, event: Receipt) -> Decision:
        if not event.eid.strip():
            raise ValueError("missing receipt ID")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT scope,state FROM repair_runs WHERE run=?", (scope.run,)).fetchone()
            if not row:
                raise KeyError(scope.run)
            state = State(**json.loads(row[1]))
            if row[0] != _json(asdict(scope)):
                return Decision(state, "foreign")
            key = (scope.run, event.eid)
            payload = _json(asdict(event))
            old = db.execute("SELECT payload,disposition FROM repair_receipts WHERE run=? AND eid=?", key).fetchone()
            if old:
                if old[0] != payload:
                    return Decision(state, "conflict")
                if old[1] != "deferred":
                    return Decision(state, "duplicate")
            decision = _advance(state, event)
            if event.kind == "git.diff" and decision.disposition == "applied":
                decision = replace(decision, state=self._drain_ci(db, scope.run, decision.state))
            if decision.intent:
                # A draft claim is shared by different runs targeting the same branch.
                target = (
                    [scope.repo.casefold(), scope.branch, scope.target]
                    if decision.intent == "create_draft"
                    else [scope.run]
                )
                effect = _json([decision.intent, *target])
                inserted = db.execute(
                    "INSERT OR IGNORE INTO repair_intents VALUES (?,?,?)", (effect, scope.run, decision.intent)
                )
                if not inserted.rowcount:
                    decision = Decision(
                        replace(state, phase="INSPECT", version=state.version + 1, hold="claimed"), "blocked"
                    )
            db.execute(
                "INSERT INTO repair_receipts VALUES (?,?,?,?) ON CONFLICT(run,eid) "
                "DO UPDATE SET disposition=excluded.disposition",
                (*key, payload, decision.disposition),
            )
            if decision.state != state:
                db.execute("UPDATE repair_runs SET state=? WHERE run=?", (_json(asdict(decision.state)), scope.run))
            return decision
