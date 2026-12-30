"""Local management only. Recording, desktop execution and proof collection are separate opt-ins."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import sys
from time import sleep, time_ns
from uuid import uuid4

from .contract import Profile, assert_id
from .private import protect, recheck


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes mistyped input, including values supplied in place of IDs.
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid arguments. See --help for required options and ID formats.\n")


def _interval(s):
    value = int(s)
    if not 1 <= value <= 3600:
        raise ValueError
    return value


def _parser():
    parser = _Parser(
        prog="python -m procedural_memory",
        description="Manage one private local library. IDs are 32 lowercase hex digits. Times are UTC milliseconds.",
        epilog="Recording uses python -m procedural_memory.windows_source. Management never records or acts on a window.",
        allow_abbrev=False,
    )
    parser.add_argument("--directory", required=True, type=Path, help="private library directory")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, description, identifier=None, *, confirmed=False, approval=False):
        p = commands.add_parser(name, description=description, help=description, allow_abbrev=False)
        if identifier:
            p.add_argument(identifier, type=assert_id, help="32-digit lowercase hex ID")
        if confirmed:
            p.add_argument("--confirmed", action="store_true", required=True, help="confirm this irreversible change")
        if approval:
            p.add_argument("--approve", action="store_true", required=True, help="explicitly approve this version")
        return p

    add("sessions", "List local recording sessions and gaps.")
    add("events", "Inspect a session's symbolic events in sequence.", "session")
    add(
        "delete", "Withdraw derived memories and delete this source and its linked sessions.", "session", confirmed=True
    )
    add("learn", "Expire old data, maintain versions and incrementally mine closed sessions once.")
    daemon = add("daemon", "Run learn periodically until worker stop or Ctrl+C. Never publishes.")
    daemon.add_argument("--interval", type=_interval, default=30, help="seconds between passes (1-3600, default 30)")
    worker = add("worker", "Control the learner between passes. Status reports requested state, not a heartbeat.")
    worker.add_argument("action", choices=("pause", "resume", "stop", "status"))
    add("drafts", "Refresh and list candidate patterns with their profile and evidence IDs.")
    publish = add("publish", "Publish one reviewed candidate with independent evidence.", "pattern_id", approval=True)
    publish.add_argument("--replace", type=assert_id, help="memory ID to supersede")
    revalidate = add(
        "revalidate", "Recheck and activate an eligible version with fresh evidence.", "mid", approval=True
    )
    for p in publish, revalidate:
        p.add_argument("--profile", type=Path, required=True, help="reviewed public profile JSON")
        p.add_argument(
            "--proof", type=Path, required=True, help="independent trial evidence JSON for these exact sources"
        )
        p.add_argument(
            "--retain", action="store_true", help="authorize keeping the abstraction after raw events expire"
        )
    add("memories", "Inspect the version library, validation IDs and source references.")
    add("review", "Read the independent trial evidence for a validation.", "validation")
    add("stats", "Show counts, timestamps, rates and ranking factors.", "mid")
    feedback = add("feedback", "Rate a prior use once or revise its vote.", "mid")
    feedback.add_argument("run", type=assert_id, help="actual run ID from recent")
    feedback.add_argument("vote", choices=("up", "down"))
    add("disable", "Put an active program to sleep until revalidated.", "mid")
    add("revoke", "Permanently disable this version.", "mid", confirmed=True)
    add("rollback", "Restore the eligible predecessor of this version.", "mid", approval=True)
    preview = add("preview", "Inspect an unused suggestion. Sleeping versions need revalidation.")
    preview.add_argument("--profile", type=Path, required=True, help="reviewed public profile JSON")
    preview.add_argument("--turn", type=int, default=0, help="zero-based rotation, default 0")
    recent = add("recent", "Inspect recent task decisions, reasons, memory IDs and per-action receipts.")
    recent.add_argument("--limit", type=int, default=20, help="1 to 1000 tasks, default 20")
    add(
        "reconcile",
        "After external manual reconciliation, mark the task reviewed without retrying.",
        "task",
        confirmed=True,
    )
    return parser


def _now():
    return time_ns() // 1_000_000


def _emit(result):
    print(json.dumps(result, allow_nan=False), flush=True)


def _learn(release):
    now = _now()
    maintenance = release.maintain(now=now)
    return {"candidates": len(release.drafts(now=now)), "maintenance": maintenance}


def _explain(task):
    # Report the original journal alone. Re-ranking today's catalog could
    # falsely explain an older decision with a newer version or a later vote.
    outcome = {
        "active": "Task still open. Check whether execution is in progress before any manual review.",
        "unknown": "Outcome unknown. Check the business object manually before using reconcile.",
        "reviewed": "Manual reconciliation recorded. This task cannot be reused and has no new success receipt.",
        "verified": "Invocation and all recorded effects were verified.",
        "noop": "Task closed without attempting a write.",
        "blocked": "Further action was blocked. Check the reason and any prior effect receipts.",
        "failed": "Task failed. Check the recorded effects before taking further action.",
    }
    decisions = {
        "program": "A stored program was selected.",
        "fallback": "The fallback path was selected.",
        "guard": "A guard was consulted.",
        "recovery": "A recovery rule was consulted.",
        "recording_gap": "The learning trace is incomplete.",
        "feedback_gap": "Usage statistics may be incomplete.",
    }
    reasons = dict.fromkeys(n["reason"] for n in task["notes"])
    summary = [decisions[r] for r in reasons if r in decisions]
    summary.append(outcome.get(task["status"], "Unrecognized task status. Inspect the recorded effects."))
    return {**task, "explanation": " ".join(summary)}


def _worker(path, action):
    # This file only contains the requested state and a generation token. It
    # must remain usable for cancellation even if a memory database is damaged.
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=1)) as db, db:
        if action != "status":
            desired = {"pause": "paused", "resume": "running", "stop": "stopped"}[action]
            if not db.execute("UPDATE worker SET state=? WHERE state!='stopped'", (desired,)).rowcount:
                raise ValueError("no active learner")
        row = db.execute("SELECT state FROM worker WHERE id=1").fetchone()
        if not row:
            raise ValueError("no learner")
        return {"state": row[0]}


def _daemon(release, path, interval, identity):
    # A fresh launch supersedes an abandoned generation. A delayed worker
    # cannot run another pass or clear the new worker's pause/stop request.
    token = uuid4().hex
    with closing(sqlite3.connect(path, isolation_level=None, timeout=1)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS worker(id INTEGER PRIMARY KEY,token TEXT,state TEXT)")
        db.execute(
            "INSERT INTO worker VALUES(1,?,'running') ON CONFLICT(id) DO UPDATE SET token=excluded.token,"
            " state=CASE WHEN state='paused' THEN state ELSE 'running' END",
            (token,),
        )

        def requested():
            row = db.execute("SELECT state FROM worker WHERE id=1 AND token=?", (token,)).fetchone()
            return row[0] if row else "stopped"

        try:
            remaining = 0
            while (state := requested()) != "stopped":
                if state == "running" and remaining == 0:
                    recheck(path.parent, identity)
                    _emit(_learn(release))
                    remaining = interval
                sleep(1)
                remaining = max(0, remaining - 1) if state == "running" else 0
        finally:
            db.execute("UPDATE worker SET state='stopped' WHERE token=?", (token,))
    return {"state": "stopped"}


def _dispatch(args):
    root = args.directory
    identity = protect(root)
    cmd = args.command
    learner = root / "learner.sqlite"
    if cmd == "worker":
        return _worker(learner, args.action)
    if cmd in ("recent", "reconcile"):
        from .effects import Effects

        journal = root / "effects.sqlite"
        effects = Effects(journal, create=False)
        if cmd == "recent":
            return [_explain(task) for task in effects.recent(limit=args.limit)]
        effects.reconcile(args.task, confirmed=args.confirmed)
        return {"task": args.task, "status": "reviewed"}

    from .release import Proof, Release

    if cmd in ("disable", "revoke", "memories", "stats") and (root / "catalog.sqlite").exists():
        # Emergency stops must remain possible after losing the raw log.
        from .catalog import Catalog

        catalog = Catalog(root / "catalog.sqlite", create=False)
        if cmd == "memories":
            return [asdict(e) for e in catalog.entries()]
        if cmd == "stats":
            return catalog.stats(args.mid, now=_now())
        if cmd == "disable":
            catalog.pause(args.mid, now=_now())
        else:
            catalog.revoke(args.mid, now=_now())
        return {"memory_id": args.mid, "status": catalog.get(args.mid).status}

    release = Release(root)
    if cmd == "learn":
        return _learn(release)
    if cmd == "daemon":
        return _daemon(release, learner, args.interval, identity)
    if cmd == "sessions":
        return [asdict(s) for s in release.store.visible(now=_now())]
    if cmd == "events":
        return [asdict(event) for event in release.store.visible(session=args.session, now=_now())]
    now = _now()
    if cmd == "delete":
        release.delete(args.session, now=now)
        return {"deleted": args.session}
    if cmd == "drafts":
        return [{**asdict(d), "pattern_id": d.pattern.key} for d in release.drafts(now=now)]
    if cmd in ("publish", "revalidate"):
        profile = Profile.load(args.profile)
        proof = Proof.load(args.proof)
        if cmd == "publish":
            (draft,) = [
                d for d in release.drafts(now=now) if d.profile == profile.key and d.pattern.key == args.pattern_id
            ]
            mid = release.publish(
                draft, profile, proof, approved=args.approve, now=now, replace=args.replace, retain=args.retain
            )
        else:
            mid = args.mid
            release.revalidate(mid, profile, proof, approved=args.approve, now=now, retain=args.retain)
        return {"memory_id": mid}
    catalog = release.catalog
    if cmd == "review":
        return release.review(args.validation).as_dict()
    if cmd == "memories":
        return [asdict(e) for e in catalog.entries()]
    if cmd == "feedback":
        return {"changed": catalog.feedback(args.mid, args.run, args.vote == "up", now=now)}
    if cmd == "preview":
        entry = catalog.cold_preview(Profile.load(args.profile).key, now=now, turn=args.turn)
        return asdict(entry) if entry else None
    if cmd == "rollback":
        return {"memory_id": release.rollback(args.mid, approved=args.approve, now=now)}
    raise ValueError("unknown operation")


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        _emit(_dispatch(args))
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as error:
        # Never echo an untrusted path or a fragment of a profile/proof document.
        print(
            f"{args.command} failed ({type(error).__name__}). Check the private library, IDs and required evidence.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
