"""Opt-in CLI for one repair in a dedicated, trusted Git worktree. All operations are explicit."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freefall.tasks.repair import RepairJournal, Scope, Receipt
from freefall.tasks.repair_git import Checkout, Unconfirmed
from freefall.tasks.repair_pilot import Pilot, require
from freefall.tasks.repair_github import GitHub, Codex


def session(path):
    return sha256(str(path).encode()).hexdigest()


def confirmed_code(scope, state, action):
    material = json.dumps([asdict(scope), asdict(state), action], sort_keys=True)
    return sha256(material.encode()).hexdigest()[:16]


def registered_checkout(scope, folder):
    co = Checkout(scope.repo, folder)
    urls = {
        prefix + scope.repo + suffix
        for prefix in ("https://github.com/", "git@github.com:", "ssh://git@github.com/")
        for suffix in ("", ".git")
    }
    require(co._read("remote", "get-url", "origin") in urls)
    return co


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("register", "status", "agent", "poll", "approve", "create", "sync", "cancel")
    )
    parser.add_argument("--worktree", required=True, type=Path)
    parser.add_argument("--journal", type=Path, default=Path.home() / ".open-skydrive" / "repair.db")
    parser.add_argument("--run", required=True)
    for name in ("repo", "issue", "branch", "target", "workflow", "confirm"):
        parser.add_argument("--" + name)
    a = parser.parse_args(argv)
    folder = a.worktree.resolve(strict=True)
    path = a.journal.resolve()
    require(folder.is_dir() and not path.is_relative_to(folder) and re.fullmatch(r"[\w.-]{1,80}", a.run))
    path.parent.mkdir(parents=True, exist_ok=True)
    journal = RepairJournal(path)
    forge = GitHub(writable=a.action == "create")
    if a.action == "register":
        if not all((a.repo, a.issue, a.branch, a.target, a.workflow)) or not re.fullmatch("[1-9][0-9]*", a.workflow):
            parser.error("register needs --repo --issue --branch --target and numeric --workflow")
        s = Scope(a.run, a.issue, "pending", a.repo, a.branch, a.target, session(folder), "pending", a.workflow)
        ticket = forge.issue(s)
        require(ticket.open)
        base = forge.ref(s, s.target)
        require(registered_checkout(s, folder).head(s) == base)
        journal.start(replace(s, revision=ticket.revision, turn=base))
    scope = journal.registered(a.run)
    require(scope.session == session(folder))
    co = registered_checkout(scope, folder)
    pilot = Pilot(journal, scope, co, forge)
    state = pilot.state()
    if a.action in ("agent", "approve", "create"):
        require(a.confirm == confirmed_code(scope, state, a.action))
    if a.action == "agent":
        require(state.phase in ("FETCH", "PREPARE") and co.head(scope) == scope.turn == forge.ref(scope, scope.target))
        completed = []

        def run(s, ticket, work):
            require(work.head(s) == s.turn)
            Codex()(s, ticket, work)
            completed.append(True)

        pilot.start(run)
        if completed:
            journal.apply(scope, Receipt(uuid4().hex, "agent.finished"))
    elif a.action == "poll":
        if state.phase == "CHECK_DIFF":
            co.reconcile(journal, scope)
        pilot.poll()
    elif a.action == "approve":
        pilot.approve(state.version, approved=True)
    elif a.action == "create":
        require(state.phase == "CHECK_REMOTE")
        pilot.sync(allow_create=True)
    elif a.action == "sync":
        pilot.sync()
    elif a.action == "cancel":
        journal.apply(scope, Receipt(uuid4().hex, "user.cancel"))
    current = pilot.state()
    print(json.dumps({"task": asdict(scope), "state": asdict(current)}, ensure_ascii=False))
    action = {"FETCH": "agent", "PREPARE": "agent", "REVIEW": "approve", "CHECK_REMOTE": "create"}.get(current.phase)
    if action:
        print("Explicit approval required", action, "--confirm", confirmed_code(scope, current, action))


if __name__ == "__main__":
    try:
        main()
    except (Unconfirmed, KeyError, sqlite3.Error, OSError, ValueError) as exc:
        raise SystemExit(
            f"Stopped ({type(exc).__name__}). Check status and remote evidence before continuing."
        ) from None
