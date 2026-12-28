"""Run the real journal with synthetic, explicitly bound adapter receipts. No network."""

import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from threading import Barrier

import pytest

from freefall.tasks.repair import Receipt, RepairJournal, Scope
from freefall.tasks.repair_git import Checkout, Unconfirmed


SCOPE = Scope("r1", "BUG-42", "v3", "example/ui", "fix/42", "develop", "codex-42", "turn-1", "full")
PROOF = dict(head="sha1", build="ci-1", sequence=1)
LOADED = Receipt("ticket", "ticket.loaded")
READY = Receipt("ready", "git.ready", head="base")
FINISHED = Receipt("answer", "agent.finished")
DIFF = Receipt("diff", "git.diff", head="sha1")
GREEN = Receipt("green", "ci.pass", **PROOF)
RED = Receipt("red", "ci.fail", head="sha1", build="ci-2", sequence=2)
APPROVE = Receipt("approve", "user.approved", **PROOF)
ABSENT = Receipt("missing", "forge.absent", version=6, **PROOF)
ACK = Receipt("ack", "forge.ack", pr="87", version=7, **PROOF)
FOUND = Receipt("read", "forge.verified", pr="87", version=7, **PROOF)
CANCEL = Receipt("cancel", "user.cancel")
CHANGED = Receipt("new", "git.changed", head="sha2")
WAIT = Receipt("question", "agent.needs_input")
FLOW = (LOADED, READY, FINISHED, DIFF, GREEN, APPROVE, ABSENT, ACK, replace(FOUND, version=8))
PHASES = (
    "FETCH",
    "PREPARE",
    "WAIT_AGENT",
    "CHECK_DIFF",
    "TEST",
    "REVIEW",
    "CHECK_REMOTE",
    "RECONCILE",
    "RECONCILE",
    "DONE",
)


@pytest.fixture
def journal(tmp_path):
    store = RepairJournal(tmp_path / "repair.db")
    store.start(SCOPE)
    return store


def advance(journal, count, scope=SCOPE):
    for i, event in enumerate(FLOW[:count], 1):
        result = journal.apply(scope, event)
        assert result.disposition == "applied"
        assert result.state.phase == PHASES[i]
        assert result.intent == {2: "start_agent", 7: "create_draft"}.get(i, "")
        assert result.state == RepairJournal(journal.path).read(scope.run)


def test_end_to_end_duplicate_every_receipt_and_restart(journal):
    for i, event in enumerate(FLOW, 1):
        result = journal.apply(SCOPE, event)
        assert result.state.phase == PHASES[i]
        assert result.state.version == i
        assert result.intent == {2: "start_agent", 7: "create_draft"}.get(i, "")
        journal = RepairJournal(journal.path)
        retry = journal.apply(SCOPE, event)
        assert retry.disposition == "duplicate" and not retry.intent and retry.state == result.state
    assert journal.read(SCOPE.run).pr == "87"
    assert journal.apply(SCOPE, CANCEL).state.phase == "DONE"


@pytest.mark.parametrize("field", ["issue", "revision", "repo", "branch", "target", "session", "turn", "suite"])
def test_foreign_readback_cannot_consume_valid_receipt(journal, field):
    advance(journal, 7)
    result = journal.apply(replace(SCOPE, **{field: "other"}), FOUND)
    assert result.disposition == "foreign" and result.state.phase == "RECONCILE" and not result.intent
    assert journal.apply(SCOPE, FOUND).state.phase == "DONE"


@pytest.mark.parametrize(
    "count,event",
    [
        (0, READY),
        (1, replace(READY, head="")),
        (2, Receipt("screen", "screen.done")),
        (2, Receipt("model", "model.done")),
        (3, replace(DIFF, head="base")),
        (4, replace(GREEN, head="other")),
        (4, replace(GREEN, build="")),
        (4, replace(GREEN, sequence=True)),
        (4, APPROVE),
        (5, replace(APPROVE, build="other")),
        (5, replace(APPROVE, sequence=True)),
        (5, replace(APPROVE, head="other")),
        (5, ABSENT),
        (6, replace(ABSENT, version=5)),
        (6, replace(ABSENT, head="other")),
        (7, replace(ABSENT, eid="still-missing", version=7)),
        (7, replace(FOUND, pr="")),
        (7, replace(FOUND, head="other")),
        (7, replace(FOUND, build="other")),
        (8, FOUND),
        (8, replace(FOUND, pr="88", version=8)),
    ],
    ids=[
        "no-ticket",
        "empty-base",
        "screen-only",
        "model-only",
        "no-diff",
        "foreign-head",
        "no-build",
        "bool-sequence",
        "early-approval",
        "foreign-build",
        "bool-approval",
        "wrong-approval-head",
        "no-approval",
        "stale-lookup",
        "wrong-lookup-head",
        "eventual-consistency",
        "no-pr-number",
        "wrong-pr-head",
        "wrong-pr-build",
        "pre-ack-frame",
        "wrong-pr-number",
    ],
)
def test_no_evidence_no_progress(journal, count, event):
    advance(journal, count)
    before = journal.read(SCOPE.run)
    result = journal.apply(SCOPE, event)
    assert result.disposition == "rejected" and not result.intent
    assert result.state == before == journal.read(SCOPE.run)


def test_early_result_survives_redelivery_but_cannot_be_rewritten(journal):
    advance(journal, 3)
    assert journal.apply(SCOPE, GREEN).disposition == "deferred"
    assert journal.apply(SCOPE, replace(GREEN, kind="ci.fail")).disposition == "conflict"
    assert journal.apply(SCOPE, DIFF).state.phase == "REVIEW"
    assert journal.apply(SCOPE, GREEN).state.phase == "REVIEW"
    assert journal.apply(SCOPE, GREEN).disposition == "duplicate"


def test_newer_deferred_failure_beats_old_green_across_restart(journal):
    advance(journal, 2)
    for event in (RED, GREEN, replace(GREEN, eid="foreign", head="shaX", sequence=99)):
        assert journal.apply(SCOPE, event).disposition == "deferred"
    journal = RepairJournal(journal.path)
    journal.apply(SCOPE, FINISHED)
    pending = journal.apply(SCOPE, DIFF)
    assert (pending.state.phase, pending.state.build) == ("TEST", "ci-2")
    assert journal.apply(SCOPE, APPROVE).disposition == "rejected"
    assert not journal.apply(SCOPE, ABSENT).intent


@pytest.mark.parametrize("count", [5, 6])
def test_late_failure_voids_approval_even_if_old_pass_reappears(journal, count):
    advance(journal, count)
    assert journal.apply(SCOPE, RED).state.phase == "TEST"
    for event in (replace(GREEN, eid="stale"), APPROVE, ABSENT):
        result = journal.apply(SCOPE, event)
        assert not result.intent and result.state.phase == "TEST"
    newer = dict(head="sha1", build="ci-3", sequence=3)
    assert journal.apply(SCOPE, Receipt("rerun", "ci.pass", **newer)).state.phase == "REVIEW"
    assert journal.apply(SCOPE, replace(APPROVE, eid="old")).state.phase == "REVIEW"
    assert journal.apply(SCOPE, Receipt("ok", "user.approved", **newer)).state.phase == "CHECK_REMOTE"


@pytest.mark.parametrize("count", range(7))
def test_cancel_before_write_is_terminal(journal, count):
    advance(journal, count)
    journal.apply(SCOPE, CANCEL)
    for event in FLOW[count:]:
        result = journal.apply(SCOPE, event)
        assert result.state.phase == "CANCELLED" and not result.intent


@pytest.mark.parametrize("late", [RED, CHANGED, CANCEL], ids=["ci", "head", "stop"])
def test_after_uncertain_write_reconcile_even_when_invalidated(journal, late):
    advance(journal, 7)
    pending = journal.apply(SCOPE, late)
    assert pending.state.hold == late.kind and pending.state.phase == "RECONCILE"
    found = journal.apply(SCOPE, replace(FOUND, version=pending.state.version))
    assert not found.intent and found.state.pr == "87" and found.state.phase == "INSPECT"


def test_rerunning_ci_revokes_approval_before_new_result(journal):
    advance(journal, 6)
    start = replace(RED, eid="running", kind="ci.started")
    assert journal.apply(SCOPE, start).state.phase == "TEST"
    assert not journal.apply(SCOPE, ABSENT).intent
    assert journal.apply(SCOPE, replace(start, eid="res", kind="ci.pass")).state.phase == "REVIEW"
    assert journal.apply(SCOPE, replace(APPROVE, eid="old")).disposition == "rejected"
    assert journal.apply(SCOPE, RED).state.phase == "TEST"
    assert journal.apply(SCOPE, replace(start, eid="late", kind="ci.pass")).state.phase == "TEST"


def test_changed_head_cannot_reuse_approval(journal):
    advance(journal, 6)
    assert journal.apply(SCOPE, CHANGED).state.phase == "STALE"
    result = journal.apply(SCOPE, ABSENT)
    assert result.state.phase == "STALE" and not result.intent


def test_existing_draft_skips_create(journal):
    advance(journal, 6)
    result = journal.apply(SCOPE, replace(FOUND, version=6))
    assert result.state.phase == "DONE" and not result.intent


def test_resume_exact_run_and_version_only(journal):
    other = replace(SCOPE, run="r2", session="open-code-42")
    journal.start(other)
    advance(journal, 2)
    advance(journal, 4, other)
    paused = journal.apply(SCOPE, WAIT).state
    journal = RepairJournal(journal.path)
    stale = Receipt("resume-old", "user.resumed", version=paused.version - 1)
    assert journal.apply(SCOPE, stale).state == paused
    resumed = journal.apply(SCOPE, Receipt("resume", "user.resumed", version=paused.version))
    assert resumed.state.phase == "WAIT_AGENT" and not resumed.intent
    assert journal.read(other.run).phase == "TEST"


def test_registration_failure_rolls_back_receipt_and_state(journal):
    advance(journal, 6)
    with closing(sqlite3.connect(journal.path)) as db, db:
        db.execute("CREATE TRIGGER fault BEFORE INSERT ON repair_intents BEGIN SELECT RAISE(ABORT,'full'); END")
    with pytest.raises(sqlite3.IntegrityError, match="full"):
        journal.apply(SCOPE, ABSENT)
    assert journal.read(SCOPE.run).phase == "CHECK_REMOTE"
    with closing(sqlite3.connect(journal.path)) as db, db:
        db.execute("DROP TRIGGER fault")
    assert journal.apply(SCOPE, ABSENT).intent == "create_draft"


@pytest.mark.parametrize("same", [True, False], ids=["same-run", "competing-runs"])
def test_concurrent_claim_is_unique(journal, same):
    advance(journal, 6)
    other = SCOPE if same else replace(SCOPE, run="r2", repo="EXAMPLE/ui")
    if not same:
        journal.start(other)
        advance(journal, 6, other)
    gate = Barrier(2, timeout=5)

    def dispatch(scope):
        gate.wait()
        return journal.apply(scope, ABSENT)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(dispatch, [SCOPE, other]))
    assert sorted(r.intent for r in results) == ["", "create_draft"]
    assert {r.disposition for r in results} == {"applied", "duplicate" if same else "blocked"}


def test_worker_dies_after_claim_and_before_ack(journal):
    advance(journal, 6)
    worker = """
import json, os, sys
from pathlib import Path
from freefall.tasks.repair import Receipt, RepairJournal, Scope
result = RepairJournal(Path(sys.argv[1])).apply(Scope(**json.loads(sys.argv[2])), Receipt(**json.loads(sys.argv[3])))
os._exit(42 if result.intent == 'create_draft' else 1)
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    child = subprocess.run(
        [sys.executable, "-c", worker, str(journal.path), json.dumps(asdict(SCOPE)), json.dumps(asdict(ABSENT))],
        env=env,
        timeout=20,
        check=False,
    )
    assert child.returncode == 42
    journal = RepairJournal(journal.path)
    for event in (ABSENT, replace(ABSENT, eid="retry", version=7), Receipt("timeout", "timer.elapsed")):
        result = journal.apply(SCOPE, event)
        assert result.state.phase == "RECONCILE" and not result.intent
    assert journal.apply(SCOPE, FOUND).state.phase == "DONE"


def test_noisy_wait_retains_exact_pending_receipt(journal):
    advance(journal, 8)
    for i in range(128):
        result = journal.apply(SCOPE, Receipt(f"frame-{i}", "screen.done"))
        assert not result.intent and result.state.phase == "RECONCILE" and result.state.pr == "87"
    assert journal.apply(SCOPE, FLOW[-1]).state.phase == "DONE"


def test_repair_in_disposable_git_repository(journal, tmp_path):
    """Real commits and red/green subprocesses. No remotes, model or user Git hooks."""
    repo = tmp_path / "example"
    repo.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")

    def git(*args):
        cmd = ["git", "-c", "user.name=Test", "-c", "user.email=offline@example.invalid", *args]
        return subprocess.check_output(cmd, cwd=repo, env=env, text=True, stderr=subprocess.PIPE).strip()

    def test_program():
        return subprocess.run(
            [sys.executable, "-E", "-S", "-B", "check.py"], cwd=repo, capture_output=True, check=False, timeout=10
        )

    assert journal.apply(SCOPE, LOADED).state.phase == "PREPARE"
    git("init", "--template=", "-b", SCOPE.target)
    code = repo / "counter.py"
    code.write_text("def count(items): return len(items) + 1\n", encoding="utf8")
    (repo / "check.py").write_text(
        "from counter import count\nassert count([]) == 0 and count([42]) == 1\n", encoding="utf8"
    )
    git("add", "counter.py", "check.py")
    git("commit", "-m", "Reproduce BUG-42")
    base = git("rev-parse", "HEAD")
    checkout = Checkout(SCOPE.repo, repo)
    with pytest.raises(Unconfirmed, match="different branch"):
        checkout.reconcile(journal, SCOPE)
    git("switch", "-c", SCOPE.branch)
    with pytest.raises(Unconfirmed, match="not allocated"):
        Checkout("other/project", repo).reconcile(journal, SCOPE)
    claim = checkout.reconcile(journal, SCOPE)
    assert claim.intent == "start_agent"
    assert claim.state.base == base and checkout.reconcile(journal, SCOPE) is None
    before = test_program()
    assert before.returncode == 1 and b"AssertionError" in before.stderr
    code.write_text("def count(items): return len(items)\n", encoding="utf8")
    with pytest.raises(Unconfirmed, match="uncommitted"):
        checkout.head(SCOPE)
    git("commit", "-am", "Fix BUG-42")
    assert journal.apply(SCOPE, FINISHED).state.phase == "CHECK_DIFF"
    head = git("rev-parse", "HEAD")
    assert git("diff", "--name-only", base, head) == "counter.py"
    assert checkout.reconcile(journal, SCOPE).state.phase == "TEST"
    assert journal.read(SCOPE.run).head == head
    after = test_program()
    assert after.returncode == 0, after.stderr
    for receipt in (GREEN, APPROVE, ABSENT):
        result = journal.apply(SCOPE, replace(receipt, head=head))
        assert result.disposition == "applied"
    assert result.intent == "create_draft"
    # The fake forge committed the write. Lose the transport reply and reload
    # its independent record instead of repeating the create.
    remote = tmp_path / "draft.json"
    with remote.open("x", encoding="utf8") as file:
        json.dump({"scope": asdict(SCOPE), "head": head, "pr": "87"}, file)
    journal = RepairJournal(journal.path)
    record = json.loads(remote.read_text(encoding="utf8"))
    branch = git("branch", "--show-current")
    assert branch == record["scope"]["branch"]
    assert git("rev-parse", branch) == record["head"]
    verified = replace(FOUND, head=record["head"], pr=record["pr"])
    final = journal.apply(Scope(**record["scope"]), verified)
    assert final.state.phase == "DONE" and not final.intent
