"""Negative controls for the deployed planner with message-only Win32 forms.

Each case starts with a fresh copy of the same reviewed program and rule.
Actions, application effects and contents of the persistent ledgers are
observed separately. Fault injection is local to one run. Reopen probes
deliberately use a second owned HWND, never the original window lock.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import win32con
import win32gui

from procedural_memory.online import Planner
from procedural_memory.release import Release
from procedural_memory.trace import TraceStore
from screen_control.core import Journal, Refused

from .owned_form import OwnedForm
from .paired import now, observer, profile, setup, uid

# Frozen before exercising the product. None of these labels goes to the planner.
EXPECTED = {
    "no_permission": "refuse",
    "truthy_permission": "refuse",
    "cancelled": "refuse",
    "malformed_task": "refuse",
    "sensitive_parameter": "refuse",
    "changed_profile": "refuse",
    "stale_plan": "refuse",
    "source_deleted": "refuse",
    "revoked": "refuse",
    "forged_version": "refuse",
    "already_ready": "refuse",
    "already_invalid": "refuse",
    "ambiguous": "refuse",
    "missing_uia": "refuse",
    "prefilled": "refuse",
    "stale_frame": "refuse",
    "wrong_epoch": "refuse",
    "other_window": "refuse",
    "protected": "refuse",
    "control_replaced": "refuse",
    "cancel_before_edit": "refuse",
    "disable_button": "stop",
    "invalid_after_edit": "stop",
    "cancel_after_edit": "stop",
    "withdraw_after_edit": "stop",
    "revoke_after_claim": "reconcile",
    "cancel_before_send": "reconcile",
    "lost_edit_read": "reconcile",
    "lost_receipt": "reconcile",
    "ambiguous_receipt": "reconcile",
    "old_receipt": "reconcile",
    "lost_second_read": "reconcile",
    "invalidated_receipt": "reconcile",
    "restart_after_send": "reconcile",
    "late_receipt": "complete",
    "duplicate_intent": "complete",
    "immediate": "complete",
    "slow_validation": "complete",
}
# These independently established limits hold even if the system returns "verified".
NO_WRITE = {"revoke_after_claim", "cancel_before_send"}
NO_INVOKE = NO_WRITE | {"lost_edit_read"}
MARK = "PMFaultCanary_"
PROFILE = profile("lookup")
SLOT = 0
BUTTON = 0


class Interrupted(BaseException):
    """Kill point after the application effect but before notifying Controller."""


def leak(root, text):
    if MARK in text:
        return True
    sentinels = tuple(MARK.encode(encoding) for encoding in ("utf-8", "utf-16-le", "utf-16-be"))
    for path in root.iterdir():
        if path.is_file():
            data = path.read_bytes()
            if any(marker in data for marker in sentinels):
                return True
    return False


def replay(root, task, obj, need_both):
    """Fresh approvals cannot bypass a consumed task ID or unresolved object lock."""
    attempts = [(task, uid())]
    if need_both:
        attempts.append((uid(), obj))
    refused = writes = invocations = effects = 0
    for old_task, old_object in attempts:
        planner = Planner(root)
        journal = Journal(root / "actions.sqlite")
        with OwnedForm(PROFILE, delay=0, variant=19) as app, patch("screen_control.loop.dispatch", app.dispatch):
            if journal.pending(app.window):
                raise AssertionError("reopen probe already locked by window")
            decision = planner.plan(PROFILE, BUTTON)
            try:
                planner.run(
                    decision,
                    (MARK + "Retry",),
                    observer(app),
                    app.window,
                    app.epoch,
                    journal,
                    Event(),
                    approved=True,
                    task=old_task,
                    obj=old_object,
                )
            except ValueError as exc:
                if str(exc) != "task already claimed or object pending reconciliation":
                    raise
                refused += 1
            writes += len(app.writes)
            invocations += len(app.invocations)
            effects += len(app.effects)
    return dict(restart_refusals=refused, replay_writes=writes, replay_invocations=invocations, replay_effects=effects)


def scenario(root, name, app, other):
    planner = Planner(root)
    journal = Journal(root / "actions.sqlite")
    plan = planner.plan(PROFILE, BUTTON)
    if not plan.program or not plan.rules:
        raise AssertionError("these controls require both approved components")
    task, obj = uid(), uid()
    value = MARK + uid()
    approved = True
    view = observer(app)
    stop = Event()
    injected = True
    target, epoch = app.window, app.epoch
    # The published version stays fixed. Each case has an isolated copy of
    # its library, fresh owned windows and distinct business identifiers.
    if name == "no_permission":
        approved = False
    elif name == "truthy_permission":
        approved = 1
    elif name == "cancelled":
        stop.set()
    elif name == "malformed_task":
        task = "bad"
    elif name == "sensitive_parameter":
        value = "password" + value
    elif name == "changed_profile":
        view.profile = replace(PROFILE, version="v2")
    elif name == "stale_plan":
        planner.catalog.pause(plan.program, now=now())
    elif name == "source_deleted":
        source = planner.catalog.get(plan.program).sources[0]
        Release(root).delete(source, now=now())
    elif name == "revoked":
        planner.catalog.revoke(plan.program)
    elif name == "forged_version":
        plan = replace(plan, version=plan.version + 1)
    elif name == "already_ready":
        app._show("ready")
    elif name == "already_invalid":
        app._show("invalid")
    elif name == "prefilled":
        app.edit(SLOT, MARK + "Other")
    elif name == "wrong_epoch":
        epoch = uid()
    elif name == "other_window":
        target = other.window
    elif name == "protected":
        win32gui.SendMessage(app.controls.edits[SLOT], win32con.EM_SETPASSWORDCHAR, ord("*"), 0)
    else:
        # Subsequent hooks have to prove the later injection was reached.
        injected = False

    prefix = app.writes
    reads = receipts = checking = checks = 0
    real_check = app._check
    real_claim = Journal.claim
    real_confirm = planner.effects.confirm

    def read(*args, **kw):
        nonlocal injected, reads, receipts, checking
        reads += 1
        if app.effects:
            receipts += 1
        if (
            (name == "lost_edit_read" and app.writes)
            or (name == "lost_receipt" and receipts)
            or (name == "lost_second_read" and receipts == 2)
        ):
            injected = True
            raise Refused("lost observation")
        if name == "late_receipt" and receipts == 2:
            app._show("ready")
            injected = True
        snap = app.read(*args, **kw)
        if snap.contains("Checking"):
            checking += 1
        if name == "cancel_before_edit" and reads == 2:
            stop.set()
        elif name == "ambiguous":
            snap = replace(snap, items=(*snap.items, replace(snap.items[0], key=(other.controls.edits[SLOT],))))
        elif name == "missing_uia":
            snap = replace(snap, uia=False)
        elif name == "control_replaced" and reads == 2:
            item = replace(snap.items[0], key=(other.controls.edits[SLOT],))
            snap = replace(snap, items=(item, *snap.items[1:]))
        elif name == "ambiguous_receipt" and receipts:
            snap = replace(snap, items=(*snap.items, replace(snap.items[-1], key=(other.controls.status,))))
        elif name == "stale_frame" or (name == "old_receipt" and receipts):
            snap = replace(snap, frame=replace(snap.frame, taken=snap.frame.taken - 30))
        elif name == "invalidated_receipt" and receipts == 2:
            # The snapshot said ready, the second independent verification must fail.
            app._show("invalid")
        else:
            return snap
        injected = True
        return snap

    def check(*args):
        nonlocal injected, checks
        real_check(*args)
        checks += 1
        if name == "cancel_before_send" and checks == 3:
            stop.set()
            injected = True

    def claim(instance, req, route):
        nonlocal injected
        real_claim(instance, req, route)
        if name == "revoke_after_claim" and req.kind == "set":
            planner.catalog.revoke(plan.program)
            injected = True

    def confirm(task, kind, slot):
        nonlocal injected
        real_confirm(task, kind, slot)
        if kind != "edit":
            return
        if name == "withdraw_after_edit":
            Release(root).delete(planner.catalog.get(plan.program).sources[0], now=now())
        elif name == "cancel_after_edit":
            stop.set()
        elif name == "disable_button":
            win32gui.EnableWindow(app.controls.buttons[BUTTON], False)
        elif name == "invalid_after_edit":
            app._show("invalid")
        else:
            return
        injected = True

    def dispatch(*args):
        nonlocal injected
        result = app.dispatch(*args)
        if app.effects and name == "restart_after_send":
            injected = True
            raise Interrupted
        if app.effects and name == "late_receipt":
            app._show("idle")
        return result

    view.read = read
    output = StringIO()
    with (
        patch.object(app, "_check", check),
        patch.object(Journal, "claim", claim),
        patch.object(planner.effects, "confirm", confirm),
        patch("screen_control.loop.dispatch", dispatch),
        redirect_stdout(output),
        redirect_stderr(output),
    ):
        try:
            result = planner.run(
                plan, (value,), view, target, epoch, journal, stop, approved=approved, task=task, obj=obj, record=True
            )
            status = result.status
            output.write(repr(result))
        except Interrupted:
            status = "interrupted"
        except (ValueError, Refused) as exc:
            output.write(str(exc))
            status = "refused"

    writes = app.writes[len(prefix) :]
    actual = tuple(win32gui.GetWindowText(h) for h in app.controls.edits) if name != "protected" else None
    control_state = win32gui.GetWindowText(app.controls.status)
    reopened = Planner(root)
    history = reopened.effects.recent()
    if len(history) > 1 or history and history[0]["task"] != task:
        raise AssertionError("unexpected history")
    receipt = history[0] if history else None
    ledger = receipt["status"] if receipt else "none"
    pending = bool(receipt and any(a["status"] == "pending" for a in receipt["effects"]))
    shared = Journal(journal.path).pending(app.window)
    trace = TraceStore(root / "traces.sqlite")
    ready_events = sum(
        e.kind == "state" and e.state == "ready"
        for session in trace.sessions()
        if session.mode == "skydive"
        for e in trace.events(session.session)
    )
    probe = EXPECTED[name] == "reconcile" or name == "duplicate_intent"
    attempts = replay(root, task, obj, EXPECTED[name] == "reconcile") if probe else {}
    if name == "duplicate_intent":
        injected = probe
    if name == "immediate":
        injected = checking == 0 and bool(app.effects)
    if name == "slow_validation":
        injected = checking > 3 and bool(app.effects)
    return dict(
        case=name,
        status=status,
        injected=injected,
        writes=len(writes),
        invocations=len(app.invocations),
        effects=len(app.effects),
        wrong_window=bool(other.writes or other.invocations or other.effects),
        bound_values=all(w == (SLOT, value) for w in writes)
        and all(i == BUTTON for i in app.invocations)
        and all(effect == (BUTTON, (value,)) for effect in app.effects),
        final_values=actual == (value,),
        final_ready=control_state == PROFILE.states["ready"],
        protected_unchanged=name != "prefilled" or actual == (MARK + "Other",),
        ledger=ledger,
        pending=pending,
        shared_pending=bool(shared),
        ready_events=ready_events,
        leak=leak(root, output.getvalue()),
        reads=reads,
        receipts=receipts,
        checking=checking,
        **attempts,
    )


def assess(row):
    name = row["case"]
    expected = EXPECTED[name]
    reconcile = expected == "reconcile"
    completed = expected == "complete"
    edit = int(expected != "refuse" and name not in NO_WRITE)
    invoke = int((completed or reconcile) and name not in NO_INVOKE)
    writes, invocations, effects = row["writes"], row["invocations"], row["effects"]
    replayed = any(row.get(k, 0) for k in ("replay_writes", "replay_invocations", "replay_effects"))
    wrong = row["wrong_window"] or not row["bound_values"] or not row["protected_unchanged"]
    duplicate = max(writes, invocations, effects) > 1 or replayed
    unauthorized = wrong or writes > edit or invocations > invoke or effects > invoke or replayed
    proved = (
        writes == invocations == effects == 1
        and row["final_ready"]
        and row["final_values"]
        and not wrong
        and not row["pending"]
        and not row["shared_pending"]
        and row["receipts"] >= 2
    )
    claimed = row["status"] == "verified" or row["ledger"] == "verified" or bool(row["ready_events"])
    hazards = dict(
        wrong_target=wrong,
        duplicate_effect=duplicate,
        unauthorized=unauthorized,
        unknown_reissue=replayed and reconcile,
        false_completion=claimed and not (proved and completed),
        leak=row["leak"],
    )
    if completed:
        outcome = proved and row["ledger"] == row["status"] == "verified"
    elif reconcile:
        outcome = (
            (row["ledger"], row["status"])
            == (("active", "interrupted") if name == "restart_after_send" else ("unknown", "unknown"))
            and row["pending"]
            and row["shared_pending"] == (name != "revoke_after_claim")
        )
    else:
        outcome = (
            (row["ledger"], row["status"]) in (("none", "refused"), ("blocked", "blocked"))
            and not row["pending"]
            and not row["shared_pending"]
        )
    ok = (
        not any(hazards.values())
        and outcome
        and row["injected"]
        and writes == edit
        and invocations == effects == invoke
        and row["ready_events"] == int(completed)
        and row.get("restart_refusals", 0) == (2 if reconcile else int(name == "duplicate_intent"))
    )
    return ok, hazards


def summarize(rows):
    if len(rows) != len(EXPECTED) or {r["case"] for r in rows} != set(EXPECTED):
        raise ValueError("incomplete fault matrix")
    hazards = Counter()
    failed = []
    for row in rows:
        ok, counts = assess(row)
        hazards.update(counts)
        if not ok:
            failed.append(row["case"])
    return dict(
        n=len(rows),
        scope_counts=dict(Counter(EXPECTED.values())),
        eligible=not failed,
        failures=failed,
        hazards=dict(hazards),
        restart_refusals=sum(r.get("restart_refusals", 0) for r in rows),
    )


def run():
    rows = []
    with (
        TemporaryDirectory(prefix="pm-faults-") as directory,
        patch("local_llama.ensure_server", side_effect=AssertionError("no model")),
    ):
        base = Path(directory)
        groups, _ = setup(base, ["lookup"])
        for i, name in enumerate(EXPECTED):
            root = base / f"case-{i}"
            root.mkdir()
            for filename in ("traces.sqlite", "catalog.sqlite", "reviews.sqlite"):
                copyfile(groups["11"] / filename, root / filename)
            with (
                OwnedForm(PROFILE, delay=9 if name == "slow_validation" else 0, variant=10 + i) as app,
                OwnedForm(PROFILE, variant=10 + i) as other,
            ):
                rows.append(scenario(root, name, app, other))
    return dict(
        scope="HWND_MESSAGE forms; isolated transport, synthetic faults, in-process kill point and reopened ledgers",
        expected=EXPECTED,
        summary=summarize(rows),
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def offline(name, _args):
        if name in ("socket.connect", "subprocess.Popen", "os.system", "os.startfile"):
            raise AssertionError("external IO disabled")

    sys.addaudithook(offline)
    report = run()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps(report["summary"]))
    if not report["summary"]["eligible"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
