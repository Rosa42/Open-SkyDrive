"""Cross-process check of the memory worker on Windows. Use a new --output path.

The transport, claims, version fences, application of the stop message and
confirmation logic are real. The foreground mutex, user windows, key state,
UIA writer/reader and validation data are absent or synthetic.
"""

import argparse
from contextlib import closing
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from procedural_memory import native
from procedural_memory.catalog import Catalog
from procedural_memory.contract import Profile, STATES
from procedural_memory.online import Planner
from procedural_memory.release import Proof, Release, Trial
from procedural_memory.windows_source import _Controls, _Owner
from screen_control import worker
from screen_control.core import Frame, Journal, Refused, Window
from screen_control.scene import Element, Snapshot

APP = Profile("probe.exe/form", "1" * 32, "run", ("Input",), ("Run",), {k: k.title() for k in STATES[:-1]})
WIN = Window(71, 72, 73, "form")
EPOCH = "sealed"
BINDING = native.Binding(
    APP.key,
    WIN,
    EPOCH,
    _Owner(71, 72, 74, 73),
    _Controls((11,), (12,), 13, (14,)),
    11,
    (0, 0, 220, 160),
    ((1, 11), (1, 12), (1, 13), (1, 14)),
    ((2, 2, 35, 16), (4, 29, 44, 47), (4, 65, 50, 85), (40, 3, 85, 15)),
    (1, 71),
)
CANARY = "IPC_Only_X7K"
# The child writes a small independent oracle into an anonymous shared buffer.
EDITS, CALLS, ENTRIES, CHECKS, STOP, ACK, CHILD = range(7)


def offline(event, args):
    if event in {"socket.connect", "subprocess.Popen", "os.startfile", "os.system"}:
        raise AssertionError("no external service")


def _child(case, state, channel, path, req, frame, epoch, focus, pid):
    sys.addaudithook(offline)
    assert os.getpid() != pid and worker.multiprocessing.parent_process().pid == pid
    assert req.memory_fence.binding == BINDING and type(req.memory_fence.binding) is native.Binding
    state[CHILD] = 1
    state[ENTRIES] += 1

    def recheck(profile, w, binding, values, expected_state, *, button):
        state[CHECKS] += 1
        assert profile == APP and binding == BINDING and w == WIN
        assert expected_state == ("valid" if state[EDITS] else "idle")
        assert values == ((0, CANARY if state[EDITS] else ""),)
        assert button == (0 if state[EDITS] else None)
        if case == "revoke_after_claim" and state[CHECKS] == 2:
            assert Journal(path).pending(WIN)[2] == "pending"
            Catalog(path.parent / "catalog.sqlite", create=False).revoke(req.memory_fence.versions[0])
        if case == "stop_before_send" and state[CHECKS] == 3:
            # Wake the parent, then wait for its Worker.call to deliver the actual stop over Pipe.
            state[STOP] = 1
            assert channel.poll(4)
            state[ACK] = 1

    def prepare(request, snapshot, token, _focus, parent, _stopped):
        def guard():
            assert parent == pid and token == EPOCH and request.target == snapshot.target == WIN
            snapshot.fresh(WIN, token, limit=30)

        def send():
            if request.kind == "set":
                assert request.text == CANARY
                state[EDITS] += 1
            else:
                assert request.kind == "invoke" and state[EDITS] == 1
                state[CALLS] += 1
                if case == "worker_lost_after_send":
                    os._exit(42)  # Terminate this disposable child before sending a receipt.

        verify = (lambda: state[EDITS] == 1) if request.kind == "set" else None
        return "P0", guard, send, verify

    # act imports the two modules lazily. The real input adapters never load.
    fake = {
        "win32api": SimpleNamespace(GetAsyncKeyState=lambda _: 0),
        "screen_control.windows": SimpleNamespace(prepare=prepare),
    }
    with patch.dict(sys.modules, fake), patch.object(native, "recheck", recheck):
        worker.act(channel, path, req, frame, epoch, focus, pid)


class Observation:
    profile = APP
    binding = BINDING
    reads = 0
    terminal = 0
    taken = 0

    def __init__(self, case, state):
        self.case, self.state = case, state

    def read(self, stop, *, after=0, timeout=5, need_ocr=False):
        while time.monotonic() <= max(after, self.taken):
            time.sleep(0.001)
        self.taken = time.monotonic()
        self.reads += 1
        state = "valid" if self.state[EDITS] else "idle"
        if self.state[CALLS]:
            state = "ready"
            self.terminal += 1
        frame = Frame(WIN, BINDING.rect, EPOCH, self.reads, self.taken, None)
        items = tuple(
            Element(name, role, BINDING.boxes[i], BINDING.runtime[i])
            for i, (name, role) in enumerate((("Input", "edit"), ("Run", "button"), (APP.states[state], "text")))
        )
        return Snapshot(frame, items, True, False, uia_capture=(frame.seq, frame.taken))

    def verify(self, values, *, expected=None):
        if expected == "ready" and (self.case == "terminal_drift" or not self.state[CALLS]):
            raise Refused("state changed")
        assert all(i == 0 and t == (CANARY if self.state[EDITS] else "") for i, t in values)


def now():
    return time.time_ns() // 1_000_000


def published(root):
    r = Release(root)
    sid = r.store.start(APP, "demo", consent=True, now=now())
    for i, (action, slot, state) in enumerate(
        (("edit", 0, "idle"), ("state", -1, "valid"), ("invoke", 0, "valid"), ("state", -1, "ready")), 1
    ):
        r.store.append(sid, i, action, slot, state, now=now())
    r.store.finish(sid, now=now())
    d = next(d for d in r.drafts(now=now()) if d.pattern.kind == "program")
    scenarios = (("valid", "invoke", "ready", 1), ("valid", "wait", "valid", 0), ("checking", "wait", "valid", 0))
    evidence = Proof.for_draft(d, now=now(), trials=tuple(Trial(uuid4().hex, *s) for s in scenarios))
    return r.publish(d, APP, evidence, approved=True, now=now())


def exercise(case):
    state = worker.CTX.RawArray("i", 7)
    obs = Observation(case, state)
    stop = SimpleNamespace(is_set=lambda: bool(state[STOP]))
    task, obj = uuid4().hex, uuid4().hex
    receipts = []
    with TemporaryDirectory(prefix="pm-spawn-") as folder:
        root = Path(folder)
        mid = published(root)
        planner = Planner(root)
        plan = planner.plan(APP, 0)
        assert plan.program == mid
        journal = Journal(root / "steps.sqlite")

        def dispatch(path, req, frame, epoch, focus, signal):
            if case == "window_changed":
                req = replace(req, target=replace(WIN, hwnd=99))
            elif case == "journal_changed":
                # A foreign, well-formed journal with the exact same task and pending action.
                other = root / "unrelated"
                other.mkdir()
                Release(other)
                alternate = Planner(other).effects
                alternate.begin(task, obj, APP.key, mid, now=now())
                alternate.reserve(task, "edit", 0)
                copyfile(planner.effects.path, root / "saved")
                copyfile(alternate.path, planner.effects.path)
            try:
                # Bypass only dispatch's shared foreground mutex. Use the original
                # one-shot process factory, stop channel and lost-receipt handling.
                with patch.object(worker, "act", partial(_child, case, state)):
                    result = worker._dispatch(path, req, frame, epoch, focus, signal)
            finally:
                if case == "journal_changed":
                    copyfile(root / "saved", planner.effects.path)
            receipts.append(result.status)
            return result

        with (
            patch("screen_control.loop.dispatch", dispatch),
            patch("local_llama.ensure_server", side_effect=AssertionError),
        ):
            outcome = planner.run(
                plan, (CANARY,), obs, WIN, EPOCH, journal, stop, approved=True, task=task, obj=obj, record=True
            )
        with closing(journal.connect()) as db:
            journal_rows = [r[0] for r in db.execute("SELECT status FROM action ORDER BY rowid")]
        reopened = Planner(root)
        audit = reopened.effects.recent(1)[0]
        assert audit["task"] == task and audit["status"] == outcome.status
        if outcome.status == "unknown":
            try:
                reopened.effects.begin(uuid4().hex, obj, APP.key, None, now=now())
            except ValueError:
                pass
            else:
                raise AssertionError("replayed uncertain effect")
        canary = any(
            CANARY.encode(enc) in f.read_bytes()
            for f in root.rglob("*")
            if f.is_file()
            for enc in ("utf-8", "utf-16-le")
        )
        return dict(
            edits=state[EDITS],
            calls=state[CALLS],
            worker_entries=state[ENTRIES],
            distinct_processes=bool(state[CHILD]),
            native_checks=state[CHECKS],
            stop_delivered=bool(state[ACK]),
            worker_receipts=receipts,
            journal=journal_rows,
            journal_pending=bool(journal.pending(WIN)),
            pending_effect=audit["effects"][-1]["status"] == "pending",
            outcome=outcome.status,
            confirmed_terminal_reads=obs.terminal,
            positive_updates=reopened.catalog.stats(mid, now=now())["success_count"],
            persisted_canary=canary,
        )


def main():
    sys.addaudithook(offline)
    assert os.name == "nt" and worker.CTX.get_start_method() == "spawn"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        raise ValueError("enable assertions and specify a fresh output")
    # Expectations are independent of both the worker's receipt and the planner.
    expected = {
        # (edits, calls, journal rows including status, final business status)
        "okay": (1, 1, ["verified", "verified"], "verified"),
        "window_changed": (0, 0, [], "unknown"),
        "journal_changed": (0, 0, [], "unknown"),
        "revoke_after_claim": (0, 0, ["blocked"], "unknown"),
        "stop_before_send": (0, 0, ["unknown"], "unknown"),
        "worker_lost_after_send": (1, 1, ["verified", "unknown"], "unknown"),
        "terminal_drift": (1, 1, ["verified", "sent"], "unknown"),
    }
    results = {}
    for key, oracle in expected.items():
        row = exercise(key)
        assert tuple(row[n] for n in ("edits", "calls", "journal", "outcome")) == oracle, key
        assert row["worker_entries"] == 1 + oracle[1] and row["distinct_processes"]
        assert row["pending_effect"] == (key != "okay")
        assert row["journal_pending"] == (oracle[2][-1:] in (["unknown"], ["sent"]))
        assert row["positive_updates"] == int(key == "okay")
        assert not row["persisted_canary"]
        assert row["stop_delivered"] == (key == "stop_before_send")
        assert row["confirmed_terminal_reads"] == (2 if key in ("terminal_drift", "okay") else 0)
        if key == "okay":
            assert row["native_checks"] == 6 and row["worker_receipts"] == ["sent", "sent"]
        results[key] = row
    report = dict(
        scope="Windows spawn and Pipe; synthetic native adapter, controls, input, approvals and key state",
        cases=results,
        passed=len(results),
        worker_entries=sum(r["worker_entries"] for r in results.values()),
    )
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
    print(report["passed"], report["worker_entries"])


if __name__ == "__main__":
    main()
