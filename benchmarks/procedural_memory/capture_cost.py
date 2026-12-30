"""AC-151. One thread, synthetic work on our own HWND_MESSAGE controls.

Run python -m benchmarks.procedural_memory.capture_cost --output <new.json>.
No worker, interactive desktop, user events, screenshots or model. The app's
native WM_COMMAND log is only used by the offline scorer.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
import ctypes
from ctypes import wintypes as wt
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import win32api
import win32con as c
import win32gui as gui
import win32process

from procedural_memory import windows_source as source
from procedural_memory.contract import Profile, STATES
from procedural_memory.mining import Miner
from procedural_memory.trace import TraceStore
from .native_observation import message_form

CANARY = "NoPersistence_58K"
_CLASS = "PMCostOracle"
_NORMAL = ("edit", "edit", "checking", "valid", "invoke", "ready")
_CASES = (
    "normal",
    "corrected",
    "silent",
    "double_notice",
    "double_call",
    "pause",
    "other_window",
    "merged_states",
    "overflow",
)
_SUPPORTED = ("normal", "corrected", "double_call", "pause", "other_window")
_WINDOW_MS = 500
clock = time.perf_counter_ns


def _require(b):
    if not b:
        raise AssertionError("isolated observation contract failed")


class _App:
    """One scripted field edit consists of two control changes in the same round."""

    def __init__(self, notices):
        self.notices = notices
        self.log = []
        self.edits = self.calls = 0
        self.state = "idle"
        self.edited = False
        self.root = None
        self.notify = ctypes.WinDLL("user32").NotifyWinEvent
        self.notify.argtypes = [wt.DWORD, wt.HWND, wt.LONG, wt.LONG]
        self.notify.restype = None

    def command(self, hwnd, msg, wp, lp):
        if msg == c.WM_COMMAND and hwnd == self.root:
            if wp == (c.EN_CHANGE << 16) | 2 and lp == self.edit:
                self.edits += 1
                if not self.edited:
                    self.log.append(("edit", 0, self.state, source._now()))
                    self.edited = True
            elif wp == 3 and lp == self.button:
                self.log.append(("invoke", 0, self.state, source._now()))
                self.calls += 1
                for _ in range(self.notices):
                    self.notify(source._INVOKED, lp, c.OBJID_CLIENT, 0)
                return 1
        return gui.DefWindowProc(hwnd, msg, wp, lp)

    def send(self, kind):
        if kind == "edit":
            gui.SetWindowText(self.edit, CANARY + str(self.edits))
        elif kind == "invoke":
            _require(gui.SendMessage(self.root, c.WM_COMMAND, 3, self.button) == 1)
        else:
            gui.SetWindowText(self.status, self.profile.states[kind])
            _require(gui.GetWindowText(self.status) == self.profile.states[kind])
            self.state = kind
            self.log.append(("state", -1, kind, source._now()))
            if kind == "idle":
                self.edited = False


@contextmanager
def _form(notices=1):
    app = _App(notices)
    cls = gui.WNDCLASS()
    cls.hInstance = win32api.GetModuleHandle(None)
    cls.lpfnWndProc = app.command
    cls.lpszClassName = _CLASS
    atom = gui.RegisterClass(cls)
    try:
        app.root = gui.CreateWindowEx(c.WS_EX_NOACTIVATE, atom, "", 0, 0, 0, 400, 240, -3, 0, cls.hInstance, None)
        _require(not gui.IsWindowVisible(app.root))

        def child(kind, label, n):
            return gui.CreateWindow(
                kind, label, c.WS_CHILD | c.WS_VISIBLE, 5, 30 * n, 150, 22, app.root, n, cls.hInstance, None
            )

        caption = child("STATIC", "&Input", 1)
        app.edit = child("EDIT", "", 2)
        app.button = child("BUTTON", "Run", 3)
        app.status = child("STATIC", "Idle", 4)
        image = source.window_image(app.root)
        app.profile = Profile(
            f"{Path(image).name}/{_CLASS}".lower(),
            source.image_version(image),
            "run",
            ("Input",),
            ("Run",),
            {s: s.title() for s in STATES[:-1]},
        )
        app.owner = source._Owner(app.root, os.getpid(), win32api.GetCurrentThreadId(), 1)
        app.controls = source._Controls((app.edit,), (app.button,), app.status, (caption,))
        _require(source._layout(app.root, app.profile) == (app.controls, "idle"))
        yield app
    finally:
        if app.root:
            gui.DestroyWindow(app.root)
        gui.UnregisterClass(atom, cls.hInstance)


def matches(actual, saved):
    """Monotonic one-to-one matching within a single bound window and session."""
    row = [0] * (len(saved) + 1)
    for action in actual:
        new = [0]
        for i, item in enumerate(saved):
            hit = action[:3] == item[:3] and 0 <= item[3] - action[3] <= _WINDOW_MS
            new.append(max(row[i + 1], new[i], row[i] + int(hit)))
        row = new
    return row[-1]


def _quality(rows):
    expected, claimed, matched, unknown, missed, actual, saved, hits = map(sum, zip(*rows, strict=True))
    return dict(
        expected=expected,
        claimed=claimed,
        matched=matched,
        unknown=unknown,
        missed_without_gap=missed,
        recall=matched / expected if expected else None,
        precision=matched / claimed if claimed else None,
        events_expected=actual,
        events_claimed=saved,
        events_matched=hits,
        event_recall=hits / actual if actual else None,
        event_precision=hits / saved if saved else None,
    )


def _score(log, events):
    observations = [(e.kind, e.slot, e.state, e.at) for e in events if e.kind != "gap"]
    actions = [entry for entry in log if entry[0] != "state"]
    saved = [(e.kind, e.slot, e.state, e.at) for e in events if e.kind in ("edit", "invoke")]
    unknown = sum(e.actor == "unknown" for e in events if e.kind in ("edit", "invoke"))
    _require(unknown == len(saved))
    hit = matches(actions, saved)
    missed = 0 if any(e.kind == "gap" for e in events) else len(actions) - hit
    return len(actions), len(saved), hit, unknown, missed, len(log), len(observations), matches(log, observations)


def compare(off, on):
    return {
        "off_p95_us": off,
        "on_p95_us": on,
        "delta_us": round(on - off, 3),
        "change_pct": round(100 * (on - off) / off, 3),
        "pause_and_investigate": on > off * 1.05,
    }


def _dist(values):
    ordered = sorted(values)
    return {
        "n": len(values),
        "p50": ordered[math.ceil(len(values) * 0.50) - 1] / 1e3,
        "p95": ordered[math.ceil(len(values) * 0.95) - 1] / 1e3,
    }


def _resources():
    proc = win32api.GetCurrentProcess()
    return (
        time.process_time_ns(),
        win32process.GetProcessIoCounters(proc)["WriteTransferCount"],
        win32process.GetProcessMemoryInfo(proc)["WorkingSetSize"],
    )


class _Stats:
    def __init__(self):
        self.samples = defaultdict(list)
        self.cpu = self.written = self.memory = self.callbacks = self.high = 0
        self.close_times = []

    @contextmanager
    def account(self):
        cpu, written, memory = _resources()
        yield
        end, io, rss = _resources()
        self.cpu += end - cpu
        self.written += io - written
        self.memory = max(self.memory, memory, rss)

    def report(self):
        return dict(
            us={k: _dist(v) for k, v in self.samples.items()},
            cpu_ms=self.cpu / 1e6,
            process_write_bytes=self.written,
            max_sampled_working_set_bytes=self.memory,
            max_drained_batch=self.high,
        )


class _Store(TraceStore):
    samples = None

    def append(self, *args, **kwargs):
        start = clock()
        result = super().append(*args, **kwargs)
        if self.samples is not None:
            self.samples["append"].append(clock() - start)
        return result


def _stream(store, app, mode):
    return source._Stream(store, app.profile, mode, parent=None, start=source._now(), seconds=30, state="idle")


def _poll(app, stream, hooks, stats=None):
    start = clock()
    batch = hooks.drain()
    drained = clock()
    controls, state = source._layout(app.root, app.profile)
    _require(controls == app.controls)
    observed = clock()
    source._apply(stream, batch, state, now=source._now())
    if stats is not None:
        done = clock()
        stats.callbacks += len(batch)
        stats.high = max(stats.high, len(batch))
        stats.samples["pump"].append(drained - start)
        stats.samples["layout"].append(observed - drained)
        stats.samples["apply"].append(done - observed)
        stats.samples["drain_layout_apply"].append(done - start)
    return batch


def _timed(store, stats, enabled):
    with _form() as app, stats.account():
        samples = stats.samples
        store.samples = samples if enabled else None
        start = clock()
        if enabled:
            stream = _stream(store, app, "demo")
        with source._Events(app.owner, app.controls) if enabled else nullcontext() as hooks:
            begin = clock()
            if enabled:
                samples["open_and_subscribe"].append(begin - start)
            for step in _NORMAL:
                tick = clock()
                app.send(step)
                elapsed = clock() - tick
                if enabled:
                    _poll(app, stream, hooks, stats)
                else:
                    gui.PumpWaitingMessages()
                total = clock() - tick
                samples[step if step in ("edit", "invoke") else "state"].append(elapsed)
                if step in ("edit", "invoke"):
                    samples["action"].append(elapsed)
                    samples["serial_action"].append(total)
            last = clock()
            samples["serial_episode"].append(last - begin)
        if enabled:
            stream.finish(now=source._now())
            closed = clock()
            stats.close_times.append(closed)
            samples["unsubscribe_and_close"].append(closed - last)
        _require(app.edits == 2 and app.calls == 1 and app.state == "ready")
        return (stream.session if enabled else None), app.log


def _support(drafts):
    return {d.pattern.kind: len(d.sources) for d in drafts}


class _CountingSink:
    """Benchmark comparator only. Counts rows and discards every event."""

    def __init__(self):
        self.rows = 0

    def start(self, *args, **kwargs):
        return "0" * 32

    def append(self, *args, **kwargs):
        self.rows += 1
        return True

    def finish(self, *args, **kwargs):
        pass


def _cost_probes(root, pairs):
    sink, no_storage = _CountingSink(), _Stats()
    for _ in range(pairs):
        _timed(sink, no_storage, True)
    store = _Store(root / "idle.sqlite")
    with store.transaction() as db:
        config = {
            name: db.execute(f"PRAGMA {name}").fetchone()[0]
            for name in ("synchronous", "journal_mode", "secure_delete")
        }
    idle = _Stats()
    with _form() as app:
        stream = _stream(store, app, "demo")
        with source._Events(app.owner, app.controls) as hooks:
            for _ in range(pairs):
                _require(not _poll(app, stream, hooks, idle))
                start = clock()
                _require(store.active(stream.session, now=source._now()))
                idle.samples["active_poll"].append(clock() - start)
        stream.finish(now=source._now())
    return {
        "limits": "Separate diagnostic runs, outside the paired comparison. Native calls with a nonpersistent counting substitute provide no recording or recovery. Idle polling uses an unchanged real store. Back-to-back timings exclude polling intervals.",
        "no_storage": no_storage.report(),
        "discarded_rows": sink.rows,
        "idle_us": idle.report()["us"],
        "idle_rows": len(store.events(stream.session)),
        "sqlite": config,
    }


def _timing(root, pairs):
    # Warm-up uses a different database and never contributes support.
    warm = _Store(root / "warm.sqlite")
    for enabled in (False, True, True, False):
        _timed(warm, _Stats(), enabled)
    path = root / "capture.sqlite"
    store = _Store(path)
    batch = {"empty_bytes": path.stat().st_size}
    stats = {"off": _Stats(), "on": _Stats()}
    truth = []
    orders = []
    for i in range(pairs):
        order = ("off", "on") if i % 2 == 0 else ("on", "off")
        orders.append("/".join(order))
        for arm in order:
            sid, log = _timed(store, stats[arm], arm == "on")
            if sid:
                truth.append((sid, log))
    batch["before_mining_bytes"] = path.stat().st_size
    start = clock()
    miner = Miner(store)
    drafts = miner.process(now=source._now())
    available = clock()
    initial = miner.last_processed
    _require(miner.process(now=source._now()) == drafts)
    scores = []
    rows = 0
    for sid, log in truth:
        events = store.events(sid)
        rows += len(events)
        scores.append(_score(log, events))
    batch.update(
        sessions=len(truth),
        rows=rows,
        raw_callbacks=stats["on"].callbacks,
        quality=_quality(scores),
        mining_ms=(available - start) / 1e6,
        events_per_second=round(rows * 1e9 / (available - start), 2),
        available_after_last_close_ms=(available - stats["on"].close_times[-1]) / 1e6,
        available_after_first_close_ms=(available - stats["on"].close_times[0]) / 1e6,
        draft_support=_support(drafts),
        first_pass_processed=initial,
        second_pass_processed=miner.last_processed,
        after_mining_bytes=path.stat().st_size,
    )
    result = {k: v.report() for k, v in stats.items()}
    result["orders"] = orders
    result["compare"] = {
        key: compare(result["off"]["us"][key]["p95"], result["on"]["us"][key]["p95"])
        for key in ("action", "edit", "invoke", "serial_action", "serial_episode")
    }
    return result, batch, scores


def _case(store, mode, name):
    excluded = 0
    with _form({"silent": 0, "double_notice": 2}.get(name, 1)) as app:
        stream = _stream(store, app, mode)

        def steps(hooks, seq):
            for op in seq:
                app.send(op)
                _poll(app, stream, hooks)

        with source._Events(app.owner, app.controls) as hooks:
            if name == "other_window":
                # Same process and thread. Its child handles are never authorized.
                with message_form() as ((other, edit, button, _), calls, _):
                    gui.SetWindowText(edit, CANARY)
                    gui.SendMessage(other, c.WM_COMMAND, 20, button)
                    _require(len(calls) == 1 and not _poll(app, stream, hooks))
                    excluded = 2
            if name == "overflow":
                for _ in range(260):
                    app.send("edit")
                try:
                    _poll(app, stream, hooks)
                except source._Boundary:
                    _require(app.edits == 260 and len(hooks.queue) >= 256)
                    stream.interrupt(now=source._now())
                else:
                    raise AssertionError("queue loss went unnoticed")
            elif name == "merged_states":
                steps(hooks, ("edit",))
                app.send("checking")
                app.send("valid")
                _poll(app, stream, hooks)
                _require(not stream.active)
            elif name == "pause":
                steps(hooks, _NORMAL[:4])
                stream.interrupt(now=source._now())
            else:
                steps(hooks, _NORMAL[:3])
                if name == "corrected":
                    steps(hooks, ("invoke", "invalid", "checking"))
                steps(hooks, ("valid", "invoke"))
                if name == "double_call":
                    steps(hooks, ("invoke",))
                steps(hooks, ("ready",))
                if name == "two_rounds":
                    steps(hooks, ("idle", *_NORMAL))
        if name == "pause":
            # No hook during the gap. Exclude this invocation from recall.
            excluded = 1
            app.send("invoke")
            _require(app.log.pop()[0] == "invoke")
            _require(not stream.active)
            _, state = source._layout(app.root, app.profile)
            stream.resume(now=source._now(), state=state)
            with source._Events(app.owner, app.controls) as hooks:
                steps(hooks, ("invoke", "ready"))
        stream.finish(now=source._now())
        events = store.events(stream.session)
        miner = Miner(store)
        drafts = miner.process(now=source._now())
        scored = _score(app.log, events)
        result = dict(
            quality=_quality([scored]),
            actual_invokes=sum(a[0] == "invoke" for a in app.log),
            saved_invokes=sum(e.kind == "invoke" for e in events),
            excluded_operations=excluded,
            gaps=sum(e.kind == "gap" for e in events),
            edit_changes=app.edits,
            saved_edits=sum(e.kind == "edit" for e in events),
            spans=sorted(s.pattern.kind for s in miner.evidence(stream.session)),
            draft_support=_support(drafts),
            oracle=[[k, state] for k, _, state, _ in app.log],
            saved=[[e.kind, e.state, e.actor, e.segment] for e in events],
        )
        return result, scored


def _boundaries(root, scores):
    cases = {}
    measured = len(scores)
    supported = scores.copy()
    for mode in ("demo", "routine"):
        cases[mode] = {}
        for name in _CASES:
            result, row = _case(TraceStore(root / f"{mode}_{name}.sqlite"), mode, name)
            cases[mode][name] = result
            scores.append(row)
            if name in _SUPPORTED:
                supported.append(row)
    store = TraceStore(root / "quorum.sqlite")
    first, a = _case(store, "routine", "two_rounds")
    second, b = _case(store, "routine", "normal")
    scores.extend((a, b))
    supported.extend((a, b))
    routine = dict(
        episodes_in_first=first["spans"].count("program"),
        first_drafts=sorted(first["draft_support"]),
        second_support=second["draft_support"],
    )
    totals = {
        "all_native": _quality(scores),
        "supported": _quality(supported),
        "boundary_only": _quality(scores[measured:]),
    }
    return cases, routine, totals


def _symbolic(root):
    profile = Profile("fixture.exe/example", "v1", "run", ("Input",), ("Run",), {s: s.title() for s in STATES[:-1]})
    store = TraceStore(root / "counterexamples.sqlite")
    now = source._now()

    def start():
        return store.start(profile, "demo", consent=True, now=now)

    sid = start()
    for first in (True, False):
        _require(store.append(sid, 1, "edit", 0, "idle", now=now) is first)
    try:
        store.append(sid, 3, "invoke", 0, "idle", now=now)
    except ValueError:
        pass
    result = dict(sequence_replay_rows=len(store.events(sid)), reordered_status=store.sessions()[0].status)
    for name, actor in (("foreign_actor", "skydive"), ("unclosed", "unknown")):
        session = start()
        store.append(session, 1, "edit", 0, "idle", now=now)
        store.append(session, 2, "invoke", 0, "idle", now=now, actor=actor)
        store.append(session, 3, "state", -1, "ready", now=now, actor="app")
        if name == "foreign_actor":
            store.finish(session, now=now)
        observer = TraceStore(store.path)
        result[name + "_drafts"] = sorted(_support(Miner(observer).process(now=now)))
    return result


def _privacy(root):
    store = TraceStore(root / "withdraw.sqlite")
    with _form() as app:
        stream = _stream(store, app, "demo")
        with source._Events(app.owner, app.controls) as hooks:
            app.send("edit")
            _poll(app, stream, hooks)
        store.delete(stream.session)
        withdrawn = False
        try:
            stream.notify("invoke", 0, now=source._now())
        except ValueError:
            withdrawn = not store.related(stream.session)
        gui.SendMessage(app.edit, c.EM_SETPASSWORDCHAR, ord("*"), 0)
        password = False
        try:
            source._layout(app.root, app.profile)
        except source._Boundary:
            password = True
    hits = 0
    for file in root.iterdir():
        if file.is_file():
            data = file.read_bytes()
            hits += sum(data.count(CANARY.encode(enc)) for enc in ("utf8", "utf-16-le"))
    _require(withdrawn and password and not hits)
    return dict(password_rejected=password, withdrawal_rejected=withdrawn, persisted_canary_hits=hits)


def run(pairs=48):
    if type(pairs) is not int or pairs < 2 or pairs % 2:
        raise ValueError("choose an even pair count >= 2")
    with TemporaryDirectory(prefix="pm-cost-") as folder:
        root = Path(folder)
        timing, batch, rows = _timing(root, pairs)
        probes = _cost_probes(root, pairs)
        native, routine, totals = _boundaries(root, rows)
        symbolic = _symbolic(root)
        privacy = _privacy(root)
    return {
        "scope": "Windows HWND_MESSAGE; synthetic app, own thread, native edit/status and app-notified WM_COMMAND. No human data or actual user input.",
        "limits": [
            "No interactive foreground, cross-process or lock-screen trial. No model or co-load.",
            "Observed calls are evidence, not execution receipts. A ready label does not prove a business effect.",
            "A scripted second session tests the origin-count rule only. No human independence claim.",
        ],
        "method": {
            "python": sys.version.split()[0],
            "pairs": pairs,
            "warmup_pairs": 2,
            "quantile": "nearest rank, microseconds",
            "load": "Two field changes in one generation, Checking, Valid, Run, Ready. Identical app-side log in both arms.",
            "action": "Synchronous edit and invoke calls, before pumping notifications. Excludes independent state changes.",
            "serial": "One message pump after every change. On includes actual recorder and SQLite; off pumps only. Episode from first edit to final pump, setup/teardown separate. No 25 ms sleep or production foreground checks.",
            "limits": "No independent host latency estimate. P95 > +5% flags investigation, not a user-facing slowdown estimate.",
            "resources": "Process CPU and Windows transfer bytes for each open-to-close run. RSS max sampled at boundaries. IO includes journals, not physical device bytes. SQLite footprint sampled at rest.",
            "match": "Per session and bound object, one-to-one monotone slot, action and before-state. 0..500 ms after oracle. Consecutive changes per edit generation count once. Exclude non-authorized actions.",
            "quality": "Recall and precision refer to edit generations and invocations. Event metrics additionally include independent status readbacks. Gaps are counted separately. Boundary-only excludes the timed cohort.",
            "supported": list(_SUPPORTED) + ["two_rounds"],
            "drafts": "Batch uses fresh scripted demo sessions. Cases use separate stores; no automatic publication.",
        },
        "timing": timing,
        "cost_probes": probes,
        "batch": batch,
        "native_cases": native,
        "routine": routine,
        "totals": totals,
        "symbolic_only": symbolic,
        "privacy": privacy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=48)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new result file")
    report = run(args.pairs)
    blocked = ("screen_control", "freefall", "local_llama", "procedural_memory.online")
    _require(not any(m == p or m.startswith(p + ".") for p in blocked for m in sys.modules))
    report["isolated_import_check"] = list(blocked)
    body = json.dumps(report, indent=2)
    _require(CANARY not in body)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(body + "\n")
    print(json.dumps(report["timing"]["compare"]))


if __name__ == "__main__":
    main()
