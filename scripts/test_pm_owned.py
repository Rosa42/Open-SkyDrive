"""Only our non-displayable message windows, in this thread."""

from dataclasses import replace
from threading import Event
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
import win32gui as gui

from benchmarks.procedural_memory.owned_form import OwnedForm
from procedural_memory import windows_source as source
from procedural_memory.contract import Profile
from procedural_memory.online import Planner
from procedural_memory.release import Release, Proof, Trial
from procedural_memory.trace import TraceStore
from screen_control.core import Journal, Refused, Request


APP = Profile(
    "fixture.exe/form",
    "v1",
    "run",
    ("Name", "City", "Day"),
    ("Send", "Save"),
    {s: s.title() for s in ("idle", "checking", "invalid", "valid", "ready")},
)
VALUES = ("Synthetic_41", "城市_19", "Example_20")


def uid():
    return uuid4().hex


@pytest.mark.parametrize("count", [1, 2, 3])
def test_live_controls_and_layouts(count):
    profile = replace(APP, fields=APP.fields[:count])
    layouts = set()
    for variant in range(4):
        with OwnedForm(profile, variant=variant) as app:
            assert app.profile == profile and app.hwnd == app.window.hwnd == app.owner.hwnd
            assert not gui.IsWindowVisible(app.hwnd)
            assert source._layout(app.hwnd, profile) == (app.controls, "idle")
            snap = app.read(Event())
            assert snap.frame.image is None and snap.frame.epoch == app.epoch and snap.uia and not snap.ocr
            assert tuple(e.label for e in snap.items) == profile.fields + APP.buttons + ("Idle",)
            layouts.add(tuple(e.box for e in snap.items))
            assert app.values == ("",) * count
            for slot in reversed(range(count)):
                assert app.edit(slot, VALUES[slot]) == ("checking" if slot == 0 else "idle")
            assert app.writes == tuple((i, VALUES[i]) for i in reversed(range(count)))
            assert app.values == VALUES[:count]
            app.verify(tuple(enumerate(VALUES[:count])))
            assert app.state == "checking" and app.observe() == "checking"
            for _ in range(2):
                assert app.read(Event()).contains("Checking")
            assert app.observe() == "valid"
            assert app.invoke(1) == "ready"
            assert app.invocations == (1,) and app.effects == ((1, VALUES[:count]),) and app.early == 0
            assert VALUES[0] not in repr(app.read(Event()))
            root = app.hwnd
        assert not gui.IsWindow(root)
        with pytest.raises(Refused):
            app.observe()
    assert len(layouts) == 4


@pytest.mark.parametrize("count", [1, 2, 3])
def test_real_held_out_boxes_are_disjoint(count):
    profile = replace(APP, fields=APP.fields[:count])

    def boxes(variants):
        result = set()
        for variant in variants:
            with OwnedForm(profile, variant=variant) as app:
                snap = app.read(Event())
                for element in snap.items:
                    assert element.box == gui.GetWindowRect(element.key[0])
                    left, top, right, bottom = element.box
                    assert 0 <= left < right <= 540 and 0 <= top < bottom <= 480
                    result.add((element.role, element.label, element.box))
        return result

    assert boxes(range(8)).isdisjoint(boxes((*range(10, 18), 99, 1000)))


def test_same_tick_reads_advance_and_respect_after(monkeypatch):
    with OwnedForm(APP) as app:
        ticks = iter([1.0, 1.0, 1.0, 1.0, 1.0, 1.01, 1.01, 1.01, 1.02, 1.05, 1.05])
        clock = SimpleNamespace(monotonic=lambda: next(ticks))
        monkeypatch.setattr("benchmarks.procedural_memory.owned_form.time", clock)
        stop = Event()
        assert app.read(stop).frame.taken == 1.0
        assert app.read(stop).frame.taken > 1.0
        assert app.read(stop, after=1.03).frame.taken > 1.03


def test_verify_rechecks_state_after_reading(monkeypatch):
    with OwnedForm(APP) as app:
        app.verify(((0, ""),), expected="idle")
        original = gui.GetWindowText

        def changed(child):
            if child == app.controls.edits[0]:
                gui.SetWindowText(app.controls.status, APP.states["invalid"])
            return original(child)

        monkeypatch.setattr(gui, "GetWindowText", changed)
        with pytest.raises(Refused):
            app.verify(((0, ""),), expected="idle")


def test_dispatch_propagates_stop_check(monkeypatch, tmp_path):
    checks = []

    def observe(*args, stopped):
        checks.append(stopped)
        raise Refused("test")

    monkeypatch.setattr("benchmarks.procedural_memory.owned_form.guarded_prepare", observe)
    with OwnedForm(APP) as app:
        stop = Event()
        frame = app.read(stop).frame
        req = Request(app.window, "set", text=VALUES[0], label=APP.fields[0])
        app.dispatch(tmp_path / "journal.sqlite", req, frame, app.epoch, None, stop)
        assert checks == [stop.is_set] and not checks[0]()
        stop.set()
        assert checks[0]()


@pytest.mark.parametrize("delay", [None, 0, 1, 4])
def test_dependency_rejection_is_terminal_but_values_are_preserved(delay):
    with OwnedForm(APP, delay=delay, order_sensitive=True) as app, source._Events(app.owner, app.controls) as listener:
        assert app.edit(0, VALUES[0]) == "idle"
        assert app.edit(1, VALUES[1]) == "idle"
        assert app.edit(2, VALUES[2]) == "invalid"
        batch = []
        deadline = time.monotonic() + 0.4
        while len(batch) < 4 and time.monotonic() < deadline:
            batch.extend(listener.drain())
            if len(batch) < 4:
                time.sleep(0.002)
        assert batch == [("edit", 0), ("edit", 1), ("edit", 2), ("state", -1)]
        assert app.observe() == "invalid"
        with pytest.raises(Refused):
            app.retry_validation()
        with pytest.raises(Refused):
            app.edit(0, "Unwanted")
        assert app.read(Event()).contains("Invalid") and app.values == VALUES
        assert app.writes == tuple(enumerate(VALUES)) and not app.effects and not app.early

    with OwnedForm(APP, delay=delay, order_sensitive=True) as app:
        for i in reversed(range(3)):
            app.edit(i, VALUES[i])
        if delay:
            assert app.state == "checking" and app.invoke(0) == "invalid"
            assert app.retry_validation() == "checking"
            for _ in range(delay):
                app.observe()
        assert app.state == ("idle" if delay is None else "valid")
        assert app.invoke(0) == "ready" and app.effects == ((0, VALUES),)


def test_real_edit_status_and_application_invoke_events(tmp_path):
    profile = replace(APP, fields=APP.fields[:1])
    store = TraceStore(tmp_path / "traces.sqlite")
    stream = source._Stream(store, profile, "demo", parent=None, start=source._now(), seconds=15, state="idle")
    with OwnedForm(profile, delay=1) as app, source._Events(app.owner, app.controls) as listener:

        def check(state, expected):
            deadline = time.monotonic() + 0.4
            batch = []
            while time.monotonic() < deadline:
                batch.extend(listener.drain())
                if len(batch) >= len(expected):
                    break
                time.sleep(0.002)
            assert batch == expected and app.state == state
            source._apply(stream, batch, app.state, now=source._now())

        check(app.edit(0, VALUES[0]), [("edit", 0), ("state", -1)])
        check(app.invoke(1), [("invoke", 1), ("state", -1)])
        assert app.state == "invalid" and app.early == 1 and app.effects == ()
        check(app.retry_validation(), [("state", -1)])
        check(app.observe(), [("state", -1)])
        check(app.invoke(0), [("invoke", 0), ("state", -1)])
        assert app.state == "ready" and app.invocations == (1, 0) and app.effects == ((0, VALUES[:1]),)
    stream.finish(now=source._now())
    assert [(e.kind, e.slot, e.state) for e in store.events(stream.session)] == [
        ("edit", 0, "idle"),
        ("state", -1, "checking"),
        ("invoke", 1, "checking"),
        ("state", -1, "invalid"),
        ("state", -1, "checking"),
        ("state", -1, "valid"),
        ("invoke", 0, "valid"),
        ("state", -1, "ready"),
    ]


def test_app_knows_actual_controls_even_if_observer_swaps_slots(monkeypatch):
    original = source._layout

    def swapped(hwnd, profile):
        controls, state = original(hwnd, profile)
        return replace(controls, edits=controls.edits[::-1]), state

    monkeypatch.setattr(source, "_layout", swapped)
    with pytest.raises(Refused), OwnedForm(APP):
        pytest.fail("observer defined its own oracle")


def test_unarmed_command_and_altered_control_are_refused():
    import win32con as c

    with OwnedForm(APP, delay=0) as app:
        for i, value in enumerate(VALUES):
            app.edit(i, value)
        gui.SendMessage(app.hwnd, c.WM_COMMAND, 300, app.controls.buttons[0])
        assert app.invocations == app.effects == ()
        gui.SetWindowText(app.controls.buttons[0], "Unexpected")
        for operation in (app.observe, lambda: app.invoke(0), lambda: app.read(Event())):
            with pytest.raises(Refused):
                operation()
        assert app.invocations == app.effects == ()


@pytest.mark.parametrize("delay,state", [(None, "idle"), (0, "valid")])
def test_readback_and_rejections(delay, state):
    with OwnedForm(APP, delay=delay) as app:
        stopped = Event()
        stopped.set()
        for action in (
            lambda: app.read(stopped),
            lambda: app.read(Event(), timeout=0),
            app.retry_validation,
            lambda: app.edit(-1, "X"),
            lambda: app.edit(True, "Y"),
            lambda: app.invoke(-1),
            lambda: app.verify(((0, ""), (0, ""))),
            lambda: app.edit(0, "A\0B"),
        ):
            with pytest.raises(Refused):
                action()
        assert app.writes == () and app.invocations == ()
        for i, value in enumerate(VALUES):
            app.edit(i, value)
        assert app.state == state
        gui.SetWindowText(app.controls.edits[1], "Substitute_12")
        with pytest.raises(Refused):
            app.verify(tuple(enumerate(VALUES)))
        assert app.writes[-1] == (1, "Substitute_12")
        assert app.invoke(0) == "ready"
        assert app.effects == ((0, (VALUES[0], "Substitute_12", VALUES[2])),)


def publish(release, policy, *, dependent=False):
    now = source._now
    stream = source._Stream(
        release.store,
        APP,
        "correction" if policy == "guard" else "demo",
        parent=None,
        start=now(),
        seconds=30,
        state="idle",
    )
    order = (2, 1, 0) if dependent else (2, 0, 1)
    with OwnedForm(APP, delay=1, order_sensitive=dependent) as demo:
        for i in order:
            stream.notify("edit", i, now=now())
            stream.observe(demo.edit(i, VALUES[i]), now=now())
        if policy == "guard":
            stream.notify("invoke", 1, now=now())
            stream.observe(demo.invoke(1), now=now())
            stream.observe(demo.retry_validation(), now=now())
        stream.observe(demo.observe(), now=now())
        stream.notify("invoke", 1, now=now())
        stream.observe(demo.invoke(1), now=now())
    stream.finish(now=now())
    draft = next(d for d in release.drafts(now=now()) if d.pattern.kind == policy)
    trials = []
    for delay, action in [(0, "invoke"), (0, "wait"), (1, "wait"), (1, "invoke")]:
        if delay and action == "invoke" and policy != "guard":
            continue
        with OwnedForm(APP, delay=delay, variant=1, order_sensitive=dependent) as app:
            for i in order:
                app.edit(i, VALUES[i])
            before = app.state
            after = app.invoke(1) if action == "invoke" else app.observe()
            trials.append(Trial(uid(), before, action, after, len(app.effects)))
    proof = Proof.for_draft(draft, now=now(), trials=tuple(trials))
    release.publish(draft, APP, proof, approved=True, now=now())


@pytest.mark.parametrize(
    "policy",
    ["none", "guard", "program", "stale", "wrong_window", "wrong_runtime", "dependent_guard", "dependent_program"],
)
def test_guarded_controller_journal_and_oracle(tmp_path, monkeypatch, policy):
    release = Release(tmp_path)
    planner = Planner(tmp_path)
    journal = Journal(tmp_path / "actions.sqlite")
    dependent = policy.startswith("dependent_")
    kind = policy.removeprefix("dependent_")
    if kind in ("guard", "program"):
        publish(release, kind, dependent=dependent)
    with OwnedForm(APP, variant=12, order_sensitive=dependent) as app, OwnedForm(APP) as other:

        def dispatch(path, req, frame, epoch, focus, stop):
            if policy == "wrong_window":
                req = replace(req, target=other.window)
            elif policy == "wrong_runtime":
                req = replace(req, runtime=other.binding.runtime[0])
            elif policy == "stale":
                frame = replace(frame, taken=frame.taken - 10)
            return app.dispatch(path, req, frame, epoch, focus, stop)

        monkeypatch.setattr("screen_control.loop.dispatch", dispatch)
        outcome = planner.run(
            planner.plan(APP, 1),
            VALUES,
            app,
            app.window,
            app.epoch,
            journal,
            Event(),
            approved=True,
            task=uid(),
            obj=uid(),
            record=True,
        )
        assert other.values == ("", "", "") and other.effects == ()
        if policy == "dependent_guard":
            assert outcome.reason == "invalid" and outcome.status != "verified"
            assert app.state == "invalid" and app.writes == tuple(enumerate(VALUES)) and app.values == VALUES
            assert not app.invocations and not app.effects and not app.early
        elif kind in ("guard", "program"):
            assert outcome.status == "verified" and app.early == 0
            assert app.effects == ((1, VALUES),) and app.invocations == (1,)
            assert journal.pending(app.window) is None
            order = {"program": (2, 0, 1), "guard": (0, 1, 2), "dependent_program": (2, 1, 0)}[policy]
            assert app.writes == tuple((i, VALUES[i]) for i in order)
        elif policy == "none":
            assert outcome.status == "unknown" and app.early == 1 and not app.effects
            assert journal.pending(app.window)
        else:
            assert outcome.status != "verified" and app.writes == app.effects == app.invocations == ()
    for file in tmp_path.iterdir():
        if file.is_file():
            blob = file.read_bytes()
            for value in VALUES:
                assert value.encode() not in blob and value.encode("utf-16-le") not in blob
