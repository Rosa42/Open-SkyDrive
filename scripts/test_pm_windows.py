"""Offline checks; never register with or enumerate the interactive desktop."""

from dataclasses import replace
import hashlib
from unittest.mock import Mock, call

import pytest

from procedural_memory.contract import Profile
from procedural_memory import windows_source as win


PROFILE = Profile(
    "demo.exe/form",
    "a" * 32,
    "run",
    ("Input",),
    ("Run",),
    {s: s.title() for s in ("idle", "checking", "valid", "invalid", "ready")},
)


def test_image_version_is_content_bound(tmp_path):
    image = tmp_path / "program.exe"
    image.write_bytes(b"one")
    assert win.image_version(str(image)) == hashlib.sha256(b"one").hexdigest()[:32]
    updated = tmp_path / "replacement"
    updated.write_bytes(b"two")
    updated.replace(image)
    assert win.image_version(str(image)) == hashlib.sha256(b"two").hexdigest()[:32]
    image.unlink()
    with pytest.raises(ValueError, match="image"):
        win.image_version(str(image))


def test_refuse_before_touching_system():
    store = Mock()
    params = dict(profile=PROFILE, hwnd=1, mode="demo", consent=True, seconds=25)
    for patch in [
        dict(hwnd=0),
        dict(hwnd=True),
        dict(hwnd=-1),
        dict(mode="skydive"),
        dict(consent=False),
        dict(consent=1),
        dict(seconds=True),
        dict(seconds=0),
        dict(seconds=1801),
        dict(profile=replace(PROFILE, version="manual")),
    ]:
        with pytest.raises(ValueError):
            win.record_window(store, **(params | patch))
    assert store.mock_calls == []


def observer():
    store = Mock()
    store.start.return_value = "b" * 32
    store.append.return_value = True
    recorder = win._Stream(store, PROFILE, "demo", parent=None, start=100, state="idle", seconds=2)
    return recorder, store


def rows(store):
    return [(c.args[1:], c.kwargs["actor"]) for c in store.append.call_args_list]


def test_edit_coalesces_and_preserves_attempts_before_readback():
    observer_, store = observer()
    for now in range(110, 117):
        observer_.notify("edit", 0, now=now)
    observer_.observe("checking", now=130)
    observer_.observe("checking", now=150)
    observer_.observe("valid", now=300)
    observer_.notify("invoke", 0, now=304)
    observer_.notify("invoke", 0, now=309)
    observer_.observe("ready", now=311)
    observer_.finish(now=312)
    assert rows(store) == [
        ((1, "edit", 0, "idle"), "unknown"),
        ((2, "state", -1, "checking"), "app"),
        ((3, "state", -1, "valid"), "app"),
        ((4, "invoke", 0, "valid"), "unknown"),
        ((5, "invoke", 0, "valid"), "unknown"),
        ((6, "state", -1, "ready"), "app"),
    ]
    assert store.finish.call_args == call("b" * 32, now=312)


def test_state_change_never_creates_action_or_user_attribution():
    obs, store = observer()
    obs.observe("ready", now=120)
    assert rows(store) == [((1, "state", -1, "ready"), "app")]


@pytest.mark.parametrize("intermediate", [(), ("checking", "valid"), ("invalid", "checking", "valid")])
def test_missing_invocation_preserves_state_then_fences_capture(intermediate):
    obs, store = observer()
    obs.notify("edit", 0, now=101)
    for i, state in enumerate(intermediate, 110):
        obs.observe(state, now=i)
    win._apply(obs, [("state", -1)], "ready", now=130)
    assert not obs.active
    store.pause.assert_called_once_with(obs.session)
    assert [item[0][1:] for item in rows(store)][-2:] == [("state", -1, "ready"), ("gap", -1, "unknown")]
    assert [item[1] for item in rows(store)][-2:] == ["app", "unknown"]
    before = rows(store)
    obs.notify("invoke", 0, now=131)
    obs.observe("idle", now=132)
    assert rows(store) == before and not any(r[0][1] == "invoke" for r in before)


@pytest.mark.parametrize("case", ["earlier_round", "new_edit", "rejected_call"])
def test_previous_call_is_not_evidence_for_an_unobserved_invocation(case):
    obs, store = observer()
    obs.notify("edit", 0, now=101)
    obs.notify("invoke", 0, now=102)
    if case == "earlier_round":
        obs.observe("ready", now=103)
        obs.observe("idle", now=104)
    if case == "rejected_call":
        obs.observe("invalid", now=104)
    else:
        obs.notify("edit", 0, now=105)
    obs.observe("valid", now=106)
    obs.observe("ready", now=107)
    assert not obs.active and [r[0][1] for r in rows(store)].count("invoke") == 1
    assert rows(store)[-1][0][1] == "gap"


def test_explicit_resume_never_inherits_an_edit_or_a_call():
    obs, store = observer()
    obs.notify("edit", 0, now=101)
    obs.interrupt(now=102)
    obs.resume(now=103, state="valid")
    obs.observe("ready", now=104)
    obs.observe("idle", now=105)
    win._apply(obs, [("edit", 0), ("invoke", 0), ("state", -1)], "ready", now=106)
    assert obs.active and [r[0][1] for r in rows(store)].count("gap") == 1


def test_pause_resume_discards_late_events_and_starts_new_segment():
    obs, store = observer()
    obs.notify("edit", 0, now=101)
    obs.interrupt(now=115)
    obs.notify("invoke", 0, now=150)
    obs.observe("ready", now=156)
    assert rows(store)[-1][0] == (2, "gap", -1, "unknown")
    obs.resume(now=200, state="checking")
    obs.notify("edit", 0, now=205)
    obs.finish(now=210)
    obs.notify("invoke", 0, now=211)
    obs.observe("ready", now=212)
    obs.finish(now=213)
    assert rows(store) == [
        ((1, "edit", 0, "idle"), "unknown"),
        ((2, "gap", -1, "unknown"), "unknown"),
        ((3, "edit", 0, "checking"), "unknown"),
    ]
    store.pause.assert_called_once()
    store.resume.assert_called_once_with("b" * 32, consent=True, now=200)
    store.finish.assert_called_once()


@pytest.mark.parametrize("now", [80, 2100, 2199])
def test_clock_expiry_and_reversal_stop_capture(now):
    obs, store = observer()
    obs.notify("invoke", 0, now=now)
    assert not any(c.args[2] == "invoke" for c in store.append.call_args_list)
    assert not obs.active


@pytest.mark.parametrize("kind, slot", [("invoke", True), ("invoke", 1), ("edit", -1), ("entered_secret", 0)])
def test_malformed_events_mark_a_gap_without_forwarding_payload(kind, slot):
    obs, store = observer()
    obs.notify(kind, slot, now=150)
    assert not obs.active and "entered_secret" not in str(store.mock_calls)
    assert rows(store) == [((1, "gap", -1, "unknown"), "unknown")]


def test_unknown_status_never_serializes_its_content():
    obs, store = observer()
    obs.observe("canary@example.test", now=150)
    assert not obs.active and "canary" not in str(store.mock_calls)
    assert rows(store) == [((1, "gap", -1, "unknown"), "unknown")]


def test_event_batches_never_infer_order_after_intermediate_states():
    obs, store = observer()
    win._apply(obs, [("state", -1), ("invoke", 0)], "ready", now=140)
    assert rows(store) == [((1, "gap", -1, "unknown"), "unknown")]


def test_batch_captures_pre_action_state_and_independent_readback():
    obs, store = observer()
    win._apply(obs, [("edit", 0), ("state", -1)], "valid", now=120)
    win._apply(obs, [("invoke", 0), ("state", -1)], "ready", now=150)
    assert rows(store)[2:] == [((3, "invoke", 0, "valid"), "unknown"), ((4, "state", -1, "ready"), "app")]


def test_foreign_focus_stale_callbacks_and_invalid_actor_are_never_forwarded():
    events = win._Events(win._Owner(1, 2, 3, 4), win._Controls((10,), (20,), 30, (40,)))
    events._hooks.append(5)
    events._receive(6, 0x800E, 10, -4, 0, 3, 101)
    events._receive(5, 0x800E, 10, -4, 0, 4, 101)
    events._receive(5, 0x800E, 99, -4, 0, 3, 101)
    events._receive(5, 0x8013, 20, -4, 0, 3, 102)
    assert list(events.queue) == [("invoke", 0, 102)]
    events._receive(5, 0x8005, 99, -4, 0, 3, 105)
    assert events._fault


def test_guard_denies_stale_foreground_and_locked_desktop(monkeypatch):
    import sys

    owner = win._Owner(5, 6, 7, 8)
    gui = Mock()
    monkeypatch.setitem(sys.modules, "win32gui", gui)
    monkeypatch.setattr(win, "_desktop_active", lambda: False)
    with pytest.raises(win._Boundary):
        win.focused(owner)
    gui.GetForegroundWindow.assert_not_called()
    monkeypatch.setattr(win, "_desktop_active", lambda: True)
    gui.GetForegroundWindow.return_value = 17
    with pytest.raises(win._Boundary):
        win.focused(owner)
    gui.IsWindowEnabled.assert_not_called()


def test_surface_handles_static_and_disabled_controls_but_denies_overlays(monkeypatch):
    import sys

    owner = win._Owner(1, 2, 3, 4)
    controls = win._Controls((10,), (20,), 30, (40,))
    gui = Mock()
    monkeypatch.setitem(sys.modules, "win32gui", gui)
    gui.IsWindowVisible.return_value = True
    gui.IsWindowEnabled.side_effect = lambda child: child != 20
    gui.GetWindowRect.side_effect = lambda child: (child, 0, child + 8, 8)
    gui.WindowFromPoint.side_effect = lambda p: 10 if p[0] < 20 else 1
    gui.ScreenToClient.side_effect = lambda root, point: point
    gui.ChildWindowFromPointEx.side_effect = lambda root, point, flags: (point[0] // 10) * 10
    monkeypatch.setattr(win, "focused", lambda target: 10)
    win._surface(owner, controls)
    gui.ChildWindowFromPointEx.side_effect = lambda *args: 777
    with pytest.raises(win._Boundary, match="occluded"):
        win._surface(owner, controls)
    gui.WindowFromPoint.side_effect = lambda p: 99
    with pytest.raises(win._Boundary, match="occluded"):
        win._surface(owner, controls)
    monkeypatch.setattr(win, "focused", lambda target: 999)
    with pytest.raises(win._Boundary, match="focus"):
        win._surface(owner, controls)


def test_snapshot_replacement_fails_closed(monkeypatch):
    owner = win._Owner(1, 2, 3, 4)
    controls = win._Controls((10,), (20,), 30, (40,))
    monkeypatch.setattr(win, "_surface", Mock())
    monkeypatch.setattr(win._Owner, "bind", lambda *args: owner)
    monkeypatch.setattr(win, "_layout", lambda *args: (replace(controls, status=991), "valid"))
    with pytest.raises(win._Boundary):
        win._snapshot(owner, PROFILE, controls)
    monkeypatch.setattr(win._Owner, "bind", lambda *args: replace(owner, birth=92))
    with pytest.raises(win._Boundary):
        win._snapshot(owner, PROFILE, None)


def test_layout_rejects_duplicate_names_and_password_controls(monkeypatch):
    import sys

    gui, process = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "win32gui", gui)
    monkeypatch.setitem(sys.modules, "win32process", process)
    monkeypatch.setitem(sys.modules, "win32con", Mock(ES_PASSWORD=0x20, BS_PUSHBUTTON=0, BS_DEFPUSHBUTTON=1))
    process.GetWindowThreadProcessId.return_value = (2, 3)
    gui.GetParent.return_value = 1
    gui.GetWindow.return_value = 10
    gui.GetClassName.return_value = "Edit"
    gui.GetWindowLong.return_value = 0
    gui.SendMessageTimeout.return_value = (1, 0)
    duplicates = set()

    def find(root, after, kind, name):
        assert root == 1 and kind in ("Static", "Button")
        if after:
            return 888 if name in duplicates else 0
        return {"Input": 40, "Run": 20, "Valid": 30}.get(name, 0)

    gui.FindWindowEx.side_effect = find
    assert win._layout(1, PROFILE) == (win._Controls((10,), (20,), 30, (40,)), "valid")
    for name in ("Input", "Run", "Valid"):
        duplicates.add(name)
        with pytest.raises(win._Boundary, match="ambiguous"):
            win._layout(1, PROFILE)
        duplicates.clear()
    gui.GetWindowLong.return_value = 0x20
    with pytest.raises(win._Boundary, match="protected"):
        win._layout(1, PROFILE)
    gui.GetWindowLong.return_value = 0
    gui.SendMessageTimeout.return_value = (1, 42)
    with pytest.raises(win._Boundary, match="protected"):
        win._layout(1, PROFILE)
    gui.GetWindowText.assert_not_called()
    gui.GetDlgItemText.assert_not_called()


def test_record_window_rechecks_authority_after_paused_segment(monkeypatch):
    from contextlib import nullcontext

    store = Mock()
    store.start.return_value = "a" * 32
    commands = iter(["", "p", "r", "", "q"])
    events = Mock()
    events.drain.side_effect = [[("edit", 0)], [("invoke", 0)]]
    monkeypatch.setattr(win, "_command", lambda: next(commands))
    monkeypatch.setattr(win, "_Events", lambda *args: nullcontext(events))
    monkeypatch.setattr(win, "_await_target", lambda *args: ("controls", "valid"))
    monkeypatch.setattr(win, "_snapshot", lambda *args: ("controls", "valid"))
    monkeypatch.setattr(win._Owner, "bind", lambda *args: "owner")
    assert win.record_window(store, PROFILE, 1, "demo", consent=True, seconds=10) == "a" * 32
    assert [r[0][1] for r in rows(store)] == ["edit", "gap", "invoke"]
    store.pause.assert_called_once()
    store.resume.assert_called_once()
    store.finish.assert_called_once()


def test_event_timeline_rejects_regression_overflow_and_stale(monkeypatch):
    import sys

    gui = Mock()
    monkeypatch.setitem(sys.modules, "win32gui", gui)
    gui.PumpWaitingMessages.return_value = 0

    def make():
        events = win._Events(win._Owner(1, 2, 3, 4), win._Controls((10,), (20,), 30, (40,)))
        events._hooks.append(5)
        events._since = 300
        events._ticks = lambda: 1000
        return events

    for times in ((499,), (701, 700), (990,) * 256):
        source = make()
        for tick in times:
            source._receive(5, win._VALUE, 10, -4, 0, 3, tick)
        with pytest.raises(win._Boundary):
            source.drain()
    source = make()
    source._receive(5, win._INVOKED, 20, -4, 0, 3, 910)
    assert source.drain() == [("invoke", 0)]
    source._receive(5, win._VALUE, 10, -4, 0, 3, 899)
    with pytest.raises(win._Boundary):
        source.drain()


def test_deletion_stops_polling_even_without_new_notifications(monkeypatch):
    from contextlib import nullcontext

    store = Mock()
    store.start.return_value = "a" * 32
    store.active.return_value = False
    store.related.return_value = ()
    events = Mock()
    commands = iter(["", "q"])
    snapshot = Mock(return_value=("controls", "valid"))
    monkeypatch.setattr(win, "_command", lambda: next(commands))
    monkeypatch.setattr(win, "_Events", lambda *args: nullcontext(events))
    monkeypatch.setattr(win, "_await_target", lambda *args: ("controls", "valid"))
    monkeypatch.setattr(win, "_snapshot", snapshot)
    monkeypatch.setattr(win._Owner, "bind", lambda *args: "owner")
    with pytest.raises(ValueError, match="revoked"):
        win.record_window(store, PROFILE, 1, "demo", consent=True, seconds=10)
    snapshot.assert_not_called()
    store.finish.assert_not_called()
