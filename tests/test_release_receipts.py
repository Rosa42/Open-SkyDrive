"""Only in-memory event sinks. Never create a native input backend."""

import asyncio
from types import SimpleNamespace

import pytest

from freefall.act.events import HeldState, OSEvent
from freefall.act.executor import Executor
from freefall.clock import SessionClock
from freefall.commands import parse_line
from freefall.safety.killswitch import KillSwitch


def identity(event):
    return event.kind, event.key or event.button


class Sink:
    def __init__(self, faults):
        self.faults = faults
        self.attempted = []

    def post(self, event):
        self.attempted.append(event)
        if exc := self.faults.get(identity(event)):
            raise exc


DRAG = "mouse_drag", "right"
UP = "mouse_up", "right"
SHIFT = "key_up", "shift"
CONTROL = "key_up", "control"


def holding(faults):
    ex = Executor(Sink(faults), SessionClock(), live=True)
    ex.held = HeldState(["control", "shift"], "right")
    ex.pressed_at = (18.5, 20.5)
    ex.pointer = (72.5, 92.5)
    return ex


@pytest.mark.parametrize(
    "failed", [(DRAG,), (UP,), (SHIFT,), (CONTROL,), (DRAG, UP, SHIFT), (DRAG, UP, SHIFT, CONTROL)]
)
def test_partial_cleanup_only_returns_acknowledged_events_and_remembers_unknown(failed):
    ex = holding({event: TimeoutError("private detail") for event in failed})
    returned = ex.release_all()
    assert [identity(e) for e in ex.backend.attempted] == [DRAG, UP, SHIFT, CONTROL]
    assert [(e.x, e.y) for e in ex.backend.attempted[:2]] == [(18.5, 20.5)] * 2
    assert returned == [e for e in ex.backend.attempted if identity(e) not in failed]
    assert ex.killswitch.stopped and "private detail" not in ex.killswitch.reason
    assert ex.held == HeldState() and ex.pressed_at is None
    assert [r.event for r in ex.release_receipts] == ex.backend.attempted
    assert [r.event for r in ex.release_receipts if r.returned] == returned
    assert tuple(identity(ev) for ev in ex.release_unknown) == failed
    assert all(r.live for r in ex.release_receipts)
    assert "private detail" not in repr(ex.release_receipts)
    first = ex.release_receipts
    assert ex.release_all() == [] and ex.release_receipts == first
    assert len(ex.backend.attempted) == 4
    # Replacing a switch between tasks cannot make an unknown release safe.
    ex.killswitch = KillSwitch()
    result = asyncio.run(ex.execute(parse_line('type "blocked"'), None))
    assert result.error and not result.injected and not result.events
    assert ex.killswitch.stopped and len(ex.backend.attempted) == 4
    assert ex.release_receipts == first


def test_clean_exit_after_stop_still_rewinds_and_preserves_original_reason():
    ex = holding({})
    ex.killswitch.trigger("capture lost")
    result = ex.release_all()
    assert result == ex.backend.attempted and [identity(e) for e in result] == [DRAG, UP, SHIFT, CONTROL]
    assert ex.killswitch.reason == "capture lost" and ex.pointer == (18.5, 20.5)
    assert not ex.release_unknown and all(r.returned for r in ex.release_receipts)
    assert ex.release_all() == [] and len(ex.release_receipts) == 4


def test_preexisting_stop_does_not_hide_fault_or_change_reason():
    ex = holding({UP: OSError()})
    ex.killswitch.trigger("user stop")
    ex.release_all()
    assert ex.killswitch.reason == "user stop"
    assert [identity(e) for e in ex.release_unknown] == [UP]


def test_reseeded_held_state_cannot_replay_unknown_or_erase_earlier_failure():
    ex = holding({UP: TimeoutError(), SHIFT: OSError()})
    ex.release_all()
    first = ex.release_receipts
    ex.killswitch = KillSwitch()
    ex.backend.faults = {CONTROL: RuntimeError()}
    ex.held = HeldState(["shift", "control"], "left")
    returned = ex.release_all()
    assert [identity(e) for e in returned] == [("mouse_up", "left")]
    assert ex.release_receipts[: len(first)] == first
    assert [identity(e) for e in ex.release_unknown] == [UP, SHIFT, CONTROL]
    assert [identity(e) for e in ex.backend.attempted[4:]] == [("mouse_up", "left"), CONTROL]
    assert ex.killswitch.stopped and ex.held == HeldState()


def test_release_failure_inside_final_guard_blocks_even_the_hover():
    ex = Executor(Sink({SHIFT: TimeoutError()}), SessionClock(), live=True)
    calls = 0

    def approve():
        nonlocal calls
        calls += 1
        if calls == 2:
            ex.held.keys.append("shift")
            ex.release_all()
        return True

    frame = SimpleNamespace(width=400, height=300, display=None)
    click = parse_line("click 40 90", width=400, height=300)
    result = asyncio.run(ex.execute(click, frame, before_click=approve))
    assert result.error and not result.events and not result.injected
    assert [identity(e) for e in ex.backend.attempted] == [SHIFT]
    assert ex.killswitch.stopped and [identity(e) for e in ex.release_unknown] == [SHIFT]


@pytest.mark.parametrize("fault", [SHIFT, UP])
def test_failed_planned_release_never_retries_the_uncertain_up(fault):
    original = OSError("no reply")
    ex = holding({fault: original})
    command = "release shift" if fault == SHIFT else "release mouse"
    with pytest.raises(OSError) as raised:
        asyncio.run(ex.execute(parse_line(command), None))
    assert raised.value is original
    attempts = [identity(e) for e in ex.backend.attempted]
    assert attempts.count(fault) == 1 and attempts.count(CONTROL) == 1
    assert attempts.count(UP) == attempts.count(SHIFT) == 1
    assert ex.held == HeldState() and not ex.release_all()
    assert ex.killswitch.stopped and [identity(e) for e in ex.release_unknown] == [fault]


def test_command_failure_wins_over_all_cleanup_failures():
    original = RuntimeError("original failure")
    ex = holding(
        {("unicode", "left"): original, DRAG: ValueError(), UP: TimeoutError(), SHIFT: asyncio.CancelledError()}
    )
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(ex.execute(parse_line('type "x"'), None))
    assert raised.value is original
    assert ex.killswitch.stopped and ex.held == HeldState()
    assert ex.pointer is None and [identity(e) for e in ex.release_unknown] == [DRAG, UP, SHIFT]
    assert identity(ex.backend.attempted[-1]) == CONTROL


def test_cancellation_during_cleanup_propagates_after_remaining_releases():
    ex = holding({UP: asyncio.CancelledError()})
    with pytest.raises(asyncio.CancelledError):
        ex.release_all()
    assert [identity(e) for e in ex.backend.attempted] == [DRAG, UP, SHIFT, CONTROL]
    assert ex.killswitch.stopped and [identity(e) for e in ex.release_unknown] == [UP]


def test_unknown_return_up_is_not_replayed_on_bound_edit_or_shutdown():
    failure = TimeoutError("lost up")
    ex = Executor(Sink({("key_up", "return"): failure}), SessionClock(), live=True)
    with pytest.raises(TimeoutError):
        asyncio.run(ex.execute(parse_line("press enter"), None, before_edit=lambda: True))
    assert ex.release_all() == []
    assert [e.kind for e in ex.backend.attempted] == ["key_down", "key_up"]
    assert [e.key for e in ex.release_unknown] == ["return"] and ex.killswitch.stopped


def test_clean_reuse_replaces_last_receipts_and_does_not_poison_executor():
    ex = holding({})
    ex.release_all()
    ex.backend.attempted.clear()
    r = asyncio.run(ex.execute(parse_line("hold shift"), None))
    assert r.injected and not r.error
    assert [identity(e) for e in ex.release_all()] == [SHIFT]
    assert len(ex.release_receipts) == 1 and not ex.release_unknown and not ex.killswitch.stopped


def test_wire_mirror_is_not_a_live_acknowledgement():
    from freefall.server.dispatch import WireSink

    sink = WireSink(SimpleNamespace(clock=SessionClock()))
    sink.held = HeldState(["control"], "right")
    events = sink.release_all()
    assert events[0] == OSEvent("mouse_up", button="right")
    assert [identity(e) for e in events] == [UP, CONTROL]
    assert not sink.release_unknown and not sink.killswitch.stopped
    assert all(r.returned and not r.live for r in sink.release_receipts)


@pytest.mark.parametrize("emergency_ok", [True, False])
@pytest.mark.parametrize("mouse", [False, True])
def test_windows_zero_injection_allows_one_cleanup_of_a_known_held_input(monkeypatch, mouse, emergency_ok):
    import ctypes

    from freefall.act.windows import WindowsBackend

    calls = []

    def inject(n, *args):
        calls.append(n)
        return n if emergency_ok and len(calls) > 1 else 0

    monkeypatch.setattr(ctypes, "get_last_error", lambda: 0, raising=False)
    fake = WindowsBackend.__new__(WindowsBackend)
    fake._user32 = SimpleNamespace(SendInput=inject, MapVirtualKeyW=lambda *args: 0)
    ex = Executor(fake, SessionClock(), live=True)
    ex.held = HeldState([], "left") if mouse else HeldState(["shift"])
    with pytest.raises(OSError, match="0/1"):
        asyncio.run(ex.execute(parse_line("release mouse" if mouse else "release shift"), None))
    assert calls == [1, 1] and ex.killswitch.stopped
    assert bool(ex.release_unknown) == (not emergency_ok)
    assert len(ex.release_receipts) == 1
    assert not ex.release_all() and len(calls) == 2
