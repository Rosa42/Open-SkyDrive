"""Product Brain, SafetyGate and live Executor. The only backend is an in-memory event list."""

import asyncio
from dataclasses import FrozenInstanceError, replace
from unittest.mock import AsyncMock

import pytest

from freefall.act.executor import ExecResult, Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.local import LocalDecider
from freefall.point import PointResult
from freefall.point.bound import BoundClick
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate, Verdict
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame


def make_frame():
    return Frame(b"one", 400, 300, 1.0, display=DisplayGeometry(2, 50, -10, 400, 300, scale=1))


class Pointer:
    name = "local-bound-test"

    def __init__(self, offer, replay):
        self.offer = offer
        self.replay = replay
        self.accepted = []

    async def point(self, instruction, *, frames, dispatch, should_stop, stop_after_press):
        self.accepted.append(await dispatch(self.offer))
        if self.replay:
            self.accepted.append(await dispatch(self.offer))
        return PointResult("pressed" if all(self.accepted) else "stopped")


def exercise(fault="", stage="gate", replay=False, following=""):
    clock = SessionClock()
    now = [1.01]
    clock.now = lambda: now[0]
    ring = FrameRing()
    frame = ring.push(make_frame())
    stop = KillSwitch()
    backend = DryRunBackend()
    executor = Executor(backend, clock, stop, live=True)
    counter = [0]
    executor.user_event_count = lambda: counter[0]
    decider = LocalDecider()
    gate = SafetyGate(decider, live=True)
    pointer = Pointer(BoundClick(frame, 123, 45), replay)
    brain = Brain(
        provider=FakeProvider(script='point "Click a blue target"\n' + following),
        decider=decider,
        ring=ring,
        executor=executor,
        gate=gate,
        clock=clock,
        killswitch=stop,
        config=BrainConfig(max_turns=1, app_response_timeout_s=0.01, replan_check=False),
        printer=lambda m: None,
        pointer=pointer,
    )

    def change(at):
        if stage != at:
            return
        if fault == "expire":
            now[0] = 1.151
            frame.meta["verified_t"] = now[0]
        if fault == "reverse":
            now[0] = 0.9
        if fault == "rollback":
            now[0] = 1.005
        if fault == "new":
            ring.push(replace(frame))
        if fault == "display":
            frame.display.x += 4
        if fault == "jpeg":
            frame.jpeg = b"two"
        if fault == "intervene":
            counter[0] += 1
        if fault == "stop":
            stop.trigger("stop test")
        if fault == "interrupt":
            brain.interrupted.set()

    assess = gate.assess

    async def confirm(cmd, verdict):
        change("confirm")
        return True

    if stage == "confirm":
        gate.confirm = AsyncMock(side_effect=confirm)

    async def check(cmd, *args, **kwargs):
        verdict = await assess(cmd, *args, **kwargs)
        if cmd.verb == "click":
            change("gate")
            if fault == "deny":
                return Verdict("deny", "test denial")
            if stage == "confirm":
                return Verdict("confirm", "test confirmation")
        return verdict

    gate.assess = AsyncMock(side_effect=check)
    if fault == "empty":
        executor.execute = AsyncMock(side_effect=lambda cmd, *args, **kwargs: ExecResult(cmd))
    post = backend.post

    def emit(ev):
        post(ev)
        if ev.kind == "mouse_move":
            asyncio.get_running_loop().call_soon(change, "hover")
        elif ev.kind == "mouse_down":
            change("down")

    backend.post = emit
    if fault == "remote":

        class Remote:
            held = executor.held
            release_all = executor.release_all
            execute = AsyncMock(side_effect=AssertionError("unprotected sink"))

        brain.executor = Remote()
    change("before")
    result = asyncio.run(brain.run("Click a blue target"))
    return pointer.accepted, [e.kind for e in backend.posted], result.timings, gate, executor


def test_bound_click_product_path():
    accepted, events, timings, gate, _ = exercise()
    assert accepted == [True] and events == ["mouse_move", "mouse_down", "mouse_up"]
    assert any(c.args[0].verb == "click" for c in gate.assess.await_args_list)
    click = next(t for t in timings if "[point 1]" in t.command)
    assert click.command == "click 123 45  [point 1]"
    assert click.extra["bound_seq"] == 1 and click.extra["verdict"] == "allow"


@pytest.mark.parametrize(
    "fault",
    [
        "deny",
        "remote",
        "empty",
        "expire",
        "reverse",
        "rollback",
        "new",
        "display",
        "jpeg",
        "intervene",
        "stop",
        "interrupt",
    ],
)
def test_bound_click_veto_before_first_event(fault):
    accepted, events, *_ = exercise(fault)
    assert accepted == [False] and not events


@pytest.mark.parametrize("fault", ["expire", "new", "intervene", "stop", "interrupt"])
def test_bound_click_confirmation_is_not_a_fresh_observation(fault):
    accepted, events, _, gate, _ = exercise(fault, stage="confirm")
    gate.confirm.assert_awaited_once()
    assert accepted == [False] and not events


def test_stale_bound_click_cannot_fall_through_to_a_queued_action():
    accepted, events, *_ = exercise("new", stage="before", following="click 2 3\n")
    assert accepted == [False] and not events


@pytest.mark.parametrize("fault", ["expire", "new", "intervene", "stop", "interrupt"])
def test_bound_click_hover_wait_rechecks_each_press(fault):
    accepted, events, *_ = exercise(fault, stage="hover")
    assert accepted == [False] and events == ["mouse_move"]


@pytest.mark.parametrize("fault", ["expire", "new", "intervene", "stop"])
def test_bound_click_always_releases_after_down(fault):
    _, events, _, _, executor = exercise(fault, stage="down")
    assert events.count("mouse_down") == events.count("mouse_up") == 1
    assert executor.held.button is None


def test_bound_click_single_use_and_new_frame_before_dispatch():
    accepted, events, *_ = exercise(replay=True)
    assert accepted == [True, False] and events.count("mouse_down") == 1
    accepted, events, *_ = exercise("new", stage="before")
    assert accepted == [False] and not events


def test_bound_click_rejects_bad_coordinates_and_mutable_origin():
    frame = FrameRing().push(make_frame())
    for x, y in ((True, 1), (2.0, 1), (-1, 2), (400, 1), (2, 300), ("2", 9)):
        with pytest.raises(ValueError):
            BoundClick(frame, x, y)
    proposal = BoundClick(frame, 2, 3)
    with pytest.raises(FrozenInstanceError):
        proposal.x = 4
    assert proposal.current(frame, 1.1)
    frame.t = 1.01
    assert not proposal.current(frame, 1.1)
