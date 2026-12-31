"""Real Brain dispatch with a local, in-memory input sink and scripted frames."""

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from freefall.act.events import OSEvent
from freefall.act.executor import ExecResult
from freefall.brain.loop import NO_ACKNOWLEDGEMENT
from freefall.decide.fake import FakeDecider
from freefall.point import PointResult
from freefall.point.bound import BoundClick, BoundEnter, BoundType
from freefall.safety.gate import Verdict

from test_brain import make


class Pointer:
    name = "local-test"

    def __init__(self, offer):
        self.offer = offer
        self.accepted = []

    async def point(self, instruction, *, frames, dispatch, **kwargs):
        ok = await dispatch(self.offer(frames.newest()))
        self.accepted.append(ok)
        return PointResult("pressed" if ok else "stopped")


def setup_brain(offer, *, done=0.95, turns=2):
    first = 'point "choose"\n' if offer else "click 10 10\n"
    brain, _, backend, decider = make(
        [first, "click 20 20\n"],
        decider=FakeDecider({"risk": 0, "step_done": done}),
        dry_run=False,
        replan_check=False,
        app_response_timeout_s=0.02,
        max_turns=turns,
    )
    brain.executor.live = brain.gate.live = True
    if offer:
        brain.pointer = Pointer(offer)
    brain._watch_app_response = AsyncMock(wraps=brain._watch_app_response)
    post = backend.post

    def emit(event):
        post(event)
        if event.kind == "mouse_up":
            asyncio.get_running_loop().call_soon(push_frame, brain)

    backend.post = emit
    return brain, backend, decider


def push_frame(brain):
    brain.ring.push(replace(brain.ring.newest(), jpeg=b"changed", t=brain.clock.now()))


@pytest.mark.parametrize("offer", [None, lambda f: "click 10 10", lambda f: BoundClick(f, 10, 10)])
def test_direct_and_nested_actions_each_observe_once_and_check_done(offer):
    brain, backend, decider = setup_brain(offer)
    result = asyncio.run(brain.run("choose"))
    assert [e.kind for e in backend.posted] == ["mouse_move", "mouse_down", "mouse_up"]
    assert result.status == "done" and result.verified_p == 0.95
    assert sum("step_done" in c["questions"] for c in decider.calls) == 1
    action = next(t for t in result.timings if t.command.startswith("click "))
    brain._watch_app_response.assert_awaited_once_with(action, None)
    assert action.extra["app_frame_seq"] == 2 and action.app_response_t > action.dispatched_t
    assert not brain._watchers


def test_visible_change_does_not_prove_completion():
    brain, backend, decider = setup_brain(lambda f: "click 10 10", done=0)
    result = asyncio.run(brain.run("choose"))
    assert any("step_done" in c["questions"] for c in decider.calls)
    assert sum(e.kind == "mouse_down" for e in backend.posted) == 2
    assert result.status != "done"


@pytest.mark.parametrize("kind", ["deny", "empty"])
def test_rejection_or_no_op_never_starts_response_clock(kind):
    brain, backend, _ = setup_brain(None, turns=1)
    if kind == "deny":
        brain.gate.assess = AsyncMock(return_value=Verdict("deny", "test"))
    else:
        brain.executor.execute = AsyncMock(side_effect=lambda cmd, frame: ExecResult(cmd))
    asyncio.run(brain.run("choose"))
    assert not backend.posted and not brain._turn_mutated
    brain._watch_app_response.assert_not_called()


@pytest.mark.parametrize("cause", ["held", "backend_limit", "guard_stop"])
def test_zero_local_posts_before_final_guard_restore_only_the_unsent_text(cause):
    brain, backend, _ = setup_brain(lambda f: BoundType(f, "42"), turns=1)
    brain.gate.typed_line = "prior"
    send = brain.executor.execute

    async def execute(*args, **kwargs):
        if cause == "held":
            brain.executor.held.keys.append("shift")
        elif cause == "backend_limit":
            backend.max_type_chars = 1
        else:
            brain.killswitch.trigger("stopped before local send")
            kwargs["before_edit"] = lambda: True
        return await send(*args, **kwargs)

    brain.executor.execute = execute
    asyncio.run(brain.run("choose"))
    assert brain.pointer.accepted == [False]
    assert not [e for e in backend.posted if e.kind == "unicode"]
    assert brain.gate.typed_line == "prior" and not brain.gate.typed_in_task


@pytest.mark.parametrize("early", [False, True])
def test_client_capture_clock_filters_old_pixels_even_if_ack_arrives_late(early):
    brain, _, _ = setup_brain(lambda f: "click 10 10")
    local = brain.executor

    def screen(captured):
        brain.ring.push(replace(brain.ring.newest(), t=brain.clock.now(), changed=True, meta={"captured": captured}))

    class Sink:
        held = local.held
        release_all = local.release_all

        async def execute(self, cmd, frame):
            if early:
                screen(51)
            sent = brain.clock.now()
            asyncio.get_running_loop().call_soon(screen, 48)
            if not early:
                asyncio.get_running_loop().call_soon(screen, 52)
            return ExecResult(cmd, posted_t=sent, posted_client_t=50)

    brain.executor = Sink()
    result = asyncio.run(brain.run("choose"))
    action = result.timings[0]
    assert action.extra["app_frame_seq"] == (2 if early else 3)
    assert action.app_response_t >= action.dispatched_t
    assert ("app_frame_before_ack_ms" in action.extra) == early


def test_acknowledged_remote_action_needs_no_local_os_events():
    brain, backend, _ = setup_brain(lambda f: "click 10 10")
    local = brain.executor

    class Sink:
        held = local.held
        release_all = local.release_all

        async def execute(self, cmd, frame):
            asyncio.get_running_loop().call_soon(push_frame, brain)
            return ExecResult(cmd, posted_t=brain.clock.now())

    brain.executor = Sink()
    result = asyncio.run(brain.run("choose"))
    assert result.status == "done" and not backend.posted
    brain._watch_app_response.assert_awaited_once()
    assert result.timings[0].extra["app_frame_seq"] == 2


def test_long_point_does_not_retain_completed_watchers():
    brain, _, _ = setup_brain(lambda f: None, turns=1)
    active = []

    async def clicks(instruction, *, frames, dispatch, **kwargs):
        for x in range(10, 18):
            assert await dispatch(f"click {x} 10")
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            active.append(len(brain._watchers))
        return PointResult("pressed")

    brain.pointer.point = clicks
    asyncio.run(brain.run("choose"))
    assert brain._watch_app_response.await_count == 8
    assert len(active) == 8 and max(active) <= 1


@pytest.mark.parametrize("offer", [lambda f: BoundType(f, "42"), BoundEnter])
@pytest.mark.parametrize("old", [("", False, False), ("earlier", False, True), ("earlier", True, True)])
@pytest.mark.parametrize("fault", ["replace", "stop", "at_executor"])
def test_no_input_after_confirmation_restores_prior_gate_state(offer, old, fault):
    brain, backend, _ = setup_brain(offer, turns=1)
    gate = brain.gate
    gate.typed_line, gate.typed_overflow, gate.typed_in_task = old
    gate.assess = AsyncMock(side_effect=lambda *a, **kw: Verdict("confirm", "test"))

    async def confirm(cmd, verdict):
        if fault == "replace":
            push_frame(brain)
        elif fault == "stop":
            brain.killswitch.trigger("stop during confirmation")
        return True

    gate.confirm = AsyncMock(side_effect=confirm)
    if fault == "at_executor":
        send = brain.executor.execute

        async def execute(*args, **kwargs):
            push_frame(brain)
            return await send(*args, **kwargs)

        brain.executor.execute = execute
    asyncio.run(brain.run("choose"))
    gate.confirm.assert_awaited_once()
    assert not backend.posted and brain.pointer.accepted == [False]
    assert (gate.typed_line, gate.typed_overflow, gate.typed_in_task) == old
    brain._watch_app_response.assert_not_called()


@pytest.mark.parametrize("fault", ["partial", "unknown", "raised"])
def test_partial_or_uncertain_delivery_does_not_erase_safety_history(monkeypatch, fault):
    brain, backend, _ = setup_brain(lambda f: BoundType(f, "42"), turns=1)
    brain.gate.typed_line = "prior"
    if fault == "partial":
        monkeypatch.setattr(
            "freefall.act.executor.plan_events",
            lambda *args: [OSEvent("unicode", text="4"), OSEvent("unicode", text="2")],
        )
        post = backend.post

        def emit(event):
            post(event)
            push_frame(brain)

        backend.post = emit
    elif fault == "unknown":
        brain.executor.execute = AsyncMock(side_effect=lambda cmd, *a, **kw: ExecResult(cmd, error=NO_ACKNOWLEDGEMENT))
    else:
        brain.executor.execute = AsyncMock(side_effect=TimeoutError("uncertain delivery"))
    result = asyncio.run(brain.run("choose"))
    assert brain.gate.typed_line == "prior42" and brain.gate.typed_in_task
    assert [e.text for e in backend.posted] == (["4"] if fault == "partial" else [])
    assert result.status != "done"
    brain._watch_app_response.assert_not_called()
