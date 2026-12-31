"""Frame-bound editing through the product gate. No host input or capture."""

import asyncio
from dataclasses import FrozenInstanceError, replace
from unittest.mock import AsyncMock

import pytest

from freefall.act.events import OSEvent
from freefall.act.executor import ExecResult, Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.commands import parse_line
from freefall.decide.local import LocalDecider
from freefall.point import PointResult
from freefall.point.bound import BoundClick, BoundEnter, BoundType
from freefall.providers.fake import FakeProvider
from freefall.safety.gate import SafetyGate, Verdict
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame


def frame():
    return Frame(b"original", 400, 300, 1.0, display=DisplayGeometry(1, 0, 0, 400, 300, scale=1))


@pytest.mark.parametrize("text", ["0", "0.1", "12345678901.12345", "=SUM(A1:A2)", "=SUM(ZZ1000:ZZ9999)"])
def test_bound_field_accepts_only_one_value(text):
    f = FrameRing().push(frame())
    proposal = BoundType(f, text)
    assert proposal.current(f, 1.150) and not proposal.current(f, 1.151)
    assert not proposal.current(replace(f), 1.01)
    with pytest.raises(FrozenInstanceError):
        proposal.text = "0"


@pytest.mark.parametrize(
    "text",
    [
        None,
        45,
        "",
        "00",
        "1.",
        "-1",
        "+2",
        "123456789012",
        "1.123456",
        "1e9",
        "7３",
        "1\n",
        '1"\npress enter',
        "=SUM(A1:B2)",
        "=SUM(A1:A0)",
        "=SUM(A1:A１)",
        "=sum(A1:A2)",
        "=HYPERLINK(1)",
    ],
)
def test_unsafe_value_rejected_at_construction(text):
    with pytest.raises(ValueError):
        BoundType(FrameRing().push(frame()), text)


def exercise(kinds, *, fault="", replay=False, text="42.5"):
    clock, stop = SessionClock(), KillSwitch()
    now, users = [1.01], [0]
    clock.now = lambda: now[0]
    ring = FrameRing()
    ring.push(frame())
    backend = DryRunBackend()
    executor = Executor(backend, clock, stop, live=True)
    executor.user_event_count = lambda: users[0]
    decider = LocalDecider()
    gate = SafetyGate(decider, live=True)
    accepted = []

    class LocalPointer:
        name = "local-test"

        async def point(self, instruction, *, frames, dispatch, **kwargs):
            for kind in kinds:
                f = frames.newest()
                if kind == "click":
                    offer = BoundClick(f, 11, 22)
                elif kind == "type":
                    offer = BoundType(f, text)
                else:
                    offer = BoundEnter(f)
                accepted.append(await dispatch(offer))
                if replay:
                    accepted.append(await dispatch(offer))
                frames.push(replace(f, t=now[0]))
            return PointResult("pressed" if all(accepted) else "stopped")

    brain = Brain(
        provider=FakeProvider(script='point "Fill in the quantity"\n'),
        decider=decider,
        ring=ring,
        executor=executor,
        gate=gate,
        clock=clock,
        killswitch=stop,
        config=BrainConfig(max_turns=1, app_response_timeout_s=0.01, replan_check=False),
        printer=lambda m: None,
        pointer=LocalPointer(),
    )
    assess = gate.assess

    async def check(cmd, *args, **kwargs):
        verdict = await assess(cmd, *args, **kwargs)
        if fault == "deny":
            return Verdict("deny", "test")
        if fault == "user":
            users[0] += 1
        if fault == "expire":
            now[0] = 1.151
            ring.newest().meta["verified_t"] = now[0]
        if fault == "new":
            ring.push(replace(ring.newest()))
        return verdict

    gate.assess = AsyncMock(side_effect=check)

    async def confirm(cmd, verdict):
        if fault == "confirm_expired":
            now[0] += 0.2
        return (
            cmd.verb == "press"
            and cmd.args["keys"] == ["return"]
            and verdict.reason == "the focused element is unknown"
        )

    if fault != "unapproved":
        gate.confirm = AsyncMock(side_effect=confirm)
    post = backend.post

    def emit(event):
        post(event)
        if fault == "stop_down" and event.kind == "key_down":
            stop.trigger("stop after down")
        if fault == "new_down" and event.kind == "key_down":
            ring.push(replace(ring.newest()))
        if fault == "user_post" and event.kind == "unicode":
            users[0] += 1
        if fault == "new_post" and event.kind == "unicode":
            ring.push(replace(ring.newest()))

    backend.post = emit
    if fault == "empty":
        executor.execute = AsyncMock(side_effect=lambda cmd, *args, **kwargs: ExecResult(cmd))
    if fault == "secure":
        executor.execute = AsyncMock(side_effect=lambda cmd, *args, **kwargs: ExecResult(cmd, error="secure_field"))
    result = asyncio.run(brain.run("Fill in the quantity"))
    timings = [t.extra for t in result.timings if "[point " in t.command]
    events = [(e.kind, e.key or e.text) for e in backend.posted]
    return accepted, events, timings, gate, executor


@pytest.mark.parametrize("text", ["0.25", "=SUM(AB10:AB15)"])
def test_separate_click_type_and_return_each_check_their_own_frame(text):
    accepted, events, timings, gate, _ = exercise(["click", "type", "enter"], text=text)
    assert accepted == [True] * 3
    assert events[3:] == [("unicode", text), ("key_down", "return"), ("key_up", "return")]
    assert [call.args[0].verb for call in gate.assess.await_args_list] == ["click", "type", "press"]
    gate.confirm.assert_awaited_once()
    assert [t["bound_kind"] for t in timings] == ["click", "type", "enter"]
    assert [t["bound_seq"] for t in timings] == [1, 2, 3]
    assert [t["bound_capture_t"] for t in timings] == [1.0, 1.01, 1.01]
    assert all(t["verdict"] == "allow" and t["bound_pressed"] is True for t in timings)


@pytest.mark.parametrize("kind", ["type", "enter"])
@pytest.mark.parametrize("fault", ["deny", "expire", "new", "user", "empty"])
def test_bound_edit_failure_stops_queued_action(kind, fault):
    accepted, events, timings, *_ = exercise([kind, "enter"], fault=fault)
    assert accepted == [False, False] and not events
    assert timings[0]["bound_pressed"] is False


@pytest.mark.parametrize("fault", ["unapproved", "confirm_expired"])
def test_return_needs_a_current_confirmation(fault):
    accepted, events, *_ = exercise(["enter"], fault=fault)
    assert accepted == [False] and not events


@pytest.mark.parametrize("kind", ["type", "enter"])
def test_bound_edit_cannot_be_replayed(kind):
    accepted, events, *_ = exercise([kind], replay=True)
    assert accepted == [True, False] and len(events) == (1 if kind == "type" else 2)


@pytest.mark.parametrize("fault", ["stop_down", "new_down"])
def test_release_survives_invalidation(fault):
    _, events, timings, _, executor = exercise(["enter"], fault=fault)
    assert events == [("key_down", "return"), ("key_up", "return")]
    assert timings[0]["bound_pressed"] is True and not executor.held.keys


def test_intervention_after_type_never_commits():
    accepted, events, timings, *_ = exercise(["type", "enter"], fault="user_post")
    assert accepted == [False, False] and events == [("unicode", "42.5")]
    assert timings[0]["bound_pressed"] is True and timings[0]["error"]


def test_each_text_event_needs_current_pixels(monkeypatch):
    def chunks(cmd, mapping, held):
        assert cmd.verb == "type"
        return [OSEvent("unicode", text="42"), OSEvent("unicode", text=".5")]

    monkeypatch.setattr("freefall.act.executor.plan_events", chunks)
    accepted, events, timings, *_ = exercise(["type", "enter"], fault="new_post")
    assert accepted == [False, False] and events == [("unicode", "42")]
    assert timings[0]["bound_pressed"] is False and timings[0]["error"]


def test_edit_has_no_unbound_retry():
    accepted, events, _, gate, executor = exercise(["type"], fault="secure")
    assert accepted == [False] and not events
    executor.execute.assert_awaited_once()
    gate.confirm.assert_not_awaited()


@pytest.mark.parametrize("line", ['type "hello"', 'type "=SUM(A2:B3)"', "press tab", "press shift+return", "click 1 2"])
def test_executor_rejects_non_field_commands_in_guarded_edit(line):
    backend = DryRunBackend()
    executor = Executor(backend, SessionClock(), live=True)
    cmd = parse_line(line, width=400, height=300)
    result = asyncio.run(executor.execute(cmd, frame(), before_edit=lambda: True))
    assert result.error and not result.events and not backend.posted


def test_lost_acknowledgement_does_not_strand_return():
    backend = DryRunBackend()
    post = backend.post

    def send(event):
        post(event)
        if event.kind == "key_down":
            raise TimeoutError("lost acknowledgement")

    backend.post = send
    executor = Executor(backend, SessionClock(), live=True)
    cmd = parse_line("press enter", width=400, height=300)
    with pytest.raises(TimeoutError):
        asyncio.run(executor.execute(cmd, frame(), before_edit=lambda: True))
    assert [e.kind for e in backend.posted] == ["key_down", "key_up"]
    assert not executor.held.keys
