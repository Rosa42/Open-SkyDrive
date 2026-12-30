"""Final dispatch checks. No model, game, or foreground input."""

from contextlib import nullcontext
from io import StringIO
import json
import sys
from types import SimpleNamespace

import pytest

import run_local
from action_trace import Transport, verify
from speech_context import SpeechContext

if __package__:
    from .test_action_trace import _allocation
else:
    from test_action_trace import _allocation


class Audio:
    def __init__(self, *batches):
        self.batches = list(batches)

    def poll(self):
        return self.batches.pop(0)


def candidate():
    session = SimpleNamespace(frame=SimpleNamespace(ms=3500), _outline=(3400, None, None, 200))
    return SimpleNamespace(
        slots=SimpleNamespace(session=session),
        latest=dict(ms=3600, expires_ms=3800, epoch=1, seq=100),
        speech=SimpleNamespace(ready=True, revision=5),
    )


@pytest.mark.parametrize("source", ["field", "completed_form", "allocation", "edit"])
def test_late_speech_is_delivered_in_order_once_on_next_tick(source):
    onset = dict(kind="onset", utterance_id=3, revision=1, end_ms=3620)
    final = dict(kind="final", utterance_id=3, revision=2, end_ms=3630, text="cancel")
    guard = run_local.DispatchGuard(Audio([], [onset], [final], []), enabled=True)
    trace = []

    def log(**row):
        trace.append(row)

    assert not guard.events(log)
    with pytest.raises(ValueError, match="speech_changed"):
        guard.check(candidate(), dict(op="click", source=source))
    assert not trace
    voice = SpeechContext()
    voice.update(guard.events(log))
    assert voice.revision == 2 and voice.current.text == "cancel"
    assert not guard.events(log)
    assert trace == [dict(event="speech", events=[onset, final])]


@pytest.mark.parametrize("kind", ["gap", "partial", "final", "error"])
def test_terminal_events_are_not_swallowed_if_no_frame_follows(kind):
    batch = [dict(kind=kind)]
    guard = run_local.DispatchGuard(Audio(batch), enabled=True)
    with pytest.raises(ValueError, match="speech_changed"):
        guard.check(candidate(), dict(op="drag", source="edit"))
    seen = []

    def log(**row):
        seen.append(row)

    if kind == "error":
        with pytest.raises(RuntimeError, match="audio failure"):
            guard.events(log, final=True)
    else:
        assert guard.events(log, final=True) == batch
    assert not guard.events(log, final=True)
    assert seen == [dict(event="speech", events=batch)]


@pytest.mark.parametrize(
    "enabled,op,source",
    [
        (False, "click", "edit"),
        (False, "click", "allocation"),
        (True, "click", "symbol"),
        (True, "release", "cue"),
        (True, "release", "edit"),
    ],
)
def test_unrelated_dispatch_and_release_do_not_poll(monkeypatch, enabled, op, source):
    at = 4000 if op == "release" else 3750
    monkeypatch.setattr(run_local, "now", lambda: at)
    guard = run_local.DispatchGuard(Audio(), enabled=enabled)
    assert guard.check(candidate(), dict(op=op, source=source)) == at


@pytest.mark.parametrize("enabled", [False, True])
def test_ordinary_shortcut_can_be_vetoed_by_late_audio_without_recovery(monkeypatch, enabled):
    monkeypatch.setattr(run_local, "now", lambda: 3750)
    gap = dict(kind="gap", end_ms=3730)
    guard = run_local.DispatchGuard(Audio([gap], [], []), enabled=enabled)
    command = dict(op="press", source="cue")
    with pytest.raises(ValueError, match="speech_changed"):
        guard.check(candidate(), command)
    delivered = []
    assert guard.events(lambda **row: delivered.append(row)) == [gap]
    assert not guard.events(lambda **row: delivered.append(row))
    assert delivered == [dict(event="speech", events=[gap])]
    assert run_local.DispatchGuard(None, enabled=enabled).check(candidate(), command) == 3750


def test_check_uses_clock_after_poll(monkeypatch):
    clock = [3700]
    monkeypatch.setattr(run_local, "now", lambda: clock[0])

    def poll():
        clock[0] = 3801
        return []

    guard = run_local.DispatchGuard(SimpleNamespace(poll=poll), enabled=True)
    with pytest.raises(ValueError, match="expired"):
        guard.check(candidate(), dict(op="type", source="field"))


def test_late_assignment_denial_is_a_valid_transport_receipt(monkeypatch):
    c = candidate()
    grant, cmd = _allocation("assign")
    c.proposed = dict(grant=grant)
    transport = Transport()
    proof = transport.propose(c, cmd)
    gate = run_local.DispatchGuard(None, enabled=True)
    monkeypatch.setattr(run_local, "now", lambda: 3700)
    assert gate.check(c, cmd) == 3700
    monkeypatch.setattr(run_local, "now", lambda: 3700.01)
    with pytest.raises(ValueError, match="slot_expired") as exc:
        gate.check(c, cmd)
    transport.receipt(c, cmd["op"], False)
    receipt = {k: proof[k] for k in ("proposal_id", "decision_id", "command_sha256")}
    events = [
        dict(event="start"),
        grant,
        dict(event="proposed", seq=100, command=cmd, **proof),
        dict(event="denied", seq=100, op="click", pointer_calls=[], reason=str(exc.value), **receipt),
    ]
    assert not verify(events, require_allocation_scope=True)["sent"]


def test_slot_frame_and_outline_cannot_outlive_their_own_budget(monkeypatch):
    monkeypatch.setattr(run_local, "now", lambda: 3700)
    guard = run_local.DispatchGuard(None, enabled=True)
    c = candidate()
    cmd = dict(op="click", source="allocation", role="assign")
    c.slots.session._outline = (2400, None, None, 200)
    with pytest.raises(ValueError, match="slot_expired"):
        guard.check(c, cmd)
    c.slots.session._outline = None
    assert guard.check(c, cmd) == 3700
    c.slots.session.frame.ms = 2400
    with pytest.raises(ValueError, match="slot_expired"):
        guard.check(c, cmd)


def test_driver_vetoes_before_first_input_then_delivers_pending_once(monkeypatch):
    """Run the driver's loop against two in-memory frames and a transport double."""
    from unittest.mock import MagicMock

    log = StringIO()
    folder = MagicMock()
    folder.__truediv__.return_value.open.return_value = nullcontext(log)
    frames = iter((object(), object(), None))
    host = MagicMock(finished=False, intermission=False)
    host.prepare.return_value = "Arrange the resources"
    host.grab_image.side_effect = frames
    monkeypatch.setattr(run_local, "ArenaHost", lambda **kwargs: nullcontext(host))
    monkeypatch.setattr(run_local, "now", lambda: 3650)
    onset = dict(kind="onset", utterance_id=3, revision=1, end_ms=3620)
    final = dict(kind="final", utterance_id=3, revision=2, end_ms=3630, text="cancel")
    audio = Audio([], [onset], [final])
    audio.packets = audio.active_packets = 0
    monkeypatch.setitem(sys.modules, "arena_audio", SimpleNamespace(ArenaAudio=lambda *a, **kw: nullcontext(audio)))
    monkeypatch.setitem(sys.modules, "local_planner", SimpleNamespace(LocalPlanner=object))
    grant, command = _allocation("assign")
    c = candidate()
    c.proposed = dict(grant=grant)
    c.follow = c.sounds = c.compare_sample = None
    c.latest.update(reset=None, phase="quiet", objects=[])
    c.prepare = c.close = lambda: None
    batches, receipts = [], []

    def controller(*args, log, **kwargs):
        def tick(image, ms, events):
            batches.append(events)
            if len(batches) == 1:
                log(**grant)
                return command
            c.latest["seq"] += 1
            return None

        c.tick = tick
        c.receipt = lambda cmd, sent: receipts.append((cmd, sent))
        return c

    monkeypatch.setattr(run_local, "Controller", controller)
    args = SimpleNamespace(
        run_id="run",
        chrome=None,
        silent=False,
        render=None,
        seconds=1,
        snapshots=False,
        interval=1,
        prepare_decisions=True,
        manifest_sha256="mock",
    )
    models = dict(speech=None, captioner=None, ocr=None, decider=None)
    summary = run_local.run(args, "fixture", folder, models)
    assert summary["status"] == "ended" and summary["dispatched"] == 0
    assert receipts == [(command, False)] and batches == [[], [onset, final]]
    host.click.assert_not_called()
    rows = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [r["reason"] for r in rows if r["event"] == "denied"] == ["speech_changed"]
    assert [r["events"] for r in rows if r["event"] == "speech"] == [[onset, final]]
    assert not verify(rows, require_allocation_scope=True)["sent"]
