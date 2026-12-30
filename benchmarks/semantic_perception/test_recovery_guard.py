"""Explicit, opt-in observation recovery, before any attempt is dispatched."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

import agent
import run_local


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("event", ["onset", "partial", "final", "gap", "error"])
def test_recovery_polls_for_a_late_veto_even_without_preparation(monkeypatch, event, enabled):
    monkeypatch.setattr(run_local, "now", lambda: 120)
    change = dict(kind=event)
    guard = run_local.DispatchGuard(SimpleNamespace(poll=lambda: [change]), enabled=enabled)
    with pytest.raises(ValueError, match="speech_changed"):
        guard.check(SimpleNamespace(latest={"expires_ms": 150}), dict(source="cue", op="press", cue_recovery=True))
    log = []
    if event == "error":
        with pytest.raises(RuntimeError, match="audio failure"):
            guard.events(lambda **row: log.append(row), final=True)
    else:
        assert guard.events(lambda **row: log.append(row), final=True) == [change]
    assert not guard.events(lambda **row: log.append(row), final=True)
    assert len(log) == 1


def test_missing_audio_cannot_authorize_resumption(monkeypatch):
    monkeypatch.setattr(run_local, "now", lambda: 120)
    guard = run_local.DispatchGuard(None, enabled=True)
    with pytest.raises(ValueError, match="no_live_audio"):
        guard.check(SimpleNamespace(latest={"expires_ms": 150}), dict(source="cue", op="press", cue_recovery=True))


def test_final_clock_read_after_poll(monkeypatch):
    calls = []
    monkeypatch.setattr(run_local, "now", lambda: 160 if calls else 120)
    guard = run_local.DispatchGuard(SimpleNamespace(poll=lambda: calls.append(1) or []), enabled=False)
    with pytest.raises(ValueError, match="expired"):
        guard.check(SimpleNamespace(latest={"expires_ms": 150}), dict(source="cue", op="press", cue_recovery=True))
    assert calls == [1]


@pytest.mark.parametrize("enabled,accepted", [(False, True), (True, False), (True, True)])
def test_only_fresh_direct_delivery_can_advance_second_observation(enabled, accepted):
    queued = []
    submitted = []
    sample = SimpleNamespace(ms=1000, seq=10, image=object())
    fresh = SimpleNamespace(ms=1150, seq=12, image=object())
    complete = Future()
    complete.set_result([])
    obj = object.__new__(agent.Controller)
    obj.reader = agent.Reader(object())
    obj.readers = {"text": obj.reader.read}
    obj.workers = SimpleNamespace(submit=lambda fn, pic: queued.append((fn.__self__, pic)))
    obj.jobs = {"text": (complete, sample)}
    obj.deadlines = {"text": 1420}
    obj.slots = obj.fields = obj.signal_actions = obj.gesture = obj.label_proof = obj.edits = None
    obj.log = lambda **row: None
    obj.readback_scans = 0
    obj.speech = object()
    obj.recover_observations = enabled
    obj.stream = SimpleNamespace(annotate=lambda *a, **kw: 0, sample=lambda _: fresh, accepted_text=lambda s: ())
    obj.associations = SimpleNamespace(
        submit_fresh=lambda *args: submitted.append(args) or accepted, begin_fresh=lambda *args: True
    )
    image = object()
    state = {"ms": 1150, "seq": 12}
    obj._read(image, state)
    assert bool(submitted) == enabled
    if submitted:
        assert submitted[0][:5] == (image, state, obj.speech, sample, obj.stream.accepted_text)
    if enabled and accepted:
        assert len(queued) == 1
        reader, frame = queued[0]
        assert reader is not obj.reader and reader.engine is obj.reader.engine and frame is fresh.image
        assert obj.deadlines["text"] == 1570
    else:
        assert not queued and obj.deadlines["text"] == 1420


def recovery_record():
    from action_trace import Transport

    grant = dict(
        decision_id=1,
        decision_event="cue_choice",
        event="cue_choice",
        selection="0",
        review=False,
        route="zeroshot",
        confidence=0.99,
        menu={"0": "Confirm", "wait": "Wait"},
        scope=((("Scan when available", "s", "Scan", ""),), "Ari, keep scanning.", ("surface", 2), 3, 4, 9, 10),
        cue_recovery=True,
        speculative=False,
    )
    command = dict(source="cue", value="s", op="press", cue_recovery=True, evidence=9)
    speech = SimpleNamespace(revision=3, ready=True, current=SimpleNamespace(id=4, text="Ari, keep scanning."))
    state = dict(seq=14, epoch=2, stream="surface", ms=1200, expires_ms=1350)
    ctl = SimpleNamespace(proposed=dict(grant=grant), latest=state, speech=speech, cue_recovery_enabled=True)
    proof = Transport().propose(ctl, command)
    proposal = dict(command=command, event="proposed", seq=14, **proof)
    receipt = dict(event="sent", op="press", dispatch_ms=1250, seq=14, **proof)
    return ctl, [
        dict(event="start"),
        dict(event="speech", events=[{"kind": "gap"}]),
        dict(event="speech", events=[dict(kind="final", text="Ari, keep scanning.", utterance_id=4)]),
        grant,
        proposal,
        receipt,
    ]


def test_recovery_replay_bound_to_the_fresh_decision_and_utterance():
    from action_trace import verify

    _, events = recovery_record()
    verify(events)
    for i in [1, 2]:
        with pytest.raises(ValueError, match="recovery"):
            verify(events[:i] + events[i + 1 :])
    events[4]["revision"] += 1
    with pytest.raises(ValueError, match="recovery"):
        verify(events)


def test_recovery_cannot_be_downgraded_repeated_or_moved():
    from action_trace import Transport, verify

    ctl, events = recovery_record()
    cmd = events[-2]["command"]
    with pytest.raises(ValueError, match="recovery"):
        Transport().propose(ctl, {k: v for k, v in cmd.items() if k != "cue_recovery"})
    with pytest.raises(ValueError, match="recovery"):
        Transport().propose(ctl, dict(cmd, evidence=88))
    again = [dict(e, proposal_id=2, seq=15) for e in events[-2:]]
    with pytest.raises(ValueError, match="recovery"):
        verify(events + again)
    ctl.latest["stream"] = "other"
    with pytest.raises(ValueError, match="recovery"):
        Transport().propose(ctl, cmd)


@pytest.mark.parametrize("order", [(0, 3, 1, 2, 4, 5), (0, 1, 3, 2, 4, 5), (0, 1, 2, 3, 2, 4, 5)])
def test_replay_requires_decision_after_latest_final(order):
    from action_trace import verify

    _, events = recovery_record()
    with pytest.raises(ValueError, match="recovery"):
        verify([events[i] for i in order])


@pytest.mark.parametrize("kind", ["gap", "error", "onset", "partial", "final"])
def test_no_recovery_receipt_after_withdrawal(kind):
    from action_trace import verify

    _, events = recovery_record()
    changed = dict(event="speech", events=[dict(kind=kind, text="Ari, keep scanning.", utterance_id=4)])
    events.insert(-1, changed)
    with pytest.raises(ValueError, match="recovery"):
        verify(events)
    events[-1] = dict(events[-1], event="denied", reason="speech_changed")
    verify(events)
