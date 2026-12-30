"""A microphone gap cannot authorize another delivery of a repeating visual action."""

import json
from types import SimpleNamespace

import pytest

if __package__:
    from . import agent
    from .action_trace import Transport, verify
    from .speech_context import SpeechContext
    from .test_visual_bindings import frame, object_row, state
else:
    import agent
    from action_trace import Transport, verify
    from speech_context import SpeechContext
    from test_visual_bindings import frame, object_row, state


def heard(text, uid=2, *, kind="final", end=650):
    return dict(kind=kind, revision=1, utterance_id=uid, t0_ms=end - 100, end_ms=end, text=text)


@pytest.fixture
def fresh(monkeypatch):
    calls = []

    def choose(prompt, menu):
        calls.append(prompt)
        return SimpleNamespace(choice="0", needs_review=False, route="zeroshot", confidence=0.94, latency_ms=1)

    c = agent.Controller("Ari uses Scan and Cancel.", None, SimpleNamespace(choose=choose), SpeechContext())
    c.trace = [dict(event="start")]
    c.log = lambda **data: c.trace.append(data)
    c.cue_recovery_enabled = True
    c.pointer = False
    c.bindings = [
        dict(key="s", visible="Scan", meaning="Scan whenever it lights up.", heard="", exclusions=[]),
        dict(key="x", visible="Cancel", meaning="Cancel immediately.", heard="Ari Cancel",
             exclusions=["don't cancel"]),
    ]
    c.reader = SimpleNamespace(cache=["old"])
    monkeypatch.setattr(c.visual_history, "update", lambda *args: None)
    monkeypatch.setattr(c.stream, "feed", lambda *args: packet)
    monkeypatch.setattr(agent, "now", lambda: packet["ms"])
    packet = captured = None

    def tick(i, *events, dark=False, identity=9, read=None, extra=(), change=False, projection=None, **kw):
        nonlocal packet, captured
        if read is not None or i <= 8 or i % 4 == 0:
            captured = i if read is None else read
        seq = captured
        row = object_row(identity=identity, text="Scan", stamp=seq * 100)
        row["evidence"]["text"]["seq"] = seq
        if projection == "moving_text":
            row["evidence"]["moving_text"] = dict(seq=seq, ms=seq * 100)
        elif projection:
            row[projection] = dict(seq=seq, ms=seq * 100)
        packet = state(i, row, *extra, expires_ms=i * 100 + 130, recent=[], **kw)
        packet.setdefault("reset", None)
        if events:
            c.trace.append(dict(event="speech", events=events))
        image = frame(caption="Scan", strength=0.3 if dark else 1)
        result = c.tick(255 - image if change else image, i * 100, events)
        for lane in ("cue", "cue_recovery"):
            if lane in c.jobs:
                c.jobs[lane][0].result(timeout=2)
        return result

    c.transport = Transport()
    yield c, tick, calls
    c.close()


@pytest.fixture
def lab(fresh):
    c, tick, calls = fresh
    assert not tick(1)
    command = tick(2)
    assert command["value"] == "s"
    deliver(c, command)
    assert not tick(3, dark=True)
    return c, tick, calls


def deliver(c, command, *, sent=True):
    proof = c.transport.propose(c, command)
    c.trace.append(dict(event="proposed", command=command, seq=c.latest["seq"], **proof))
    c.trace.append(dict(
        event="sent" if sent else "denied", op=command["op"], seq=c.latest["seq"],
        dispatch_ms=c.latest["ms"] + 1, reason="" if sent else "expired",
        **{k: proof[k] for k in ("proposal_id", "decision_id", "command_sha256")},
    ))
    c.transport.receipt(c, command["op"], sent)
    c.receipt(command, sent=sent)


def gap(tick):
    assert not tick(4, heard("", 1, kind="gap", end=350), dark=True)
    assert not tick(5, dark=True)
    assert not tick(6)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_first_unconsumed_choice_cannot_cross_a_gap_but_new_evidence_can(fresh, cached, enabled):
    c, tick, calls = fresh
    c.cue_recovery_enabled = enabled
    assert not tick(1) and len(calls) == 1 and not c.cycles
    if cached:
        c.receipt(tick(2), sent=False)
        assert c.responses and not c.issued and not c.cycles
    start = 3 if cached else 2
    assert not tick(start, heard("", 1, kind="gap", end=150), read=1)
    assert "cue" not in c.jobs and not c.responses and not c.proposed
    assert not tick(start + 1, read=1)
    assert not tick(start + 2, read=start)
    assert len(calls) == 1 and not c.issued
    assert not tick(start + 3, read=start + 1)
    assert len(calls) == 2
    command = tick(start + 4, read=start + 1)
    assert command["value"] == "s" and "cue_recovery" not in command
    deliver(c, command)
    assert verify(c.trace)["sent"] == {"first_use": 1}


def test_gap_during_ocr_waits_for_a_reader_idle_boundary_before_forcing_a_new_read(fresh):
    c, tick, calls = fresh
    assert not tick(1)
    c.jobs["text"] = object()
    assert not tick(2, heard("", 1, kind="gap", end=150))
    assert c.reader.cache == ["old"]
    assert not tick(3)
    c.jobs.pop("text")
    assert not tick(4)
    assert not c.reader.cache and "text" not in c.deadlines
    assert not tick(5, read=3) and len(calls) == 1
    assert not tick(6, read=5) and len(calls) == 2
    assert tick(7, read=5)["value"] == "s"


def test_gap_discards_pre_gap_voice_even_with_new_control_text(fresh):
    _, tick, calls = fresh
    assert not tick(1)
    assert not tick(2, heard("", 1, kind="gap", end=150))
    other = [object_row(130, 0, identity=17, text="Cancel", stamp=300)]
    assert not tick(3, heard("Ari cancel", end=250), extra=other)
    assert len(calls) == 1
    assert not tick(4, heard("Ari cancel", uid=3, end=390), extra=other)
    assert tick(5, extra=other)["value"] == "x"


@pytest.mark.parametrize("projection", ["moving_text", "text_projection", "text_rows"])
def test_recovery_accepts_only_direct_text(lab, projection):
    _, tick, calls = lab
    gap(tick)
    assert not tick(7, heard("Ari keep scanning"))
    assert not tick(8, projection=projection)
    assert not tick(9, projection=projection)
    assert len(calls) == 1


@pytest.mark.parametrize("projection", ["moving_text", "text_projection"])
def test_projection_arriving_during_decision_invalidates_the_choice(lab, projection):
    c, tick = waiting(lab)
    assert not tick(9, projection=projection)
    assert not tick(10) and not c.proposed and "cue_recovery" not in c.jobs


@pytest.mark.parametrize("request_text", ["Ari, keep scanning.", "Ari, don't cancel, continue scanning!"])
def test_new_instruction_rereads_decides_and_dispatches_once(lab, request_text):
    c, tick, calls = lab
    gap(tick)
    assert not tick(7, heard(request_text))
    assert not c.reader.cache and len(calls) == 1
    assert not tick(8, read=6)
    assert len(calls) == 1
    assert not tick(9, read=8)
    assert len(calls) == 2 and "scanning" in calls[-1]
    command = tick(10)
    assert command["value"] == "s" and command["cue_recovery"] is True
    assert c.proposed["grant"]["decision_id"] == 2
    c.receipt(command, sent=False)
    assert not tick(11) and not tick(12) and len(calls) == 2
    assert ("s", (1, 9)) in c.issued


@pytest.mark.parametrize("text", [
    "", "keep scanning", "Bo keep scanning", "Ari keep copying", "Ari don't keep scanning",
    "I heard Ari keep scanning", "Ari keep scanning?", "Ari keep scanning, wait", "Ari don't cancel",
    '"Ari keep scanning"', "Ari keep scanning then cancel", "Ari cancel, no, keep scanning",
])
def test_no_authority_from_unrelated_or_ambiguous_words(lab, text):
    _, tick, _ = lab
    gap(tick)
    assert not tick(7, heard(text))
    assert not tick(8) and not tick(9)


def test_restart_of_ocr_id_is_not_a_new_control(lab):
    _, tick, _ = lab
    gap(tick)
    assert not tick(7, identity=15)
    assert not tick(8, identity=15)


def test_rebinding_to_another_listener_requires_a_new_session(lab):
    c, tick, calls = lab
    gap(tick)
    c.bindings[1]["heard"] = "Bo Cancel"
    assert not tick(7, heard("Bo keep scanning"))
    assert not tick(8) and not tick(9)
    assert len(calls) == 1


def test_overlapping_voice_is_not_a_post_gap_instruction(lab):
    _, tick, _ = lab
    gap(tick)
    assert not tick(7, heard("Ari keep scanning", end=450))
    assert not tick(8) and not tick(9)


@pytest.mark.parametrize("choice,review", [("wait", False), ("0", True)])
def test_recovery_does_not_override_the_decider(lab, choice, review):
    c, tick, _ = lab
    gap(tick)
    c.decider.choose = lambda *_: SimpleNamespace(
        choice=choice, needs_review=review, route="zeroshot", confidence=0.90, latency_ms=3
    )
    assert not tick(7, heard("Ari keep scanning"))
    assert not tick(8) and not tick(9) and not tick(10)
    assert not c.proposed and "cue_recovery" not in c.jobs


def test_expiry_during_wait_vetoes_the_proposal(lab):
    c, tick, _ = lab
    gap(tick)
    assert not tick(7, heard("Ari keep scanning"))
    for i in range(8, 36):
        assert not tick(i, read=6)
    assert not tick(36, read=35) and not tick(37)
    assert not c.proposed and "cue_recovery" not in c.jobs


def waiting(lab):
    c, tick, calls = lab
    gap(tick)
    assert not tick(7, heard("Ari, keep scanning."))
    assert not tick(8)
    assert len(calls) == 2
    return c, tick


def test_sent_establishes_new_cycle_but_identical_frames_do_not_repeat(lab):
    c, tick = waiting(lab)
    command = tick(9)
    assert command["cue_recovery"] and command["value"] == "s"
    assert c.proposed["grant"]["scope"][-1] == 8 < c.latest["seq"]
    deliver(c, command)
    assert verify(json.loads(json.dumps(c.trace)))["sent"] == {"first_use": 2}
    assert c.cycles["s"].start == 9
    assert not tick(10) and not tick(11) and not tick(12, dark=True)
    assert not tick(13)
    normal = tick(14)
    assert normal["value"] == "s" and "cue_recovery" not in normal


def test_denied_needs_another_explicit_instruction_and_read(lab):
    c, tick = waiting(lab)
    deliver(c, tick(9), sent=False)
    assert not tick(10)
    assert not tick(11, heard("Ari keep scanning", uid=3, end=1060))
    assert not tick(12)
    command = tick(13)
    assert command["cue_recovery"]
    assert c.proposed["grant"]["decision_id"] == 3
    deliver(c, command)
    assert verify(json.loads(json.dumps(c.trace)))["sent"] == {"first_use": 2}


def test_cannot_credit_newer_ocr_to_an_existing_decision(lab):
    c, tick = waiting(lab)
    command = tick(9, read=9)
    assert c.proposed["grant"]["scope"][-1] == 8
    deliver(c, command)
    assert verify(c.trace)["sent"] == {"first_use": 2}


def test_audit_rejects_unjournaled_gap(lab):
    c, tick = waiting(lab)
    command = tick(9)
    deliver(c, command)
    without_gap = [r for r in c.trace if r["event"] != "speech" or r["events"][0]["kind"] != "gap"]
    with pytest.raises(ValueError, match="invalid_cue_recovery"):
        verify(without_gap)


def test_transport_rechecks_onset_after_proposal(lab):
    c, tick = waiting(lab)
    command = tick(9)
    c.speech.update([heard("", uid=3, kind="onset", end=899)])
    with pytest.raises(ValueError, match="invalid_cue_recovery"):
        c.transport.propose(c, command)


@pytest.mark.parametrize("kind", ["gap", "error", "onset", "partial", "final"])
def test_later_voice_revokes_a_completed_but_unconsumed_reply(lab, kind):
    c, tick = waiting(lab)
    assert not tick(9, heard("Ari" if kind == "partial" else "", 3, kind=kind, end=880))
    assert not tick(10) and not tick(11)
    assert "cue_recovery" not in c.jobs and not c.proposed


@pytest.mark.parametrize("fault", ["duplicate", "lost", "changed", "disabled", "stale", "changed_id"])
def test_recheck_after_worker_and_never_use_suspended_result(lab, fault, monkeypatch):
    c, tick = waiting(lab)
    kw = {}
    if fault == "duplicate":
        kw["extra"] = [object_row(130, 0, text="Scan", identity=14)]
    elif fault == "lost":
        kw["dark"] = True
    elif fault == "changed":
        kw["stream"] = "different"
    elif fault == "disabled":
        monkeypatch.setattr(c.shortcut_guard, "veto", lambda k: True)
    elif fault == "stale":
        monkeypatch.setattr(agent, "now", lambda: 1031)
    else:
        kw["identity"] = 47
    assert not tick(9, **kw)
    assert not tick(10) and not tick(11)


def test_addressed_interrupt_has_priority_while_recovering(lab):
    _, tick = waiting(lab)
    other = [object_row(130, 0, identity=17, text="Cancel", stamp=900)]
    assert not tick(9, heard("Ari, cancel", 3, end=890), extra=other)
    command = tick(10, extra=other)
    assert command["value"] == "x" and "cue_recovery" not in command


def test_never_assume_off_after_gap_when_control_stays_on(lab):
    _, tick, _ = lab
    assert not tick(4, heard("", 1, kind="gap", end=350))
    assert not tick(5, heard("Ari keep scanning", end=490))
    assert not tick(6) and not tick(7)


def test_recovery_is_opt_in(lab):
    c, tick, _ = lab
    c.cue_recovery_enabled = False
    gap(tick)
    assert not c.cycles
    assert not tick(7, heard("Ari keep scanning"))
    assert not tick(8) and not tick(9)


@pytest.mark.parametrize("change", ["epoch", "stream", "scene"])
def test_losing_the_visual_chain_cannot_unlock_the_key_even_with_a_new_id(lab, change):
    c, tick = waiting(lab)
    args = {"epoch": 2} if change == "epoch" else {"stream": "new"} if change == "stream" else {"change": True}
    assert not tick(9, identity=77, reset="time_gap" if change == "epoch" else None, **args)
    assert not tick(10, identity=77, **args)
    assert not tick(11, identity=77, **args)
    assert not tick(12, heard("Ari keep scanning", uid=3, end=1180), identity=77, **args)
    assert not tick(13, identity=77, **args) and not tick(14, identity=77, **args)
    other = [object_row(130, 0, identity=17, text="Cancel", stamp=1500)]
    assert not tick(15, heard("Ari, cancel", 4, end=1490), identity=77, extra=other, **args)
    command = tick(16, identity=77, extra=other, **args)
    assert command["value"] == "x" and "cue_recovery" not in command
    assert ("s", (1, 9)) in c.issued


def test_quarantine_does_not_hide_an_unrelated_visible_shortcut(lab):
    c, tick, _ = lab
    gap(tick)
    c.bindings.append(dict(key="z", visible="Zoom", meaning="Zoom.", heard="", exclusions=[]))
    other = [object_row(130, 0, identity=16, text="Zoom", stamp=700)]
    assert not tick(7, extra=other)
    assert tick(8, extra=other)["value"] == "z"


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("order", ["visual", "visual_first", "simultaneous", "speech"])
def test_new_identity_cannot_replay_delivered_key_after_break(lab, enabled, order):
    c, tick, calls = lab
    c.cue_recovery_enabled = enabled
    broken = order != "speech"
    epoch = 2 if broken else 1
    event = heard("", 1, kind="gap", end=385)
    first = [event] if order in ("speech", "simultaneous") else []
    assert not tick(4, *first, phase="baseline" if broken else "changing",
                    reset="time_gap" if broken else None, epoch=epoch, identity=74)
    assert not tick(5, *([event] if order == "visual_first" else []), epoch=epoch, identity=74)
    assert not tick(6, epoch=epoch, identity=74) and not tick(7, epoch=epoch, identity=74)
    assert len(calls) == 1
    other = [object_row(130, 0, identity=17, text="Cancel", stamp=800)]
    assert not tick(8, heard("Ari cancel", end=780), epoch=epoch, identity=74, extra=other)
    assert tick(9, read=8, epoch=epoch, identity=74, extra=other)["value"] == "x"


@pytest.mark.parametrize("enabled", [False, True])
def test_latest_gap_end_can_be_later_than_frame_midpoint(fresh, enabled):
    c, tick, calls = fresh
    c.cue_recovery_enabled = enabled
    assert not tick(1)
    assert not tick(2, heard("", 1, kind="gap", end=195), heard("", 2, kind="gap", end=275))
    other = [object_row(130, 0, identity=17, text="Cancel", stamp=400)]
    assert not tick(4, heard("Ari cancel", 3, end=360), extra=other)
    assert not tick(5, extra=other) and len(calls) == 1
    assert not tick(6, heard("Ari cancel", 4, end=590), extra=other)
    assert tick(7, extra=other)["value"] == "x"


def test_visual_break_discards_unconsumed_choice_and_requires_reread(fresh):
    c, tick, calls = fresh
    assert not tick(1)
    assert not tick(2, phase="baseline", epoch=2, reset="time_gap", read=1)
    assert "cue" not in c.jobs
    assert not tick(3, epoch=2, read=1) and len(calls) == 1
    assert not tick(4, epoch=2, read=3) and len(calls) == 2
    assert tick(5, epoch=2, read=3)["value"] == "s"
