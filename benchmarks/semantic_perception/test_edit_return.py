"""Bound visual requests immediately following a spoken handback."""

from types import SimpleNamespace
from unittest.mock import patch
import json

import pytest

if __package__:
    from . import edit_steps as steps
else:
    import edit_steps as steps


PLAN = "Tap the icons to toggle overlays. Click Apply after each edit."


def test_only_explicit_icon_toggle_instruction_enables_readback():
    assert steps.extract(PLAN).get("toggle")
    for command in (
        "Do not " + PLAN,
        "Wait before you " + PLAN,
        PLAN.replace("toggle", "remove"),
        PLAN.replace("icons", "headers"),
        "Tap icons to toggle overlays if ready. Click Apply after each edit.",
    ):
        assert not steps.extract(command).get("toggle")


def scene(seq, *, request="Show a compass", light=False, header="Helper", outside=False, duplicate=False):
    reading = seq - 1
    panel = [200, 50, 365, 150]
    lines = [
        dict(text=header, box=[216, 66, 310, 86]),
        dict(text=request, box=[214, 98, 347, 121]),
        dict(text="Apply", box=[229, 182, 305, 203]),
        dict(text="Compass", box=[52, 285, 110, 304]),
    ]
    objects = [
        dict(r, id=i, since=1, status="tracked", evidence={"text": dict(seq=reading, ms=100 * reading)})
        for i, r in enumerate(lines)
    ]
    paragraphs = [dict(r, text_ids=[i], region=0) for i, r in enumerate(lines[:2])]
    if duplicate:
        paragraphs.append(dict(paragraphs[1], region=1))
    if outside:
        panel[0] -= 50
    commit = dict(id=6, text="Apply", text_ids=[2], box=[210, 172, 328, 210], group=None, score=0.94, selected=None)
    layout = dict(controls=[commit], regions=[panel, [380, 50, 550, 150]], paragraphs=paragraphs)
    state = dict(stream="one", epoch=1, seq=seq, ms=seq * 100, phase="quiet", objects=objects)
    sample = SimpleNamespace(stream="one", epoch=1, seq=reading, ms=reading * 100)
    icon = dict(
        id=12,
        group=[["compass", [50, 220, 116, 280]]],
        box=[50, 220, 116, 280],
        selected=light,
        label="compass",
        read_seq=reading,
        read_ms=reading * 100,
    )
    return state, layout, sample, lines, icon


def editor(text="Back to you, keep my work. Show a compass", ready=True):
    from importlib import import_module

    follow = import_module(steps.__package__ + ".edit_return" if steps.__package__ else "edit_return")
    c = steps.Edits(steps.extract(PLAN), lambda **kw: None)
    voice = SimpleNamespace(id=9, final=True, text=text, onset_ms=200, end_ms=780)
    speech = SimpleNamespace(ready=True, discontinuities=0, current=voice, sentences=[voice], latest_final=voice)
    c.paused = True
    c.handoff = SimpleNamespace(
        ready=lambda *a: ready,
        prev=None,
        confirmed=((("back to you", "keep my work"), (200, 50, 365, 150), ("Helper",)), 320, 410),
    )

    def tick(seq, **kwargs):
        stale = kwargs.pop("stale", False)
        incomplete = kwargs.pop("incomplete", False)
        state, layout, sample, rows, icon = scene(seq, **kwargs)
        if stale and c.readings:
            icon.update(read_seq=c.readings[2], read_ms=c.readings[3])
            for obj in state["objects"]:
                obj["evidence"]["text"] = dict(seq=c.readings[2], ms=c.readings[3])
        else:
            c.submit_text(sample, rows, len(rows) - int(incomplete))
        with (
            patch.object(steps, "analyze_controls", return_value=layout),
            patch.object(follow.toggle_icon, "inspect", return_value=icon),
        ):
            return c.observe(None, state, speech)

    assert not tick(8)
    return c, speech, tick, follow


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "wrong_panel",
        "extra",
        "old_ocr",
        "new_speaker",
        "already_on",
        "incomplete",
        "gap",
        "different_label",
        "mixed",
        "negation",
        "quoted",
        "takeover",
        "speech_only",
        "late_first",
        "extra_action",
    ],
)
def test_return_is_not_itself_an_edit_and_all_inputs_must_agree(fault):
    c, speech, tick, follow = editor(ready=fault != "takeover")
    if fault == "gap":
        speech.discontinuities += 1
    args = dict(
        outside=fault == "wrong_panel",
        header="Other" if fault == "new_speaker" else "Helper",
        duplicate=fault == "extra",
        light=fault == "already_on",
        incomplete=fault == "incomplete",
    )
    args["request"] = {
        "different_label": "Show a bar",
        "negation": "Do not show a compass",
        "quoted": '"Show a compass"',
        "speech_only": "",
        "extra_action": "Show a compass and leave",
    }.get(fault, "Show a compass")
    assert not tick(9, stale=fault != "late_first", **args)
    if fault == "mixed":
        tick(10, request="Hide the compass")
    offer = None
    for q in range(11, 15):
        result = tick(q, stale=fault == "old_ocr", **args)
        if result:
            offer = result
    if fault:
        assert not offer
        return
    assert offer["target"] == 12 and offer["action"] == "choose"
    c.receipt(offer)
    assert not tick(15)
    with patch.object(follow.toggle_icon, "changed", return_value=True):
        assert not tick(16, light=True)
        assert not tick(17, light=True)
        done = tick(18, light=True)
    assert done["action"] == "confirm" and done["target"] == 6
    c.receipt(done)
    assert not tick(19, light=True) and not tick(20, light=True)


@pytest.mark.parametrize(
    "tail",
    [
        "Do not show a compass",
        "Shoes compass",
        "Show a compass or ruler",
        "Show the weather",
        "Maybe a compass",
        "Show a compass?",
        "Show a compass. Stop",
    ],
)
def test_unrelated_ending_is_not_a_request(tail):
    _, _, tick, _ = editor("Back to you, keep my work. " + tail)
    assert not tick(9, stale=True) and not tick(10) and not tick(11) and not tick(12)


@pytest.mark.parametrize("outcome", ["unclear", "off", "on"])
def test_joined_speech_needs_separate_local_language_reading_and_pro(outcome):
    _, _, tick, follow = editor("Back to you, keep my work. Showa compass")
    assert not tick(9, stale=True) and not tick(10)
    offer = tick(11)
    yes = SimpleNamespace(choice="click", needs_review=False, confidence=0.96, route="mock", latency_ms=0)
    decider = SimpleNamespace(choose=lambda *_: yes)
    with (
        patch.object(
            follow.local_planner,
            "_complete",
            return_value=json.dumps({"operation": outcome, "object": "compass", "verb": "show"}),
        ) as read,
        patch.object(decider, "choose", wraps=decider.choose) as decide,
    ):
        result = steps.decide(decider, offer)
    assert read.call_args.args[0].context == dict(transcript="Showa compass")
    assert bool(decide.call_count) == (outcome == "on")
    assert result["review"] is (outcome != "on")


def test_old_copy_needs_independent_direct_read_of_exactly_the_same_crop():
    from importlib import import_module

    follow = import_module(steps.__package__ + ".edit_return" if steps.__package__ else "edit_return")
    state, layout, sample, rows, icon = scene(12)
    fresh = state["objects"][1]
    copy = dict(fresh, status="observed", id=33, evidence=dict(text=dict(seq=2, ms=200)))
    state["objects"].append(copy)
    paragraph = layout["paragraphs"][1]
    duplicate = dict(paragraph, text_ids=[33])
    packet = ("one", 1, 11, 1100, rows)
    lines = [duplicate, paragraph]
    fresh["box"] = [249, 98, 347, 121]
    assert follow.current_lines(lines, state, packet) == [paragraph]
    copy["box"] = [204, 124, 347, 149]
    assert follow.current_lines(lines, state, packet) == lines
    copy["box"] = paragraph["box"]
    copy["status"] = "tracked"
    assert follow.current_lines(lines, state, packet) == lines
    copy["status"] = "observed"
    copy["evidence"] = fresh["evidence"]
    assert follow.current_lines(lines, state, packet) == lines


@pytest.mark.parametrize("outcome", [True, False])
def test_language_is_read_once_but_action_is_decided_for_each_revision(outcome):
    c, _, tick, follow = editor("Back to you, keep my work. Showa compass")
    assert not tick(9, stale=True) and not tick(10)
    offer = tick(11)
    yes = SimpleNamespace(choice="click", needs_review=False, confidence=0.96, route="mock", latency_ms=0)
    decider = SimpleNamespace(choose=lambda *_: yes)
    with (
        patch.object(follow, "supported", return_value=outcome) as read,
        patch.object(decider, "choose", wraps=decider.choose) as choose,
    ):
        for offset in (0, 1):
            new = dict(offer, revision=offer["revision"] + offset)
            assert steps.decide(decider, new, c.returned)["review"] is not outcome
        for key, value in (
            ("uid", -1),
            ("request", "Hide a compass"),
            ("transcript", "Hide"),
            ("language_check", dict(offer["language_check"], label="other")),
            ("option", "other"),
            ("action", "confirm"),
        ):
            assert steps.decide(decider, dict(offer, **{key: value}), c.returned)["review"]
        c.returned.blocked = True
        assert steps.decide(decider, offer, c.returned)["review"]
    assert choose.call_count == 2 * outcome
    read.assert_called_once_with(offer["language_check"])


@pytest.mark.parametrize("failure", [RuntimeError, OSError, TimeoutError, ValueError])
def test_unavailable_language_reader_cannot_trigger_retries_or_a_decision(failure):
    c, _, tick, follow = editor("Back to you, keep my work. Showa compass")
    assert not tick(9, stale=True) and not tick(10)
    offer = tick(11)
    decider = SimpleNamespace(choose=lambda *_: pytest.fail("no positive speech evidence"))
    with patch.object(follow.local_planner, "_complete", side_effect=failure) as read:
        for offset in (0, 1):
            proposal = dict(offer, revision=offer["revision"] + offset)
            assert steps.decide(decider, proposal, c.returned)["review"]
        assert read.call_count == 1
