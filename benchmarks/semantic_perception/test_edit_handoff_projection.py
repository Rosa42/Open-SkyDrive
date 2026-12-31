"""An old first line can corroborate a projection, never replace a direct handback."""

from copy import deepcopy

import pytest

if __package__:
    from .edit_handoff import Handoff
    from .speech_context import SpeechContext
    from .test_edit_projection import sample
else:
    from edit_handoff import Handoff
    from speech_context import SpeechContext
    from test_edit_projection import sample


def projected(seq, fault=None, *, offset=(0, 0), factor=1):
    state, packet, layout = sample(seq, "absent", offset=offset, factor=factor)
    objects = state["objects"]
    header, head, tail, parent = objects
    notice = layout["paragraphs"][1]
    projection = parent["text_projection"]
    old = deepcopy(head)
    old.update(id=74, since=3, evidence={"text": dict(projection["sample"])})
    old["box"][0] -= factor
    objects.append(old)
    if fault == "no_origin":
        objects.remove(old)
    if fault == "wrong_sample":
        old["evidence"]["text"]["ms"] -= 1
    if fault == "tracked":
        old["status"] = "tracked"
    if fault == "stale":
        old["since"] -= 1
    if fault == "projected":
        old["evidence"]["moving_text"] = projection["sample"]
    if fault == "second_origin":
        objects.append(dict(old, id=75))
    if fault == "changed_word":
        old["text"] = "Your turn?"
    if fault == "changed_dash":
        old["text"] = "Your turn -"
    if fault == "moved_origin":
        old["box"][0] += 35
    if fault == "origin_id":
        old["id"] += 1
    if fault == "identity":
        head["id"] += 22
        notice["text_ids"][0] = head["id"]
    if fault == "child_track":
        projection["child"] = 73
    if fault == "child_offset":
        projection["child"][0] += 36
    if fault == "owner":
        projection["owner"] += 1
    if fault == "sample":
        projection["sample"] = dict(seq=4, ms=450)
    if fault == "competing_owner":
        objects.append(dict(parent, id=98, text_projection=dict(projection, owner=98)))
    if fault == "changed_projection":
        parent["text_rows"][0]["box"][0] += 1
    if fault == "missing_box":
        parent["text_rows"][0].pop("box")
    if fault == "changed_punctuation":
        old["text"] = head["text"] = packet[-1][1]["text"] = "Your turn -"
        notice["text"] = head["text"] + " " + tail["text"]
    if fault == "duplicate_id":
        old["id"] = parent["id"]
    if fault == "bad_id":
        old["id"] = "bad"
    if fault == "foreign_child":
        objects.append(dict(parent, id=87, text="Other", box=[380, 40, 495, 82],
                            text_projection=dict(projection, owner=87)))
    if fault == "stale_header":
        header["evidence"] = {"text": projection["sample"]}
    if fault == "projected_tail":
        tail["text_rows"] = [packet[-1][-1]]
    if fault == "projected_head":
        head["text_projection"] = dict(projection)
    if fault == "competing":
        objects.append(dict(old, id=75, text="Do not resume"))
    if fault == "extra_direct":
        packet[-1].append(dict(text="Wait", box=[14, 159, 126, 184]))
    if fault == "extra_control":
        layout["controls"].append(dict(id=86, box=old["box"]))
    if fault == "incomplete":
        packet[-1].pop()
    if fault == "duplicate":
        packet[-1].append(packet[-1][-1])
    if fault == "outside":
        layout["regions"][0][0] = 41
    if fault == "new_epoch":
        state["epoch"] += 1
    if fault == "wrong_window":
        state["stream"] = "different"
    if fault == "reset":
        state["reset"] = "time_gap"
    return state, packet, layout


def decision(fault=None, **kwargs):
    voice = dict(kind="onset", utterance_id=5, revision=1, t0_ms=180, end_ms=200, text="")
    if fault == "late_onset":
        voice.update(t0_ms=1650, end_ms=1670)
    speech = SpeechContext()
    watch = Handoff(dict(stream="screen", epoch=3, ms=100), speech)
    speech.update([voice])
    for seq in (7, 10):
        state, packet, layout = projected(seq, fault if seq == 10 else None, **kwargs)
        if seq == 7:
            first = packet
        elif fault == "same_read":
            packet = first
        elif fault == "one_read":
            packet = None
        before = deepcopy((state, packet, layout))
        assert not watch.ready(state, speech, None, packet, lambda scene=layout: scene)
        assert (state, packet, layout) == before
    text = {
        "negated": "Not your turn, preserve our edits.",
        "quoted": '"Your turn, preserve our edits."',
        "repair": "Your turn, preserve our edits. Actually pause",
        "different": "Your turn, keep our edits.",
        "conditional": "Your turn, preserve our edits if you agree.",
        "unrelated": "Draw a circle",
    }.get(fault, "Your turn, preserve our edits. Draw a circle")
    speech.update([dict(voice, revision=2, kind="partial" if fault == "partial" else "final", text=text, end_ms=2050)])
    if fault == "gap":
        speech.update([dict(voice, revision=3, kind="gap", end_ms=2060)])
    state = dict(state, seq=11, ms=3400 if fault == "too_late" else 2100)
    return watch.ready(state, speech, speech.current, packet, lambda: layout), watch


@pytest.mark.parametrize("offset,factor", [((0, 0), 1), ((92, 15), 1), ((11, 82), 2)])
def test_source_prefix_explains_only_the_echo(offset, factor):
    released, watch = decision(offset=offset, factor=factor)
    assert released
    assert watch.confirmed[1:] == (1600, 1900)


@pytest.mark.parametrize("fault", [
    "no_origin", "wrong_sample", "tracked", "stale", "projected", "second_origin", "changed_word",
    "changed_dash", "moved_origin", "origin_id", "identity", "child_track", "child_offset", "owner", "sample",
    "competing_owner", "changed_projection", "stale_header", "projected_tail", "projected_head", "competing",
    "extra_direct", "extra_control", "incomplete", "duplicate", "outside", "new_epoch", "wrong_window", "reset",
    "late_onset", "same_read", "one_read", "negated", "quoted", "repair", "different", "conditional", "unrelated",
    "partial", "gap", "too_late", "missing_box", "changed_punctuation", "duplicate_id", "bad_id", "foreign_child",
])
def test_projection_cannot_override_a_conflict_or_supply_the_second_read(fault):
    released, _ = decision(fault)
    assert not released


@pytest.mark.parametrize("fault", ["competing", "extra_direct", "identity", "origin_id", "changed_projection"])
def test_a_later_conflicting_sample_revokes_an_unconsumed_pair(fault):
    speech = SpeechContext()
    watch = Handoff(dict(stream="screen", epoch=3, ms=100), speech)
    voice = dict(kind="onset", utterance_id=5, revision=1, t0_ms=180, end_ms=200, text="")
    speech.update([voice])
    for seq in (7, 9, 11):
        state, packet, layout = projected(seq, fault if seq == 11 else None)
        assert not watch.ready(state, speech, None, packet, lambda scene=layout: scene)
        if seq == 9:
            assert watch.confirmed
    speech.update([dict(voice, revision=2, kind="final", text="Your turn, preserve our edits.", end_ms=2130)])
    state = dict(state, seq=12, ms=2200)
    assert not watch.ready(state, speech, speech.current, packet, lambda: layout)


@pytest.mark.parametrize("text", [
    "Draw a circle", "Hold on", "Do not resume", "Actually pause", "Not your turn", '"Your turn"', "Wait for me",
])
def test_following_request_can_replace_the_notice_but_cannot_override_a_veto(text):
    speech = SpeechContext()
    watch = Handoff(dict(stream="screen", epoch=3, ms=100), speech)
    voice = dict(kind="onset", utterance_id=5, revision=1, t0_ms=180, end_ms=200, text="")
    speech.update([voice])
    for seq in (7, 9):
        state, packet, layout = projected(seq)
        assert not watch.ready(state, speech, None, packet, lambda scene=layout: scene)
    assert watch.confirmed
    state, packet, layout = projected(11)
    state["objects"] = state["objects"][:2]
    packet[-1].pop()
    state["objects"][1]["text"] = packet[-1][1]["text"] = text
    layout["paragraphs"] = [
        dict(row, region=0, text_ids=[obj["id"]])
        for row, obj in zip(packet[-1], state["objects"], strict=True)
    ]
    assert not watch.ready(state, speech, None, packet, lambda: layout)
    speech.update([dict(voice, revision=2, kind="final", text="Your turn, preserve our edits.", end_ms=2130)])
    state = dict(state, seq=12, ms=2200)
    assert watch.ready(state, speech, speech.current, packet, lambda: layout) is (text == "Draw a circle")
