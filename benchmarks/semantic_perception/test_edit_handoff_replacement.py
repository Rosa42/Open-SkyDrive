"""Only one demonstrable duplicate of the post-handback request can be ignored."""

from copy import deepcopy

import pytest

if __package__:
    from .edit_handoff import Handoff
    from .speech_context import SpeechContext
    from .test_edit_handoff_projection import projected
else:
    from edit_handoff import Handoff
    from speech_context import SpeechContext
    from test_edit_handoff_projection import projected


def replacement(fault=None, *, text="Draw a circle", shift=0, scale=1, reverse=False):
    def rect(*values):
        return [shift + scale * v for v in values]

    state, packet, layout = projected(13, offset=(shift, shift), factor=scale)
    heading = state["objects"][0]
    rows = packet[-1]
    rows[1:] = [dict(text=text, box=rect(32, 77, 282, 115))]
    old = dict(
        id=37, text=text, box=rect(32, 76, 282, 114), since=10, status="observed",
        evidence=dict(text=dict(seq=10, ms=1950)),
    )
    current = dict(
        id=43, text=text, box=rect(129, 77, 279, 113), since=9, status="tracked",
        evidence=dict(text=dict(seq=packet[2], ms=packet[3])),
    )
    state["objects"] = [heading, old, current]
    if fault == "heading":
        old.update(text=heading["text"], box=heading["box"][:])
        heading["status"] = "tracked"
    if fault == "new_title":
        rows[0]["text"] = heading["text"] = "Visitor"
    if fault == "different":
        old["text"] = text.upper()
    if fault == "negated":
        old["text"] = "Do not " + text
    if fault == "mixed":
        old["evidence"]["moving_text"] = old["evidence"]["text"]
    if fault == "projection":
        old["text_projection"] = {"owner": 51}
    if fault == "projected_current":
        current["text_rows"] = [rows[1]]
    if fault == "not_direct":
        current["evidence"]["moving_text"] = current["evidence"]["text"]
    if fault == "prior":
        old["evidence"]["text"]["ms"] = 1800
    if fault == "same_time":
        old["evidence"]["text"]["ms"] = packet[3]
    if fault == "same_seq":
        old["evidence"]["text"]["seq"] = packet[2]
    if fault == "unborn":
        old["since"] = packet[2]
    if fault == "same_id":
        old["id"] = current["id"]
    if fault == "tracked":
        old["status"] = "tracked"
    if fault == "two_observations":
        current["status"] = "observed"
    if fault == "old_offset":
        old["box"][0] += 35
    if fault == "small_track":
        current["box"][0] += 35
    if fault == "stale_title":
        heading["evidence"] = deepcopy(old["evidence"])
    if fault == "controls":
        layout["controls"] = [dict(text="Apply", box=old["box"][:], text_ids=[old["id"]])]
    if fault == "named_control":
        layout["controls"] = [dict(text=text, box=rect(357, 70, 531, 106), text_ids=[66])]
    if fault == "duplicate_raw":
        rows.append(deepcopy(rows[1]))
    if fault == "other_site":
        rows.append(dict(text=text, box=rect(357, 70, 531, 106)))
    if fault == "missing_raw":
        rows.pop()
    if fault == "unread":
        rows.append(dict(text="Wait", box=rect(33, 144, 87, 170)))
    if fault == "gap":
        state["reset"] = "time_gap"
    if fault == "epoch":
        state["epoch"] += 1
    if fault == "different_site":
        old["box"] = rect(33, 127, 283, 165)
    if reverse:
        state["objects"].reverse()
    lines = layout["paragraphs"] = [
        dict(text=o["text"], region=0, box=o["box"][:], text_ids=[o["id"]]) for o in state["objects"]
    ]
    if fault == "second_panel":
        layout["regions"].append(rect(355, 38, 540, 202))
        lines.append(dict(text=text, region=1, box=rect(357, 70, 531, 106), text_ids=[66]))
    if fault == "multiple":
        lines.append(deepcopy(lines[1]))
    if fault == "extra_observation":
        state["objects"].append(dict(old, id=35))
    if fault == "silent_conflict":
        state["objects"].append(dict(old, id=35, text="Cancel this change"))
    if fault in ("same_heading", "extra_header", "two_headers", "wrong_heading_read", "tracked_heading"):
        prior = dict(old, id=35, text=heading["text"], box=heading["box"][:])
        prior["box"][0] -= 2
        if fault == "extra_header":
            prior["box"] = rect(39, 145, 189, 171)
        if fault == "two_headers":
            state["objects"].append(dict(prior, id=36))
        if fault == "wrong_heading_read":
            prior["evidence"] = dict(text=dict(seq=11, ms=2100))
        if fault == "tracked_heading":
            prior["status"] = "tracked"
        state["objects"].append(prior)
    if fault == "missing_id":
        state["objects"].append(dict(text="Cancel", box=old["box"]))
    if fault == "bad_id":
        old["id"] = []
    if fault == "bad_stamp":
        old["evidence"] = dict(text="bad")
    if fault == "bad_evidence":
        old["evidence"] = "bad"
    if fault == "bad_since":
        old["since"] = None
    if fault == "aliased_control":
        layout["controls"] = [dict(text=text.upper(), box=rect(355, 52, 520, 93), text_ids=[65])]
    if fault == "same_control_object":
        layout["controls"] = [dict(text="Apply", box=rect(355, 52, 520, 93), text_ids=[43])]
    if fault == "same_raw_uppercase":
        rows.append(dict(text=text.upper(), box=rect(355, 52, 520, 93)))
    if fault == "label_moved":
        lines[1]["box"][0] += 6
    if fault == "composite":
        lines[1]["text_ids"].append(81)
    return state, packet, layout


def handback(fault=None, *, shift=0, scale=1, **options):
    speech = SpeechContext()
    watch = Handoff(dict(stream="screen", epoch=3, ms=100), speech)
    voice = dict(kind="onset", utterance_id=5, revision=1, t0_ms=180, end_ms=200, text="")
    speech.update([voice])
    for seq in (7, 9):
        state, packet, layout = projected(seq, offset=(shift, shift), factor=scale)
        if fault == "single_read" and seq == 9:
            packet = None
        assert not watch.ready(state, speech, None, packet, lambda scene=layout: scene)
    pair = watch.confirmed
    assert bool(pair) == (fault != "single_read")
    state, packet, layout = replacement(fault, shift=shift, scale=scale, **options)
    before = deepcopy((state, packet, layout))
    assert not watch.ready(state, speech, None, packet, lambda: layout)
    assert before == (state, packet, layout)
    utterance = "Your turn, preserve our edits."
    if fault == "takeover":
        utterance += " Hands off"
    if fault == "wrong_voice":
        utterance = "Your turn, keep our work."
    if fault == "audio_gap":
        speech.update([dict(voice, kind="gap", utterance_id=4, end_ms=2190)])
    speech.update([dict(voice, revision=2, kind="partial" if fault == "partial" else "final",
                        text=utterance, end_ms=2340)])
    state = dict(state, seq=14, ms=3600 if fault == "expired" else 2400)
    released = watch.ready(state, speech, speech.current, packet, lambda: layout)
    if released:
        assert watch.confirmed == pair and watch.confirmed[1:] == (1600, 1800)
    return released


@pytest.mark.parametrize("text,shift,scale,reverse", [
    ("Draw a circle", 0, 1, False), ("Enable the route", 83, 1, True), ("Select a filter", 13, 2, False),
])
def test_one_verified_copy_preserves_an_existing_pair(text, shift, scale, reverse):
    assert handback(text=text, shift=shift, scale=scale, reverse=reverse)


def test_a_hidden_header_must_be_a_direct_copy_from_the_same_old_batch():
    assert handback("same_heading")


@pytest.mark.parametrize("fault", [
    "heading", "new_title", "different", "negated", "mixed", "projection", "projected_current", "not_direct",
    "prior", "same_time", "same_seq", "unborn", "same_id", "tracked", "two_observations", "old_offset",
    "small_track", "stale_title", "controls", "named_control", "duplicate_raw", "other_site", "missing_raw",
    "unread", "gap", "epoch", "different_site", "second_panel", "multiple", "extra_observation",
    "silent_conflict", "label_moved", "composite", "single_read", "takeover", "wrong_voice", "audio_gap",
    "partial", "expired", "extra_header", "two_headers", "wrong_heading_read", "tracked_heading",
    "missing_id", "bad_id", "bad_stamp", "bad_evidence", "bad_since", "aliased_control",
    "same_control_object", "same_raw_uppercase",
])
def test_no_authority_from_an_unresolved_duplicate_or_an_invalid_handoff(fault):
    assert not handback(fault)


@pytest.mark.parametrize("text", [
    "Do not continue", "Never draw a circle", "Wait for me", "Actually stop", "Hands off",
    "If you agree, select a filter", '"Enable a layer"', "Cancel this change",
])
def test_two_matching_copies_cannot_hide_a_negative_or_conditional_request(text):
    assert not handback(text=text)
