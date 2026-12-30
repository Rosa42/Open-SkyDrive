"""A superseded OCR-only prefix can never supply words to a handback."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

if __package__:
    from .edit_handoff import Handoff
else:
    from edit_handoff import Handoff


def observe(fault):
    voice = SimpleNamespace(
        id=2, final=True, text="Your turn, preserve our work. Enable notes", onset_ms=190, end_ms=800
    )
    speech = SimpleNamespace(current=None, discontinuities=0)
    source = dict(stream="one", epoch=1, phase="quiet")
    observer = Handoff(dict(source, ms=100), speech)

    def read(seq):
        stamp = dict(seq=seq, ms=seq * 100)
        old = dict(seq=2, ms=200)
        lines = [
            dict(text="Editor", box=[8, 4, 100, 23]),
            dict(text="Your turn —", box=[10, 29, 152, 54]),
            dict(text="preserve our", box=[11, 57, 141, 81]),
            dict(text="preserve our work", box=[11, 58, 207, 82]),
        ]
        if fault == "conflict":
            lines[2]["text"] = "change our"
        if fault == "word_fragment":
            lines[2]["text"] = "preserve ou"
        if fault == "different_row":
            lines[2]["box"] = [11, 89, 141, 113]
        if fault == "not_prefix_site":
            lines[2]["box"] = [60, 57, 190, 81]
        if fault == "prior_pause":
            old = dict(seq=1, ms=97)
        if fault == "simultaneous":
            old = stamp
        if fault == "suffix_missing":
            lines[3]["text"] = "our work"
        if fault == "different_message":
            lines[3]["text"] = "preserve our edits"
        if fault == "quoted":
            lines[1]["text"] = '"Your turn —'
        if fault == "competing":
            lines.append(dict(text="Later", box=[10, 94, 91, 114]))
        objects = [
            dict(line, status="observed", id=i, since=2 if i == 2 else 3, evidence={"text": old if i == 2 else stamp})
            for i, line in enumerate(lines)
        ]
        if fault == "tracked":
            objects[2]["status"] = "tracked"
        if fault == "projected":
            objects[2]["text_projection"] = {"owner": 42}
        if fault == "live_conflict":
            objects.append(dict(objects[3], id=12, text="wait for me"))
        if fault == "broken_box":
            del objects[2]["box"]
        if fault == "unknown_time":
            objects[2]["evidence"]["text"] = {"seq": 2}
        if fault == "same_origin":
            objects[3]["since"] = 2
        if fault == "mixed_ownership":
            objects[2]["evidence"]["moving_text"] = old
        if fault == "alternate_source" and seq == 6:
            objects[2]["id"] = 14
        if fault == "competing_control":
            controls = [dict(box=lines[2]["box"])]
        else:
            controls = []
        if fault == "stale_header":
            objects[0]["evidence"]["text"] = old
        displayed = [objects[1], objects[2], objects[3]]
        paragraphs = [
            dict(lines[0], region=0, text_ids=[0]),
            dict(
                region=0,
                text=" ".join(o["text"] for o in displayed),
                text_ids=[o["id"] for o in displayed],
                box=[10, 29, 207, 82],
            ),
        ]
        if fault == "wrong_layout":
            paragraphs[1]["text"] = "Never " + paragraphs[1]["text"]
        if fault == "missing_header":
            paragraphs.pop(0)
        rows = [r for i, r in enumerate(lines) if i != 2]
        if fault == "missing_header":
            rows.pop(0)
        if fault == "missing_direct":
            rows.pop()
        if fault == "direct_duplicate":
            rows.append(lines[3])
        if fault == "different_crop":
            rows[-1] = dict(lines[3], box=[41, 58, 227, 82])
        layout = dict(paragraphs=paragraphs, regions=[[0, 0, 226, 120]], controls=controls)
        packet = ("one", 1, seq, seq * 100, rows)
        state = dict(source, objects=objects, seq=seq + 1, ms=(seq + 1) * 100)
        original = deepcopy((layout, packet, state))
        assert not observer.ready(state, speech, None, packet, lambda: layout)
        assert original == (layout, packet, state)

    read(4)
    if fault != "single":
        read(4 if fault == "same_packet" else 6)
    speech.current = voice
    if fault == "late_onset":
        voice.onset_ms = 520
    if fault == "gap":
        speech.discontinuities = 1
    return observer.ready(dict(source, seq=9, ms=900), speech, voice, None, lambda: pytest.fail("no new image"))


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "conflict",
        "word_fragment",
        "different_row",
        "not_prefix_site",
        "prior_pause",
        "simultaneous",
        "suffix_missing",
        "different_message",
        "quoted",
        "competing",
        "tracked",
        "projected",
        "alternate_source",
        "competing_control",
        "stale_header",
        "wrong_layout",
        "missing_header",
        "missing_direct",
        "direct_duplicate",
        "single",
        "same_packet",
        "late_onset",
        "gap",
        "live_conflict",
        "broken_box",
        "unknown_time",
        "same_origin",
        "mixed_ownership",
        "different_crop",
    ],
)
def test_superseded_prefix_needs_two_complete_independent_live_readings(fault):
    assert observe(fault) is (fault is None)
