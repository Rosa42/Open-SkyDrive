"""A projected duplicate can never stand in for a fresh return of control."""

from copy import deepcopy

import pytest

if __package__:
    from . import edit_handoff as handoff
    from .speech_context import SpeechContext
else:
    import edit_handoff as handoff
    from speech_context import SpeechContext


def sample(seq, fault=None, offset=(0, 0), factor=1):
    def box(x, y, r, b):
        return [(t * factor) + offset[i % 2] for i, t in enumerate((x, y, r, b))]

    now = (seq + 10) * 100
    current = dict(seq=seq - 1, ms=now - 100)
    old = dict(seq=3, ms=300)
    rows = [
        dict(text="Collaborator", box=box(51, 17, 198, 43)),
        dict(text="Your turn —", box=box(36, 63, 205, 107)),
        dict(text="preserve our edits", box=box(35, 104, 293, 150)),
    ]
    if fault == "new_speaker":
        rows[0]["text"] = "Another"
    if fault == "negated":
        rows[1]["text"] = "Not your turn —"
    if fault == "conditional":
        rows[2]["text"] += " if ready"
    if fault == "visible_repair":
        rows[2]["text"] += ". Actually wait"
    if fault == "unread":
        rows.append(dict(text="Stop", box=box(25, 164, 72, 195)))
    if fault == "duplicate_current":
        rows.append(rows[2].copy())
    live = [
        dict(row, id=i, since=5, status="observed", evidence={"text": dict(current)}) for i, row in enumerate(rows, 100)
    ]
    header = dict(rows[0], text_ids=[100], region=0)
    notice = dict(
        text=rows[1]["text"] + " " + rows[2]["text"], text_ids=[101, 102], box=box(35, 63, 293, 150), region=0
    )
    origin = dict(
        id=45,
        text=rows[2]["text"],
        box=box(33, 103, 295, 151),
        since=3,
        status="observed",
        evidence={"text": dict(old)},
    )
    parent = dict(
        id=19,
        since=2,
        status="tracked",
        box=box(42, 70, 288, 146),
        text=origin["text"],
        evidence={"text": dict(old), "moving_text": dict(old)},
        text_rows=[dict(text=origin["text"], box=box(34, 104, 293, 150), confidence=1)],
        text_projection=dict(stream="screen", epoch=3, frame=seq, owner=19, sample=dict(old), child=origin["box"][:]),
    )
    echo = dict(text=parent["text"], box=parent["box"][:], text_ids=[19], region=0)
    if fault in {"stream", "epoch", "frame", "owner", "child", "sample"}:
        parent["text_projection"][fault] = -1
    if fault == "not_marked":
        parent.pop("text_projection")
    if fault == "mixed":
        parent["evidence"]["text"] = dict(current)
    if fault == "other_parent":
        parent["status"] = "reappeared"
    if fault == "not_exact":
        parent["text_rows"][0]["text"] += "!"
    if fault == "more_rows":
        parent["text_rows"].append(parent["text_rows"][0].copy())
    if fault == "moved":
        parent["text_rows"][0]["box"] = box(22, 118, 295, 158)
    if fault == "other_place":
        origin["box"] = box(80, 103, 297, 152)
        parent["text_projection"]["child"] = origin["box"][:]
    if fault == "other_source":
        origin["evidence"]["text"] = dict(seq=4, ms=450)
    if fault == "other_text":
        origin["text"] += " not"
    if fault == "other_direct":
        live.append(dict(origin, id=88))
    if fault == "independent_projection":
        live.append(dict(parent, id=49))
    if fault == "not_direct":
        origin["evidence"]["moving_text"] = dict(old)
    if fault == "fresh_projected":
        live[2]["evidence"]["moving_text"] = dict(current)
    if fault == "other_projected":
        live[1]["evidence"]["moving_text"] = dict(current)
    if fault == "parent_elsewhere":
        parent["box"] = echo["box"] = box(12, 45, 286, 103)
    if fault == "different_parent_box":
        echo["box"] = box(15, 52, 294, 147)
    if fault == "panel_escape":
        parent["box"] = echo["box"] = box(6, 62, 368, 155)
    if fault == "punctuation_loss":
        rows[1]["text"] = live[1]["text"] = "Your turn?"
    if fault == "silent_overwrite":
        live.append(dict(origin, id=85, text="Cancel", status="tracked"))
    if fault == "stale_instruction":
        live[1]["evidence"]["text"] = dict(old)
    if fault == "stale_header":
        live[0]["evidence"]["text"] = dict(old)
    if fault == "stale_line":
        live[2]["evidence"]["text"] = dict(old)
    if fault == "different_identity":
        parent["id"] = parent["text_projection"]["owner"] = 88
        echo["text_ids"] = [88]
    if fault == "composite":
        echo["text_ids"] += [103]
    if fault == "tracked_child":
        origin["status"] = "tracked"
    if fault == "projection_after":
        parent["text_projection"]["sample"] = dict(current)
    if fault != "absent":
        live.append(origin)
    live.append(parent)
    layout = dict(regions=[box(5, 5, 333, 214)], controls=[], paragraphs=[header, notice, echo])
    if fault == "other_control":
        layout["controls"].append(dict(id=73, box=rows[2]["box"][:], text_ids=[102]))
    if fault == "competing":
        layout["paragraphs"].append(dict(echo, text="Wait"))
    state = dict(seq=seq, ms=now, epoch=3, stream="screen", phase="quiet", objects=live)
    packet = ("screen", 3, current["seq"], current["ms"], rows)
    return state, packet, layout


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "stream",
        "epoch",
        "frame",
        "owner",
        "child",
        "sample",
        "not_marked",
        "mixed",
        "other_parent",
        "not_exact",
        "more_rows",
        "moved",
        "other_place",
        "other_source",
        "other_text",
        "other_direct",
        "independent_projection",
        "not_direct",
        "fresh_projected",
        "stale_instruction",
        "stale_header",
        "stale_line",
        "different_identity",
        "composite",
        "tracked_child",
        "projection_after",
        "absent",
        "other_control",
        "competing",
        "negated",
        "new_speaker",
        "conditional",
        "visible_repair",
        "unread",
        "duplicate_current",
        "one_read",
        "same_batch",
        "different_epoch",
        "gap",
        "prior",
        "late",
        "spoken_repair",
        "partial",
        "quoted",
        "wrong_phrase",
        "unsealed",
        "other_projected",
        "parent_elsewhere",
        "different_parent_box",
        "panel_escape",
        "punctuation_loss",
        "silent_overwrite",
    ],
)
def test_handoff_needs_two_complete_independent_packets(fault):
    speech = SpeechContext()
    watch = handoff.Handoff(dict(stream="screen", epoch=3, ms=100 if fault != "prior" else 350), speech)
    voice = dict(utterance_id=3, revision=1, kind="onset", t0_ms=520, end_ms=553, text="")
    speech.update([voice])
    first = None
    for seq in (7, 10):
        state, packet, layout = sample(seq, fault if seq == 10 else None)
        if seq == 7:
            first = packet
        elif fault == "one_read":
            packet = None
        elif fault == "same_batch":
            packet = first
        elif fault == "different_epoch":
            state["epoch"] += 1
        elif fault == "gap":
            state["reset"] = "gap"
        untouched = deepcopy((state, packet, layout))
        assert not watch.ready(state, speech, None, packet, lambda scene=layout: scene)
        assert (state, packet, layout) == untouched
    text = "Your turn, preserve our edits. Show a compass"
    if fault == "spoken_repair":
        text += ". Actually stop"
    if fault == "quoted":
        text = '"' + text + '"'
    if fault == "wrong_phrase":
        text = text.replace("preserve", "keep")
    if fault != "unsealed":
        speech.update(
            [dict(voice, revision=2, kind="partial" if fault == "partial" else "final", text=text, end_ms=2070)]
        )
    state = dict(state, seq=11, ms=3600 if fault == "late" else 2100)
    assert watch.ready(state, speech, speech.current, packet, lambda: layout) is (fault is None)


@pytest.mark.parametrize("offset,factor", [((0, 0), 1), ((130, 34), 1), ((62, 19), 2)])
def test_stale_projection_is_never_fresh_text(offset, factor):
    speech = SpeechContext()
    watch = handoff.Handoff(dict(stream="screen", epoch=3, ms=100), speech)
    for seq in (7, 10):
        state, packet, layout = sample(seq, offset=offset, factor=factor)
        assert state["ms"] - 300 > 1200
        assert not handoff._bound(state, packet, layout["paragraphs"], layout["regions"])
        assert not watch.ready(state, speech, None, packet, lambda scene=layout: scene)
    assert watch.confirmed and watch.confirmed[1:] == (1600, 1900)
