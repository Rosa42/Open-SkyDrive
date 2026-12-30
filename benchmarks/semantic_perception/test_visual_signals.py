"""Synthetic stream tests. No capture, model, known application or action."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.visual_signals import VisualSignals


def scene(*labels, shape=(212, 640)):
    image = np.full((*shape, 3), 18, np.uint8)
    for text, x, y in labels:
        cv.putText(image, text, (x + 4, y + 25), cv.FONT_HERSHEY_SIMPLEX, 0.72, (220, 230, 250), 2, cv.LINE_AA)
    return image


def packet(seq, *labels, **kwargs):
    ms = seq * 50
    objects = []
    for i, (text, x, y) in enumerate(labels):
        box = [x, y, x + 96, y + 34]
        objects.append(dict(id=i, status="observed", box=box, text=text, evidence=dict(text=dict(seq=seq, ms=ms))))
    state = dict(
        stream="capture", epoch=1, phase="quiet", seq=seq, ms=ms, expires_ms=ms + 120, reset=None, objects=objects
    )
    state.update(kwargs)
    return state


def active(rows):
    return [row for row in rows if row["event"] != "disappeared"]


def test_distinct_simultaneous_sites_continue_and_retire_independently():
    a, b, c = ("Prompt", 39, 40), ("Prompt", 431, 107), ("Before", 157, 63)
    image = scene(a, b, c)
    tracker = VisualSignals("Prompt", preparation="Before")
    first = tracker.update(image, packet(1, a, c))
    assert len(first) == 3 and len({row["id"] for row in first}) == 3
    assert all(r["event"] == "appeared" and r["first_ms"] == 50 for r in first)
    left, middle, right = sorted(first, key=lambda r: r["box"][0])
    assert [left["phase"], middle["phase"], right["phase"]] == ["trigger", "preparation", "trigger"]
    assert right["evidence"]["source"] == "template"
    assert not tracker.consume(middle["id"])
    assert tracker.consume(right["id"], now_ms=60)
    assert not tracker.consume(right["id"])
    rows = tracker.update(scene(b, c), packet(2))
    assert len(active(rows)) == 2
    assert next(r for r in rows if r["id"] == left["id"])["event"] == "disappeared"
    assert not tracker.consume(left["id"])
    current = next(r for r in rows if r["id"] == right["id"])
    assert current["event"] == "continued" and current["consumed"]
    assert current["evidence"]["ms"] == 50 and current["ms"] == 100
    assert not tracker.consume(right["id"])
    rows = tracker.update(scene(a, b), packet(3))
    returned = min(active(rows), key=lambda r: r["box"][0])
    assert returned["event"] == "appeared" and returned["id"] != left["id"]
    assert returned["first_ms"] == 150 and not returned["consumed"]
    assert not tracker.consume(returned["id"], now_ms=271)
    assert tracker.consume(returned["id"], now_ms=160)


def test_ocr_recheck_and_preparation_transition_with_parent_anchor():
    a, b = ("Before", 120, 72), ("Prompt", 120, 72)
    tracker = VisualSignals(["Prompt"], ["Before"])
    before = tracker.update(scene(a), packet(1, a))[0]
    assert before["phase"] == "preparation"
    state = packet(2, b)
    state["objects"].append(dict(id=40, box=[90, 50, 251, 126], text="", status="tracked"))
    old = deepcopy(state)
    rows = tracker.update(scene(b), state)
    assert state == old
    assert len(rows) == 2
    assert next(r for r in rows if r["id"] == before["id"])["event"] == "disappeared"
    signal = active(rows)[0]
    assert signal["preparation_id"] == before["id"]
    assert signal["anchor"] == [90, 50, 251, 126]
    assert signal["box"] == [120, 72, 216, 106]
    assert tracker.consume(signal["id"])
    signal["evidence"]["ms"] = 99
    signal["box"][0] = 23
    moved = ("Prompt", 123, 71)
    after = tracker.update(scene(moved), packet(3))[0]
    assert after["event"] == "continued" and after["consumed"] and after["id"] == signal["id"]
    assert after["evidence"]["ms"] == 100 and after["box"][0] == 123


@pytest.mark.parametrize("cause", ["epoch", "stream", "gap", "missing", "resize", "baseline"])
def test_discontinuity_clears_samples_and_ids(cause):
    a = ("Prompt", 123, 71)
    tracker = VisualSignals("Prompt")
    first = tracker.update(scene(a), packet(1, a))[0]
    frame = scene(a, shape=(240, 640) if cause == "resize" else (212, 640))
    attrs = {
        "epoch": dict(epoch=2),
        "stream": dict(stream="new"),
        "gap": dict(ms=500),
        "missing": dict(seq=4),
        "resize": {},
        "baseline": dict(phase="baseline"),
    }[cause]
    state = packet(2)
    state.update(attrs)
    rows = tracker.update(frame, state)
    assert len(rows) == 1 and rows[0]["event"] == "disappeared" and rows[0]["reason"] == "reset"
    assert not tracker.consume(first["id"])
    state.update(seq=state["seq"] + 1, ms=state["ms"] + 50, phase="quiet")
    assert tracker.update(frame, state) == []
    state.update(seq=state["seq"] + 1, ms=state["ms"] + 50, objects=packet(1, a)["objects"])
    assert tracker.update(frame, state) == []


def test_pixels_do_not_extend_ocr_lifetime_and_stale_conflicts_fail_closed():
    a = ("Prompt", 123, 71)
    tracker = VisualSignals("Prompt", ttl_ms=120)
    tracker.update(scene(a), packet(1, a))
    assert len(active(tracker.update(scene(a), packet(2)))) == 1
    conflict = packet(3, ("Other", 123, 71))
    assert not active(tracker.update(scene(a), conflict))
    assert not tracker.update(scene(a), packet(4))
    assert tracker.update(scene(a), packet(5, a))[0]["event"] == "appeared"


def test_only_confirmed_exact_ocr_on_nonflat_pixels_can_teach():
    a = ("Prompt", 123, 71)
    for mutation in ("missing", "flat", "future", "weak", "ambiguous", "substring", "label_only"):
        state = packet(1, a)
        item = state["objects"][0]
        if mutation == "missing":
            item["evidence"] = {}
        if mutation == "future":
            item["evidence"]["text"]["seq"] = 3
        if mutation == "weak":
            item["confidence"] = 0.5
        if mutation == "ambiguous":
            item["status"] = "ambiguous"
        if mutation == "substring":
            item["text"] = "Wait until Prompt appears"
        if mutation == "label_only":
            item["label"] = item.pop("text")
        tracker = VisualSignals("Prompt")
        assert tracker.update(scene() if mutation == "flat" else scene(a), state) == []
        assert tracker.update(scene(a), packet(2)) == []


def test_unicode_case_and_late_confirmed_source_are_recorded():
    a = ("Prompt", 123, 71)
    tracker = VisualSignals("prompt")
    current = packet(3, a)
    obj = current["objects"][0]
    obj["text"] = " Ｐｒｏｍｐｔ "
    obj["evidence"]["text"] = dict(seq=1, ms=50)
    row = tracker.update(scene(a), current)[0]
    assert row["first_ms"] == 50 and row["ms"] == 150 and row["phrase"] == "prompt"
    assert row["evidence"] == dict(source="ocr", object_id=0, seq=1, ms=50)
    assert tracker.update(scene(a), packet(4, a))[0]["evidence"]["seq"] == 4


def test_invalid_or_ambiguous_configuration():
    with pytest.raises(ValueError):
        VisualSignals("  ")
    with pytest.raises(ValueError):
        VisualSignals("Cue", preparation="CUE")
    with pytest.raises(ValueError):
        VisualSignals("Example", ttl_ms=0)


def test_projected_text_rows_can_teach_without_their_own_joined_caption_vetoing():
    cue, other = ("Prompt", 44, 33), ("Note", 44, 77)
    image = scene(cue, other)
    state = packet(1, cue, other)
    state["objects"] = [
        dict(
            id=8,
            status="moved",
            text="Prompt Note",
            box=[25, 17, 175, 134],
            text_rows=state["objects"],
            evidence={"moving_text": dict(seq=1, ms=50)},
        )
    ]
    signals = VisualSignals("Prompt")
    row = signals.update(image, state)[0]
    assert row["anchor"] == [25, 17, 175, 134]
    assert row["box"] == [44, 33, 140, 67]
    assert row["evidence"]["object_id"] == 8


def test_conflicting_templates_abstain_when_ocr_goes_away():
    a, b = ("Prompt", 44, 33), ("Prompt", 280, 33)
    image = scene(a, b)
    signals = VisualSignals("Prompt", "Before")
    # Direct OCR disagrees about two indistinguishable crops.
    first = signals.update(image, packet(1, a, ("Before", 280, 33)))
    assert len(first) == 2
    assert not active(signals.update(image, packet(2)))


def test_full_frame_thumbnail_verification_finds_multiple_shifted_boxes():
    a, b = ("Prompt", 110, 107), ("Before", 710, 304)
    signals = VisualSignals("Prompt", "Before")
    signals.update(scene(a, b, shape=(800, 1280)), packet(1, a, b))
    moved = [("Prompt", 112, 109), ("Before", 712, 306), ("Prompt", 967, 340)]
    found = signals.update(scene(*moved, shape=(800, 1280)), packet(2))
    assert sorted((r["phrase"], *r["box"][:2]) for r in active(found)) == sorted(moved)
    assert [r["event"] for r in found].count("continued") == 2
    assert [r["event"] for r in found].count("appeared") == 1
