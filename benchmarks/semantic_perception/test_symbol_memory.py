"""Synthetic observations. No recorded task inputs, annotations or model calls."""

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.symbol_memory import SymbolMemory, spanning_stroke


def scene(*items, backing=(184, 110, 82), ink=(18, 220, 238)):
    frame = np.full((300, 520, 3), 44, np.uint8)
    boxes = []
    for x, y, radius, glyph in items:
        cv.circle(frame, (x, y), radius, backing, -1, cv.LINE_AA)
        d = radius // 2
        if glyph == "bar":
            cv.rectangle(frame, (x - d, y - d // 3), (x + d, y + d // 3), ink, -1)
        if glyph == "stem":
            cv.rectangle(frame, (x - d // 3, y - d), (x + d // 3, y + d), ink, -1)
        if glyph == "ring":
            cv.circle(frame, (x, y), d, ink, max(2, d // 3))
        boxes.append((x - radius, y - radius, x + radius, y + radius))
    return frame, boxes


def test_retrieve_after_reorder_scale_and_interruption():
    memory = SymbolMemory()
    first, boxes = scene((70, 140, 42, "bar"), (266, 140, 42, "stem"))
    saved = memory.remember(first, 0, 0, 1, boxes)
    first[:] = 0  # capture buffers are reusable
    saved["symbols"][0]["box"] = ()
    last, options = scene((136, 72, 30, "stem"), (86, 210, 30, "bar"), (400, 100, 30, "ring"))
    rows = memory.match(last, 48_000, 0, 801, options)["matches"]
    assert [row["status"] for row in rows] == ["matched", "matched"]
    assert [row["source"]["box"] for row in rows] == boxes
    assert [row["box"] for row in rows] == [options[1], options[0]]


def test_auto_proposals_and_repeated_references_are_independent():
    memory = SymbolMemory()
    for seq, size in enumerate((45, 27)):
        frame, _ = scene((260, 160, size, "bar"))
        assert memory.remember(frame, seq * 50, 3, seq)["symbols"]
    current, _ = scene((124, 170, 35, "stem"), (383, 95, 35, "bar"))
    rows = memory.match(current, 1200, 3, 18)["matches"]
    matched = [r for r in rows if r["status"] == "matched"]
    assert {r["source"]["seq"] for r in matched} == {0, 1}
    for row in matched:
        x, y, r, b = row["box"]
        assert ((x + r) / 2, (y + b) / 2) == pytest.approx((383, 95), abs=2)


def test_appearance_delta_is_measured_on_a_matching_glyph():
    memory = SymbolMemory()
    old, boxes = scene((133, 117, 42, "ring"))
    memory.remember(old, 0, 4, 1, boxes)
    new, options = scene((200, 106, 42, "ring"), backing=(40, 190, 150), ink=(254, 36, 7))
    row = memory.match(new, 900, 4, 2, options)["matches"][0]
    assert row["status"] == "matched"
    assert row["tone_delta"] == pytest.approx([-144, 80, 68], abs=1)


@pytest.mark.parametrize(
    "glyphs,reason", [(("stem",), "weak"), (("",), "weak"), ((), "weak"), (("bar", "bar"), "ambiguous")]
)
def test_reject_missing_plain_different_and_identical_alternatives(glyphs, reason):
    memory = SymbolMemory()
    src, boxes = scene((200, 106, 42, "bar"))
    memory.remember(src, 0, 0, 1, boxes)
    image, choices = scene(*[(80 + 125 * i, 120, 42, glyph) for i, glyph in enumerate(glyphs)])
    row = memory.match(image, 120, 0, 2, choices)["matches"][0]
    assert row["status"] == reason
    assert row["box"] is None and row["tone_delta"] is None


@pytest.mark.parametrize("ms,epoch,seq", [(500, 0, 7), (250, 1, 7), (150, 0, 1), (95, 0, 7)])
def test_expiration_new_surface_and_nonmonotonic_samples_clear_memory(ms, epoch, seq):
    memory = SymbolMemory(ttl_ms=400)
    image, boxes = scene((84, 80, 36, "ring"))
    memory.remember(image, 100, 0, 1, boxes)
    assert not memory.match(image, ms, epoch, seq, boxes)["matches"]
    assert not memory.match(image, ms + 10, epoch, seq + 1, boxes)["matches"]


def test_capacity_does_not_turn_an_ambiguous_query_into_a_match():
    memory = SymbolMemory(capacity=1)
    image, boxes = scene((125, 70, 42, "stem"), (325, 70, 42, "stem"))
    assert memory.remember(image, 0, 0, 0, boxes)["status"] == "overflow"
    assert memory.remember(image, 20, 0, 1, boxes[:1])["symbols"]
    assert memory.match(image, 40, 0, 2, boxes) == dict(status="overflow", matches=[])
    memory.reset()
    assert not memory.match(image, 60, 0, 3, boxes[:1])["matches"]


@pytest.mark.parametrize("box", [(0, -1, 25, 36), (10, 10, 10, 22), (2.4, 8, 22, 28)])
def test_invalid_region_rejected(box):
    with pytest.raises(ValueError):
        SymbolMemory().remember(scene()[0], 0, 0, 0, [box])


def test_spanning_stroke_is_visual_evidence_and_rejects_an_underline():
    image = np.full((100, 240, 3), 226, np.uint8)
    box = (25, 25, 210, 66)
    cv.putText(image, "ABC 123", (26, 61), cv.FONT_HERSHEY_SIMPLEX, 1.45, (35, 35, 35), 2)
    assert spanning_stroke(image, box) is None
    cv.line(image, (18, 70), (225, 70), (220, 88, 116), 3)
    assert spanning_stroke(image, box) is None
    cv.line(image, (18, 60), (225, 31), (93, 162, 32), 3)
    assert spanning_stroke(image, box)["coverage"] > 0.9
