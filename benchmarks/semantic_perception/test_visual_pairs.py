"""Synthetic geometry only. No capture, models or interaction."""

from copy import deepcopy
import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.visual_pairs import visual_pairs


def canvas():
    return np.full((220, 470, 3), 43, np.uint8)


def tile(im, x, y, n, *, invert=False, border=0, flip=False, hole=False, blank=False):
    block = im[y : y + n, x : x + n]
    bg, ink = ((210, 165, 200), (78, 65, 80)) if invert else ((25, 54, 100), (220, 251, 220))
    block[:] = bg
    if border:
        cv.rectangle(block, (2, 2), (n - 3, n - 3), (115, 168, 108), border)
    if not blank:
        points = np.asarray([(2, 3), (6, 3), (6, 2), (10, 6), (6, 10), (6, 8), (2, 8)])
        if flip:
            points[:, 0] = 12 - points[:, 0]
        cv.fillPoly(block, [np.rint(points * n / 12).astype(np.int32)], ink, lineType=cv.LINE_AA)
        if hole:
            cv.circle(block, (n // 2, n // 2), n // 10, bg, -1)
    return [x, y, x + n, y + n]


def test_geometry_survives_scale_contrast_background_and_frame_with_evidence():
    image = canvas()
    a = tile(image, 20, 76, 60, border=2)
    b = tile(image, 174, 13, 112, invert=True, border=4)
    c = tile(image, 322, 106, 88, flip=True)
    objects = [dict(id=i, box=box, status="observed") for i, box in zip((19, 3, 4), (a, b, c))]
    old_image, old_objects = image.copy(), deepcopy(objects)
    report = visual_pairs(image, objects)
    assert np.array_equal(image, old_image) and objects == old_objects
    assert report["unknown"] == [4] and not report["ambiguous"]
    (pair,) = report["matches"]
    assert pair["ids"] == [19, 3] and pair["boxes"] == [a, b]
    assert pair["strong"] and min(pair["evidence"]["coverage"]) >= 0.96
    for outer, inner in zip(pair["boxes"], pair["glyph_boxes"]):
        assert outer[0] < inner[0] < inner[2] < outer[2]
        assert outer[1] < inner[1] < inner[3] < outer[3]
    json.dumps(report, allow_nan=False)


def test_three_identical_symbols_remain_ambiguous():
    image = canvas()
    boxes = [tile(image, 30 + 120 * i, 61, 80, invert=i == 2) for i in range(3)]
    report = visual_pairs(image, boxes)
    (group,) = report["ambiguous"]
    assert group["ids"] == [0, 1, 2] and len(group["pairs"]) == 3
    assert not report["matches"] and not report["unknown"]
    limited = visual_pairs(image, boxes, limit=2)
    assert not limited["matches"] and limited["ambiguous"][0]["reason"] == "truncated"


def test_independent_scales_beyond_thumbnail_size():
    image = canvas()
    a = tile(image, 8, 50, 72)
    b = tile(image, 164, 24, 150, invert=True)
    (pair,) = visual_pairs(image, [a, b])["matches"]
    assert pair["ids"] == [0, 1]


def test_broad_container_cannot_suppress_two_independent_objects():
    image = canvas()
    a, b = tile(image, 8, 8, 112, border=4), tile(image, 175, 8, 112, border=4)
    report = visual_pairs(image, [[3, 3, 296, 133], b, a])
    assert report["regions"][0]["status"] == "container"
    assert report["matches"][0]["ids"] == [1, 2]


def test_close_silhouettes_different_loops():
    image = canvas()
    for x, char in [(6, "S"), (106, "8")]:
        cv.putText(image, char, (x, 63), cv.FONT_HERSHEY_SIMPLEX, 1.7, (175, 238, 194), 2, cv.LINE_AA)
    report = visual_pairs(image, [[0, 0, 80, 81], [100, 0, 180, 81]])
    assert not report["matches"] and report["unknown"] == [0, 1]


def test_two_pairs_with_same_outer_contour_but_different_interior():
    image = canvas()
    boxes = [tile(image, 12 + 109 * i, 50, 88, hole=bool(i % 2), border=2) for i in range(4)]
    report = visual_pairs(image, boxes)
    assert [pair["ids"] for pair in report["matches"]] == [[0, 2], [1, 3]]
    assert not report["ambiguous"] and not report["unknown"]


def test_duplicate_proposals_and_blank_frames_cannot_match_each_other():
    image = canvas()
    box = tile(image, 12, 60, 84)
    empty = [tile(image, x, 60, 84, blank=True, border=2) for x in (125, 235)]
    report = visual_pairs(image, [box, box, [18, 66, 90, 138], *empty])
    assert report["unknown"] == list(range(5))
    assert not report["matches"] and not report["ambiguous"]
    assert [row["status"] for row in report["regions"]].count("duplicate") == 2


def test_optional_proposals_find_independent_regions():
    image = canvas()
    tile(image, 30, 41, 86, border=2)
    tile(image, 300, 93, 94, invert=True)
    report = visual_pairs(image)
    (pair,) = report["matches"]
    assert sorted(box[0] // 200 for box in pair["glyph_boxes"]) == [0, 1]
    assert not report["ambiguous"]


def test_round_decoration_does_not_mask_the_interior():
    image = canvas()
    boxes = [tile(image, x, 35, 100, hole=i == 2) for i, x in enumerate((12, 152, 312))]
    for x, y, _, _ in boxes[1:]:
        cv.circle(image, (x + 50, y + 50), 47, (185, 147, 105), 2)
    report = visual_pairs(image, boxes)
    assert report["matches"][0]["ids"] == [0, 1]
    assert report["unknown"] == [2]


def test_partial_corner_decorations_leave_a_unique_cross_group_match():
    image = canvas()
    reference = tile(image, 332, 27, 108, invert=True)
    group = []
    for i in range(3):
        x, y = 20 + i * 91, 107
        box = tile(image, x, y, 68, flip=i == 0, hole=i == 2)
        group.append(box)
        # Each crop clips a rounded frame into disconnected corner fragments.
        block = image[y : y + 68, x : x + 68]
        for u, v in ((0, 0), (67, 0), (0, 67), (67, 67)):
            cv.line(block, (abs(u - 10), v), (u, abs(v - 10)), (155, 199, 185), 2)
    report = visual_pairs(image, [*group, reference])
    (pair,) = report["matches"]
    assert pair["boxes"] == [group[1], reference]
    assert not report["ambiguous"]
    assert pair["glyph_boxes"][0][0] > group[1][0]


def test_symbol_at_multiple_sampling_resolutions():
    image = canvas()
    boxes = []
    for x, y, n in ((180, 60, 54), (5, 12, 162)):
        block = image[y : y + n, x : x + n]
        block[:] = (65, 158, 133)
        cv.ellipse(
            block, (n // 2, n // 2), (round(n * 0.21), round(n * 0.19)), 24, 0, 360, (227, 199, 208), -1, cv.LINE_AA
        )
        boxes.append([x, y, x + n, y + n])
    report = visual_pairs(image, boxes)
    assert len(report["matches"]) == 1 and not report["ambiguous"]


def test_invalid_stale_and_missing_evidence():
    image = canvas()
    a, b = tile(image, 15, 21, 72), tile(image, 190, 70, 72)
    report = visual_pairs(image, [a, dict(box=b, status="missing"), [-1, 0, 10, 10], a], limit=3)
    assert not report["matches"] and report["unknown"] == [0, 1, 2]
    assert report["dropped"] == 1
    assert not visual_pairs(image, [])["regions"]
    with pytest.raises(ValueError):
        visual_pairs(image, [dict(id=7, box=a), dict(id=7, box=b)])
    with pytest.raises(ValueError):
        visual_pairs(image, limit=0)
    with pytest.raises(ValueError):
        visual_pairs(image[:, :, 0])
