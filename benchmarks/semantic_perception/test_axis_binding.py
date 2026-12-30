"""In-memory timetables with varying orientation, spacing, typography and marks."""

from copy import deepcopy
import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.axis_binding import bind_axes, match_tag
from freefall.perception.slot_grid import measure


def draw_mark(im, box, tone, glyph):
    x, y, r, b = box
    im[y:b, x:r] = tone
    u, v = (x + r) // 2, (y + b) // 2
    radius = min(b - y, r - x) // 4
    ink = (245, 242, 211)
    if glyph == "disc":
        cv.circle(im, (u, v), radius, ink, -1)
    elif glyph == "cross":
        cv.line(im, (u, v - radius), (u, v + radius), ink, 3)
        cv.line(im, (u - radius, v), (u + radius, v), ink, 3)
    elif glyph == "diamond":
        cv.fillConvexPoly(im, np.array([(u - radius, v), (u, v - radius), (u + radius, v), (u, v + radius)]), ink)


PAINT = [(61, 125, 183), (109, 48, 17), (125, 187, 28)]


def board(times=("23:15", "23:45", "00:15", "00:45"), colors=PAINT, glyphs=()):
    page = np.full((len(times) * 72 + 160, len(colors) * 123 + 200, 3), 244, np.uint8)
    objects = []
    for i, stamp in enumerate(times):
        y = 99 + i * 72
        cv.putText(page, stamp, (34, y + 36), 0, 0.8, (41, 29, 34), 2)
        objects.append(dict(box=[32, y + 14, 111, y + 42], text=stamp, status="tracked"))
        for j, color in enumerate(colors):
            x = 132 + 123 * j
            if not i:
                draw_mark(page, (x, 36, x + 104, 80), color, glyphs[j] if glyphs else None)
            cv.rectangle(page, (x, y), (x + 103, y + 54), (35, 63, 85), 2)
    return page, objects


def sample(color, glyph=None):
    page = np.full((100, 130, 3), 211, np.uint8)
    box = [24, 18, 108, 78]
    draw_mark(page, box, color, glyph)
    return page, box


def test_tag_matcher_describes_each_header_once_per_frame(monkeypatch):
    from freefall.perception import axis_binding as ab

    page, rows = board(glyphs=["cross", "diamond", "disc"])
    axes = bind_axes(page, measure(page), rows)
    describe = ab._describe
    reads = []

    def count(im, box):
        if im is page:
            reads.append(tuple(box))
        return describe(im, box)

    monkeypatch.setattr(ab, "_describe", count)
    matcher = ab.TagMatcher(page, axes)
    for _ in range(3):
        for index, glyph in enumerate(["cross", "diamond", "disc"]):
            assert matcher(*sample(PAINT[index], glyph)) == index
    assert reads == list(map(tuple, axes["tag_boxes"]))
    for box in axes["tag_boxes"]:
        x, y, r, b = box
        page[y:b, x:r] = 244
    assert ab.TagMatcher(page, axes)(*sample(PAINT[0], "cross")) is None
    assert ab.TagMatcher(page, dict(status="unknown"))(*sample(PAINT[1])) is None


@pytest.mark.parametrize("transpose", [False, True])
def test_gradual_shading_with_visible_margins_does_not_replace_an_inner_tag(transpose):
    image = np.zeros((80, 380, 3), np.uint8)
    boxes = [[10, 10, 180, 70], [210, 10, 370, 70]]
    for box, glyph in zip(boxes, ("cross", "disc")):
        draw_mark(image, box, PAINT[0], glyph)
        x, y, r, b = box
        cell = image[y:b, x:r]
        cell[cell[:, :, 0] > 200] = np.array(PAINT[0]) + 31
        delta = np.linspace(27, -27, b - y)[:, None, None]
        cell[:] = np.clip(cell + delta, 0, 255)
    if transpose:
        image = image.transpose(1, 0, 2).copy()
        boxes = [[y, x, b, r] for x, y, r, b in boxes]
    axes = dict(status="observed", tag_boxes=boxes)
    for index, glyph in enumerate(("cross", "disc")):
        ref, rect = sample(PAINT[0], glyph)
        ref[ref[:, :, 0] > 220] = np.array(PAINT[0]) + 31
        if transpose:
            ref = ref.transpose(1, 0, 2).copy()
            x, y, r, b = rect
            rect = [y, x, b, r]
        assert match_tag(ref, rect, image, axes) == index
    assert match_tag(*sample(PAINT[0]), image, axes) is None


@pytest.mark.parametrize("transpose", [False, True])
def test_clock_and_tags_are_measured_in_visual_order_across_midnight(transpose):
    page, objects = board()
    if transpose:
        page = cv.transpose(page)
        for obj in objects:
            x, y, r, b = obj["box"]
            obj["box"] = [y, x, b, r]
    grid = measure(page)
    for sequence in grid["headers"].values():
        sequence.reverse()
    objects.reverse()
    saved = deepcopy(grid)
    axes = bind_axes(page, grid, objects)
    assert grid == saved and axes["status"] == "observed"
    assert axes["time_axis"] == ("col" if transpose else "row")
    assert axes["tag_axis"] == ("row" if transpose else "col")
    assert axes["times"] == ["23:15", "23:45", "00:15", "00:45"]
    assert axes["step_minutes"] == 30 and axes["repaired_indices"] == []
    assert len(axes["tag_boxes"]) == len(PAINT)
    for i, color in enumerate(PAINT):
        assert match_tag(*sample(color), page, axes) == i
    json.dumps(axes, allow_nan=False)


@pytest.mark.parametrize("reading", ["2?:45", "23:4S", "２３：４５", "2345", "23:_5"])
def test_repair_requires_compatible_characters_and_independent_anchors(reading):
    image, objects = board()
    objects[1]["text"] = reading
    result = bind_axes(image, measure(image), objects)
    assert result["times"][1] == "23:45"
    assert result["repaired_indices"] == ([] if reading == "２３：４５" else [1])


@pytest.mark.parametrize("reading", ["2?:15", "23:44", "23:60", "24:45", "2?:4?", "", "23.45", "number 2345"])
def test_inconsistent_digit_or_missing_information_abstains(reading):
    image, objects = board()
    objects[1]["text"] = reading
    axes = bind_axes(image, measure(image), objects)
    assert axes["status"] != "observed" and not axes["times"]
    assert match_tag(*sample(PAINT[1]), image, axes) is None


def test_two_boxes_with_one_literal_are_not_enough():
    image, objects = board(("8:00", "9:30"))
    grid = measure(image)
    assert bind_axes(image, grid, objects)["times"] == ["08:00", "09:30"]
    objects[1]["text"] = "9:3O"
    assert bind_axes(image, grid, objects)["status"] == "unknown"
    assert bind_axes(image, grid)["status"] == "unknown"


@pytest.mark.parametrize("times", [("04:00", "04:00"), ("01:00", "18:00", "11:00"), ("01:00", "02:00", "04:00")])
def test_repeated_time_nonuniform_and_multiple_days_are_not_accepted(times):
    page, objects = board(times)
    assert bind_axes(page, measure(page), objects)["status"] != "observed"


def test_ocr_must_belong_to_a_single_visible_header():
    page, objects = board()
    grid = measure(page)
    outside = dict(text="13:31", box=[40, 15, 92, 40])
    repeated = dict(objects[0])
    assert bind_axes(page, grid, [outside, repeated, *objects])["status"] == "observed"
    assert bind_axes(page, grid, [dict(repeated, text="13:31"), *objects])["status"] == "ambiguous"
    assert bind_axes(page, grid, [dict(repeated, status="missing"), *objects[1:]])["status"] == "unknown"
    assert bind_axes(page, grid, [dict(repeated, confidence=0.2), *objects[1:]])["status"] == "unknown"
    x, y, r, b = grid["headers"]["row"][0]
    page[y:b, x:r] = 0
    assert bind_axes(page, grid, objects)["status"] == "unknown"
    grid["header_status"]["row"] = "ambiguous"
    assert bind_axes(page, grid, objects)["status"] == "ambiguous"


def test_competing_axes_have_no_arbitrary_direction():
    page, objects = board()
    grid = measure(page)
    for i, box in enumerate(grid["headers"]["col"]):
        x, y, r, b = box
        cv.putText(page, f"0{i}:00", (x + 10, b - 10), 0, 0.7, (250, 245, 250), 2)
        objects.append(dict(box=box, text=f"0{i}:00"))
    assert bind_axes(page, grid, objects)["status"] == "ambiguous"


def test_ambiguous_color_needs_unique_visual_support():
    colors = [PAINT[0]] * 3
    glyphs = ["diamond", "cross", "disc"]
    page, objects = board(colors=colors, glyphs=glyphs)
    axes = bind_axes(page, measure(page), objects)
    assert axes["status"] == "observed"
    assert match_tag(*sample(colors[0]), page, axes) is None
    assert match_tag(*sample(colors[0], "cross"), page, axes) == 1
    for index in (0, 2):
        draw_mark(page, axes["tag_boxes"][index], colors[index], "cross")
    assert match_tag(*sample(colors[0], "cross"), page, axes) is None


def test_disagreement_between_fill_and_symbol_or_invalid_box_is_not_a_match():
    page, objects = board(glyphs=["cross", "disc", "diamond"])
    axes = bind_axes(page, measure(page), objects)
    assert match_tag(*sample(PAINT[0], "disc"), page, axes) is None
    assert match_tag(*sample((17, 221, 10)), page, axes) is None
    assert match_tag(page, [0, 0, 1, 1], page, axes) is None
    assert match_tag(page, [-1, 10, 11, 14], page, axes) is None
    assert match_tag(*sample(PAINT[2]), page, dict(axes, tag_boxes=axes["tag_boxes"] + [None])) is None


def test_vanished_swatch_invalidates_prior_binding_and_cannot_rebind():
    page, objects = board()
    grid = measure(page)
    axes = bind_axes(page, grid, objects)
    assert axes["status"] == "observed"
    x, y, r, b = axes["tag_boxes"][1]
    page[y - 4 : b + 4, x - 4 : r + 4] = 244
    assert bind_axes(page, grid, objects)["status"] == "unknown"
    assert match_tag(*sample(PAINT[0]), page, axes) is None


def test_overlapping_headers_never_reuse_one_box():
    page, objects = board()
    grid = measure(page)
    grid["headers"]["row"][1] = grid["headers"]["row"][0]
    assert bind_axes(page, grid, objects)["status"] == "ambiguous"
