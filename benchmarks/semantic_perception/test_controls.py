"""Synthetic surfaces only. All text evidence is constructed locally for these tests."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.controls import analyze_controls


def screen():
    return np.full((420, 640, 3), 32, dtype=np.uint8)


def caption(im, identity, text, x, y):
    (w, h), _ = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.56, 1)
    cv.putText(im, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.56, (241, 239, 240), 1, cv.LINE_AA)
    return dict(id=identity, text=text, box=[x - 1, y - h - 2, x + w + 1, y + 4])


def scene(dx=0, dy=0, selected=1, vertical=False):
    im = screen()
    objs = []
    for i, label in enumerate(("Vega", "Zeta", "Rho")):
        x = dx + 44 + (0 if vertical else i * 117)
        y = dy + 62 + (i * 84 if vertical else 0)
        cv.rectangle(im, (x, y), (x + 97, y + 55), (130 + i * 17, 80, 127), -1)
        if i == selected:
            cv.rectangle(im, (x, y), (x + 97, y + 55), (247, 239, 209), 3)
        objs.append(dict(id=i + 1, box=[x, y, x + 98, y + 56]))
        objs.append(caption(im, i + 11, label, x + 25, y + 34))
    x, y = dx + 412, dy + 125
    cv.rectangle(im, (x, y), (x + 183, y + 151), (61, 54, 49), -1)
    objs.append(caption(im, 21, "Choose", x + 12, y + 32))
    objs.append(caption(im, 22, "the next", x + 12, y + 54))
    objs.append(caption(im, 23, "Vega", x + 12, y + 76))
    return im, objs


@pytest.mark.parametrize(
    "dx,dy,vertical,invert", [(0, 0, False, False), (9, 44, False, True), (30, 10, True, False), (0, 36, True, True)]
)
def test_geometry_disambiguates_a_repeated_word(dx, dy, vertical, invert):
    im, objs = scene(dx, dy, vertical=vertical)
    if invert:
        im = 255 - im
    before = deepcopy(objs)
    result = analyze_controls(im, objs)
    assert objs == before
    labels = {o["text"]: o for o in result["controls"] if o["text"]}
    assert labels["Vega"]["id"] == 1 and labels["Vega"]["text_ids"] == [11]
    assert labels["Zeta"]["selected"] is True and labels["Rho"]["selected"] is False
    assert len(labels["Rho"]["siblings"]) == 2
    assert labels["Vega"]["group"] == labels["Zeta"]["group"]
    assert any(p["text"] == "Choose the next Vega" and p["region"] is not None for p in result["paragraphs"])


@pytest.mark.parametrize("vertical,invert", [(False, False), (True, True)])
@pytest.mark.parametrize("case", ["complete", "broken", "rival", "other"])
def test_all_four_sides_must_disambiguate_similar_edge_contrast(case, vertical, invert):
    im, objects = scene(selected=None, vertical=vertical)
    for member in (1, 2, 3):
        x, y, r, b = next(o["box"] for o in objects if o["id"] == member)
        color = (130 + 17 * (member - 1), 80, 127)
        points = [(x, y), (r - 1, y), (r - 1, b - 1), (x, b - 1)]
        for edge in range(4):
            contrast = 5
            if member == 2:
                contrast = 12 if case == "broken" and edge == 3 else (40, 49, 45, 52)[edge]
            if member == 1:
                contrast = 42 if case == "rival" or edge != 2 else 10
            if member == 3 and case == "other":
                contrast = 44
            cv.line(im, points[edge], points[(edge + 1) % 4], tuple(v + contrast for v in color), 2)
    result = analyze_controls(255 - im if invert else im, objects)
    if case == "complete":
        assert [c["id"] for c in result["controls"] if c["selected"]] == [2]
    else:
        assert all(c["selected"] is None for c in result["controls"])


def test_unmarked_siblings_have_unknown_selection():
    im, objs = scene(selected=None)
    layout = analyze_controls(im, objs)
    assert len(layout["controls"]) >= 3
    assert all(o["selected"] is None for o in layout["controls"])


def test_thick_outline_keeps_its_sibling_contrast_after_scaling():
    im, objs = scene()
    for obj in objs:
        obj["box"] = [v * 2 for v in obj["box"]]
    report = analyze_controls(cv.resize(im, None, fx=2, fy=2), objs)
    (selected,) = [obj for obj in report["controls"] if obj["selected"]]
    assert selected["id"] == 2


def test_conflicting_same_site_ocr_is_not_an_action_label():
    im, objs = scene()
    objs.append(dict(objs[1], id=220, text="Wrong"))
    rows = analyze_controls(im, objs)
    assert not any(o["text"] in ("Wrong", "Vega") for o in rows["controls"])


def test_duplicate_observations_merge_without_losing_provenance():
    im, objs = scene()
    objs.extend([dict(objs[1], id=200), dict(objs[-1], id=201)])
    rows = analyze_controls(im, objs)
    (label,) = [o for o in rows["controls"] if o["text"] == "Vega"]
    assert label["text_ids"] == [11, 200] and label["id"] == 1
    assert any(p["text"] == "Choose the next Vega" and p["text_ids"] == [21, 22, 23, 201] for p in rows["paragraphs"])


def test_adjacent_caption_does_not_become_target():
    im = screen()
    objs = []
    for i, label in enumerate(("Up", "Down", "Next")):
        x = 82 + i * 105
        cv.rectangle(im, (x, 180), (x + 72, 252), (126, 116, 60), -1)
        cv.circle(im, (x + 36, 216), 8, (180, 224, 195), -1)
        objs.append(caption(im, 60 + i, label, x + 20, 271))
        if i != 1:
            objs.append(dict(id=120 + i, box=[x, 180, x + 73, 253]))
    labels = {o["text"]: o for o in analyze_controls(im, objs)["controls"]}
    assert labels["Up"]["id"] == 120
    assert labels["Down"]["id"] is None and labels["Down"]["text_ids"] == [61]
    assert labels["Next"]["caption_source"] == "adjacent"


def test_single_capsule_can_use_an_interior_caption_id():
    im = screen()
    cv.rectangle(im, (201, 240), (382, 307), (84, 166, 228), -1)
    obj = caption(im, 33, "Continue", 244, 280)
    rows = analyze_controls(im, [obj])
    (match,) = [o for o in rows["controls"] if o["text"] == "Continue"]
    assert match["id"] == 33 and match["group"] is None


def test_inline_ocr_tokens_reassemble_inside_one_surface():
    im = screen()
    cv.rectangle(im, (118, 155), (323, 218), (180, 105, 88), -1)
    rows = [caption(im, 101, "Try", 159, 193), caption(im, 102, "again", 196, 193)]
    layout = analyze_controls(im, list(reversed(rows)))
    (match,) = [o for o in layout["controls"] if o["text"] == "Try again"]
    assert match["text_ids"] == [101, 102]


def test_raw_text_alone_is_not_a_control():
    im = screen()
    objs = [caption(im, 35, "Go", 200, 136), caption(im, 36, "forward", 200, 160)]
    layout = analyze_controls(im, objs)
    assert not any(o["id"] in (35, 36) for o in layout["controls"])
    assert any(o["text"] == "Go forward" for o in layout["paragraphs"])


def test_ambiguous_or_out_of_bounds_observations_do_not_create_targets():
    im, objs = scene()
    invalid = [dict(o, status="ambiguous") for o in objs]
    invalid.append(dict(id=43, box=[-5, 0, 36, 60], text="a"))
    report = analyze_controls(im, invalid)
    assert not any(o["id"] is not None for o in report["controls"])
    assert not report["paragraphs"]
