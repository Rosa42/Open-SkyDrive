"""Synthetic panel layouts. No application, device or recognition engine."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.workarea import analyze_workarea


def panel(im, box, color):
    x, y, r, b = box
    cv.rectangle(im, (x, y), (r - 1, b - 1), color, -1)


def board():
    im = np.full((480, 740, 3), 32, np.uint8)
    panel(im, [50, 34, 688, 427], (65, 77, 67))
    # A framed toolbar is separate from the drawing.
    panel(im, [490, 65, 660, 389], (31, 26, 15))
    for y in (85, 160, 235, 310):
        panel(im, [513, y, 637, y + 57], (176, 102, 67))
        cv.line(im, (553, y + 27), (594, y + 27), (213, 211, 216), 3)
    return im


def diagram():
    im = board()
    panel(im, [79, 65, 449, 390], (116, 145, 186))
    poly = np.array([(107, 240), (153, 140), (182, 240)], np.int32)
    cv.fillPoly(im, [poly], (240, 233, 210))
    cv.ellipse(im, (334, 201), (58, 25), 35, 0, 360, (96, 41, 58), -1)
    state = dict(
        stream="local",
        epoch=5,
        seq=94,
        ms=6610,
        expires_ms=6720,
        objects=[
            dict(id=4, box=[281, 162, 385, 242]),
            dict(id=8, box=[106, 140, 183, 241]),
            dict(id=14, box=[513, 85, 637, 142], text="Q"),
        ],
    )
    return im, state


def test_embedded_diagram_excludes_background_and_toolbar():
    im, state = diagram()
    original = im.copy()
    before = deepcopy(state)
    r = analyze_workarea(im, state)
    assert np.array_equal(original, im) and before == state
    assert r["box"] == pytest.approx([79, 65, 449, 390], abs=3)
    assert r["source"]["seq"] == 94 and r["reason"] == "observed" and not r["ambiguous"]
    assert {e["id"] for e in r["elements"]} == {4, 8}
    for e in r["elements"]:
        assert e["draggable"] and not e["control_like"] and not e["text_like"]
        assert 0 < e["compactness"] < 1 and 0 < e["fill"] < 1 and e["contrast"] > 0
        assert all(0 < v < 1 for v in e["relative"])
        assert e["text"] == "" and not e["text_ids"]
        if e["id"] == 4:
            assert e["center"] == pytest.approx([334, 201], abs=2)


@pytest.mark.parametrize("turn", [False, True])
def test_measure_dim_inset_when_its_edges_and_interior_stay_distinct(turn):
    im, _ = diagram()
    surface = im[65:390, 79:449]
    surface[(surface == [116, 145, 186]).all(axis=2)] = (78, 90, 80)
    if turn:
        im = cv.rotate(im, cv.ROTATE_90_CLOCKWISE)
    result = analyze_workarea(im, {})
    assert result["reason"] == "observed"
    assert result["box"] == pytest.approx([90, 79, 415, 449] if turn else [79, 65, 449, 390], abs=3)
    assert len(result["elements"]) == 2


@pytest.mark.parametrize("rotation", [cv.ROTATE_90_CLOCKWISE, cv.ROTATE_180, cv.ROTATE_90_COUNTERCLOCKWISE])
def test_rotation_and_appearance_change_need_no_template(rotation):
    im, _ = diagram()
    im = cv.rotate(255 - im, rotation)
    r = analyze_workarea(im, {})
    assert len(r["elements"]) == 2 and all(e["id"] is None for e in r["elements"])
    assert all(e["draggable"] and not e["text_like"] for e in r["elements"])
    x, y, u, v = r["box"]
    assert sorted([u - x, v - y]) == pytest.approx([325, 370], abs=4)


def test_repeated_visible_marks_are_not_a_single_caption():
    im = np.full((344, 544, 3), 26, np.uint8)
    panel(im, [47, 60, 472, 304], (92, 85, 161))
    for x, y in ((126, 180), (265, 125), (365, 233)):
        cv.circle(im, (x, y), 26, (31, 181, 239), -1)
    r = analyze_workarea(im, {})
    assert len(r["elements"]) == 3
    assert all(e["repeated"] and e["draggable"] and not e["text_like"] for e in r["elements"])


@pytest.mark.parametrize("with_ocr", [True, False])
def test_visual_lettering_does_not_require_reading_the_string(with_ocr):
    im = np.full((475, 644, 3), 51, np.uint8)
    panel(im, [82, 65, 500, 336], (219, 190, 169))
    (w, h), _ = cv.getTextSize("RIFT", 0, 1.35, 3)
    cv.putText(im, "RIFT", (118, 130), 0, 1.35, (36, 21, 60), 3, cv.LINE_AA)
    cv.rectangle(im, (341, 206), (439, 262), (126, 83, 34), -1)
    obj = dict(id=35, box=[117, 130 - h - 1, 118 + w + 1, 135], text="RIFT", status="observed")
    r = analyze_workarea(im, dict(objects=[obj] if with_ocr else []))
    assert len(r["elements"]) == 2
    line, shape = r["elements"]
    assert line["text_like"] and not shape["text_like"]
    assert line["text"] == ("RIFT" if with_ocr else "")
    assert line["text_ids"] == ([35] if with_ocr else [])
    assert shape["size"] == pytest.approx([99, 57], abs=3)


def test_ambiguous_panels_are_not_ranked_by_position():
    im = np.full((420, 740, 3), 16, np.uint8)
    for x in (46, 386):
        panel(im, [x, 59, x + 291, 328], (159, 82, 21))
        cv.ellipse(im, (x + 105, 165), (34, 47), 40, 0, 360, (199, 199, 182), -1)
    r = analyze_workarea(im, {})
    assert r["ambiguous"] and r["reason"] == "competing_surfaces" and r["box"] is None
    assert not r["elements"]


def test_empty_scene_toolbar_and_mismatched_geometry():
    for im in (board(), np.full((413, 603, 3), 102, np.uint8)):
        r = analyze_workarea(im, {})
        assert r["box"] is None and not r["elements"]
    im, state = diagram()
    state["width"] = im.shape[1] - 1
    assert analyze_workarea(im, state)["reason"] == "size_mismatch"


def test_a_solid_rectangular_element_is_not_a_nested_workspace():
    im = np.full((460, 760, 3), 31, np.uint8)
    panel(im, [127, 55, 620, 370], (152, 73, 92))
    panel(im, [197, 110, 479, 230], (58, 42, 24))
    r = analyze_workarea(im, {})
    assert r["box"] == pytest.approx([127, 55, 620, 370], abs=3)
    assert len(r["elements"]) == 1 and r["elements"][0]["draggable"]
    assert r["elements"][0]["box"] == pytest.approx([197, 110, 479, 230], abs=3)


def test_single_labeled_button_and_text_panel_are_not_workspaces():
    im = np.full((460, 760, 3), 31, np.uint8)
    panel(im, [126, 132, 470, 214], (145, 123, 72))
    cv.putText(im, "Enter", (237, 185), 0, 1.1, (240, 215, 230), 2, cv.LINE_AA)
    assert analyze_workarea(im, {})["box"] is None
    im.fill(31)
    panel(im, [78, 62, 543, 298], (62, 84, 102))
    for j, s in enumerate(("Find a value", "then change", "the setting")):
        cv.putText(im, s, (123, 122 + j * 41), 0, 1, (226, 226, 226), 2, cv.LINE_AA)
    assert analyze_workarea(im, {})["box"] is None
