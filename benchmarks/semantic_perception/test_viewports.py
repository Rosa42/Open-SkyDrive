"""Small generated split-screen scenes and hand-created OCR packets."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.viewports import analyze_views


def photo(im, box, index, title, objects, base=None):
    x, y, r, b = box
    pane = im[y:b, x:r]
    w, h = r - x, b - y
    pane[:] = base or [(58, 78, 102), (216, 164, 139), (119, 73, 47), (175, 184, 168)][index]
    cv.ellipse(pane, (w // 2, h // 2), (w // 4, h // 5), 15 + index * 20, 0, 360, (61, 32, 160), -1)
    polygon = np.array([(w // 10, h * 4 // 5), (w * 3 // 4, h // 3), (w * 7 // 8, h * 7 // 8)], np.int32)
    cv.fillPoly(pane, [polygon], (238, 235, 188))
    if title:
        (tw, th), _ = cv.getTextSize(title, 0, 0.47, 1)
        cv.rectangle(pane, (8, 6), (tw + 21, th + 16), (29, 29, 35), -1)
        cv.putText(pane, title, (14, th + 10), 0, 0.47, (230, 230, 234), 1, cv.LINE_AA)
        objects.append(dict(id=41 + index, box=[x + 12, y + 8, x + tw + 16, y + th + 13], text=title))


def scene(stacked=False):
    im = np.full((397, 604, 3), 13, np.uint8)
    boxes = [[47, 26, 550, 185], [47, 185, 550, 366]] if stacked else [[47, 26, 357, 366], [357, 26, 550, 366]]
    objects = []
    for i, box in enumerate(boxes):
        photo(im, box, i, ("North", "West")[i], objects)
    return im, dict(width=604, height=397, seq=5, epoch=1, objects=objects), boxes


@pytest.mark.parametrize("stacked,invert", [(False, False), (True, True)])
def test_pair_with_ocr_and_margins(stacked, invert):
    im, state, boxes = scene(stacked)
    if invert:
        im = 255 - im
    before = deepcopy(state)
    original = im.copy()
    r = analyze_views(im, state)
    assert np.array_equal(original, im) and before == state
    assert len(r["views"]) == 2 and r["source"]["seq"] == 5
    for i, (view, box) in enumerate(zip(r["views"], boxes)):
        assert view["box"] == pytest.approx(box, abs=3)
        assert view["title"] == state["objects"][i]["text"] and view["title_box"] == state["objects"][i]["box"]
        assert len(view["labels"]) == 1 and view["labels"][0]["text_ids"] == [41 + i]


def test_layout_with_perpendicular_splits_and_partial_ocr():
    im = np.full((409, 638, 3), 22, np.uint8)
    boxes = [[0, 0, 246, 203], [0, 203, 246, 409], [246, 0, 638, 409]]
    objects = []
    for i, b in enumerate(boxes):
        photo(im, b, i, ("Wind", "Lake", "Creek")[i], objects)
    objects[1]["status"] = "ambiguous"
    objects.append(dict(id=91, box=[224, 188, 282, 213], text="spanning"))
    r = analyze_views(im, dict(objects=objects))
    assert len(r["views"]) == 3
    for i, box in enumerate(boxes):
        view = next(v for v in r["views"] if v["box"] == pytest.approx(box, abs=3))
        assert view["title"] == (None if i == 1 else objects[i]["text"])
    assert all(label["text"] != "spanning" for v in r["views"] for label in v["labels"])


def test_short_seam_needs_both_edges_and_repeated_badges():
    im = np.full((413, 378, 3), 210, np.uint8)
    objects = []
    for i, box in enumerate(([0, 0, 378, 204], [0, 204, 378, 413])):
        photo(im, box, i, ("Rank", "Flux")[i], objects, base=(219, 198, 171))
    # The two panes share a background across most of the boundary.
    for start, end in ((0, 38), (340, 378)):
        im[165:204, start:end] = (17, 37, 55)
    r = analyze_views(im, {})
    assert len(r["views"]) == 2 and r["views"][1]["box"][1] == pytest.approx(204, abs=2)
    assert all(v["title"] is None for v in r["views"])
    im[165:204, 340:378] = (219, 198, 171)
    assert not analyze_views(im, {})["views"]


def test_uniform_panel_and_its_menu_do_not_become_a_view():
    im = np.full((302, 586, 3), 32, np.uint8)
    photo(im, [0, 0, 385, 302], 1, "Vista", [])
    cv.line(im, (385, 0), (385, 301), (165, 190, 153), 2)
    for i in range(6):
        cv.putText(im, "sample", (430, 45 + i * 39), 0, 0.47, (195, 166, 188), 1, cv.LINE_AA)
    assert not analyze_views(im, {})["views"]


def test_no_cut_on_one_image_or_bad_dimensions():
    im = np.full((336, 514, 3), 41, np.uint8)
    objects = []
    photo(im, [0, 0, 514, 336], 1, "Slate", objects)
    assert not analyze_views(im, dict(objects=objects))["views"]
    assert analyze_views(im, dict(height=335))["reason"] == "size_mismatch"
    assert not analyze_views(np.zeros_like(im), {})["views"]


def test_only_rulings_are_not_enough_for_image_content():
    im = np.full((312, 488, 3), 172, np.uint8)
    for x in range(0, 488, 61):
        cv.line(im, (x, 0), (x, 311), (20, 20, 30), 3)
    for y in range(0, 312, 52):
        cv.line(im, (0, y), (487, y), (20, 20, 30), 3)
    assert not analyze_views(im, {})["views"]


def test_repeated_transcriptions_are_not_unique_titles():
    im, state, _ = scene()
    state["objects"][1]["text"] = state["objects"][0]["text"]
    r = analyze_views(im, state)
    assert r["ambiguous"] and r["reason"] == "duplicate_titles" and len(r["views"]) == 2
