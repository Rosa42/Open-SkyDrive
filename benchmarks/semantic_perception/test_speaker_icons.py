"""Synthetic key fields and isolated repeat observations without any OCR."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.speaker_icons import identify, learn


def _image():
    return np.full((410, 670, 3), (90, 35, 61), np.uint8)


def _draw(image, xy, radius, motif):
    colors = [(70, 200, 241), (60, 214, 128), (70, 200, 241), (181, 97, 228)]
    if motif is None:
        return
    cv.circle(image, xy, radius, colors[motif], -1, cv.LINE_AA)
    cv.circle(image, xy, radius, (28, 25, 38), max(1, radius // 10), cv.LINE_AA)
    stroke = [(0.55, 0.4), (-0.55, 0.4), (0.55, -0.4), (0, 0.65)][motif]
    delta = np.rint(np.array(stroke) * radius).astype(int)
    cv.line(image, xy - delta, xy + delta, (34, 41, 26), max(2, radius // 4), cv.LINE_AA)


def _cards(motifs=(0, 1), sideways=False):
    image = _image()
    rows = []
    for i, motif in enumerate(motifs):
        x, y = (47, 12 + i * 124) if sideways else (23 + i * 196, 68)
        w, h = (338, 115) if sideways else (169, 250)
        box = (x, y, x + w, y + h)
        cv.rectangle(image, (x, y), (x + w - 1, y + h - 1), (246, 243, 232), -1)
        fields = []
        for j, mark in enumerate((motif, 3)):
            u, v = (x + 47 + 163 * j, y + 56) if sideways else (x + 85, y + 43 + j * 116)
            _draw(image, (u, v), 23, mark)
            a, b = (u + 40, v - 9) if sideways else (u - 28, v + 38)
            label = (a, b, a + 56, b + 18)
            cv.rectangle(image, (a, b), (a + 55, b + 17), (30, 50, 30), -1)
            fields.append(dict(box=label, ambiguous=False))
        rows.append(dict(key=f"κ{i}", value=f"v{i}", fields=fields, box=box, stable=True))
    return image, rows


@pytest.mark.parametrize("sideways", [True, False])
@pytest.mark.parametrize("target,xy,size", [(0, (553, 213), 39), (1, (76, 356), 26)])
def test_confirmed_key_field_on_changed_background_and_scale(sideways, target, xy, size):
    src, rows = _cards(sideways=sideways)
    original = deepcopy(rows)
    refs = learn(src, rows[::-1])
    assert refs is not None and rows == original
    src[:] = 0
    screen = _image()
    _draw(screen, xy, size, target)
    _draw(screen, (370, 221), 25, 3)  # value, never a key
    info = identify(screen, refs)
    assert info and info["key"] == rows[target]["key"]
    assert 0 < info["score"] <= 1 and info["margin"] > 0
    l, t, r, b = info["box"]
    assert l < xy[0] < r and t < xy[1] < b


@pytest.mark.parametrize("changes", [(None, None), (3, None), (2, None), (0, 1), (1, 1)])
def test_no_or_multiple_supporting_images(changes):
    src, rows = _cards()
    refs = learn(src, rows)
    assert refs is not None
    screen = _image()
    for i, mark in enumerate(changes):
        _draw(screen, (176 + i * 127, 77), 28, mark)
    assert identify(screen, refs) is None


def test_internal_texture_distinguishes_the_same_outer_shape_and_color():
    refs = learn(*_cards((0, 2, 1)))
    assert refs is not None
    screen = _image()
    _draw(screen, (66, 275), 23, 2)
    assert identify(screen, refs)["key"] == "κ1"


def test_no_silent_partial_roster_or_duplicated_appearance():
    src, rows = _cards()
    assert learn(*_cards((0, 0))) is None
    assert learn(*_cards((0, None))) is None
    assert learn(src, rows[:1]) is None
    assert learn(src, [rows[0], dict(rows[1], key=rows[0]["key"])]) is None
    assert learn(src, [rows[0], dict(rows[1], stable=False)]) is None
    assert identify(src, None) is None
    assert identify(src, learn(src, rows)) is None
    rows[1]["fields"][1]["ambiguous"] = True
    assert learn(src, rows) is None


def test_plain_fill_lacks_texture_and_cropped_icon_is_not_a_complete_observation():
    src, rows = _cards()
    refs = learn(src, rows)
    screen = _image()
    cv.circle(screen, (108, 100), 38, (70, 200, 241), -1)
    assert identify(screen, refs) is None
    _draw(screen, (185, 20), 24, 1)
    assert identify(screen, refs) is None
