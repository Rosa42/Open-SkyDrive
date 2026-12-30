"""Synthetic buttons without a known palette, layout or target coordinates."""

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.confirm_mark import find_mark


def _canvas():
    return np.full((290, 470, 3), (38, 63, 54), np.uint8)


def _button(image, box, *, kind="tick", thickness=0.13, round_rim=False, rim=True):
    x, y, r, b = box
    h, w = b - y, r - x
    paper, ink = (178, 210, 123), (27, 11, 43)
    size = min(w, h)
    center = (x + w // 2, y + h // 2)
    if round_rim:
        cv.circle(image, center, size // 2, paper, -1, cv.LINE_AA)
    elif rim:
        cv.rectangle(image, (x, y), (r - 1, b - 1), paper, -1, cv.LINE_AA)
    else:
        ink = paper
    path = [(-0.5, 0.04), (-0.18, 0.5), (0.5, -0.5)]
    if kind == "reverse":
        path = [(-a, v) for a, v in path]
    elif kind == "v":
        path = [(-0.5, -0.5), (0, 0.5), (0.5, -0.5)]
    elif kind in ("cross", "slash"):
        path = [(-0.5, 0.5), (0.5, -0.5)]
    elif kind == "empty":
        return
    elif kind == "arc":
        path = [(-0.5, -0.25), (-0.4, 0.4), (0, 0.5), (0.4, 0.4), (0.5, -0.25)]

    def line(points):
        curve = np.rint(center + np.array(points) * size * 0.45).astype(np.int32)
        cv.polylines(image, [curve], False, ink, max(1, round(thickness * size * 0.45)), cv.LINE_AA)

    line(path)
    if kind == "cross":
        line([(-0.5, -0.5), (0.5, 0.5)])
    if kind == "extra":
        line([(0.78, -0.4), (0.78, 0.4)])
    if kind == "branch":
        line([(0, 0.23), (0.18, 0.15), (0.39, -0.12)])


def _near(actual, box):
    assert actual is not None
    assert max(abs(a - b) for a, b in zip(actual, box, strict=True)) <= 2


@pytest.mark.parametrize("box", [(17, 161, 126, 224), (346, 30, 396, 80), (155, 103, 255, 263)])
@pytest.mark.parametrize("thickness", [0.07, 0.17])
def test_geometry_across_position_scale_and_polarity(box, thickness):
    image = _canvas()
    _button(image, box, thickness=thickness)
    _near(find_mark(image), box)
    _near(find_mark(255 - image), box)


def test_round_outline():
    image = _canvas()
    box = (60, 59, 164, 163)
    _button(image, box, round_rim=True)
    _near(find_mark(image), box)


@pytest.mark.parametrize("kind", ["v", "reverse", "cross", "slash", "empty", "extra", "arc", "branch"])
def test_abstain_for_other_or_multiple_symbols(kind):
    image = _canvas()
    _button(image, (80, 42, 265, 147), kind=kind)
    assert find_mark(image) is None


def test_requires_a_closed_and_fully_visible_rim():
    image = _canvas()
    assert find_mark(image) is None
    box = (43, 69, 236, 157)
    _button(image, box, rim=False)
    assert find_mark(image) is None
    _button(image, box)
    assert find_mark(image[:, 50:]) is None
    image[102:115, :70] = _canvas()[102:115, :70]
    assert find_mark(image) is None


def test_ambiguity_and_partial_exclusion():
    image = _canvas()
    one, two = (80, 90, 161, 212), (286, 45, 440, 154)
    _button(image, one)
    _button(image, two)
    assert find_mark(image) is None
    _near(find_mark(image, [(34, 64, 89, 234)]), two)
    _near(find_mark(image, [two]), one)
    assert find_mark(image, [one, two]) is None


def test_bad_inputs():
    image = _canvas()
    with pytest.raises(ValueError):
        find_mark(image[..., 0])
    with pytest.raises(ValueError):
        find_mark(image, [(-1, 0, 100, 100)])
