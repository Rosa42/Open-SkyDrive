"""Seeded, low-resolution geometric scenes, no capture or interaction."""

import json
import math

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.reticles import detect


def setup_module():
    cv.setNumThreads(1)


def draw(image, center, axes, angle, color, width=2, *, ring=True, directions=2):
    x, y = center
    if ring:
        cv.ellipse(image, center, axes, angle, 0, 360, color, width, cv.LINE_AA)
    for i in range(directions):
        a = math.radians(angle + 90 * i)
        u, v = round(1.25 * axes[i] * math.cos(a)), round(1.25 * axes[i] * math.sin(a))
        cv.line(image, (x - u, y - v), (x + u, y + v), color, max(1, width - 1), cv.LINE_AA)


def test_randomized_projection_position_rotation_polarity_and_color():
    rng = np.random.default_rng(812)
    for i in range(10):
        image = np.full((176, 232, 3), 20 if i % 2 else 230, np.uint8)
        center = tuple(rng.integers((50, 50), (182, 126)).tolist())
        major = int(rng.integers(20, 34))
        axes = major, round(major * rng.uniform(0.48, 1))
        angle = int(rng.integers(0, 180))
        color = rng.integers(25, 221, 3).tolist()
        draw(image, center, axes, angle, color)
        before = image.copy()
        hits = detect(image)
        assert np.array_equal(image, before)
        assert len(hits) == 1, (i, center, axes, angle, color, hits)
        hit = hits[0]
        assert math.dist(hit["center"], center) < 2
        assert max(abs(a - b) for a, b in zip(hit["radii"], axes)) < 3
        assert max(abs(a - b) for a, b in zip(hit["bgr"], color)) < 35
        assert 0.60 <= hit["confidence"] <= 1
        json.dumps(hits, allow_nan=False)


def test_multiple_markers_with_opposite_luminance_and_no_chroma():
    image = np.full((174, 320, 3), 111, np.uint8)
    draw(image, (56, 93), (23, 23), 0, (235, 235, 235))
    draw(image, (232, 65), (35, 15), 33, (22, 22, 22))
    hits = detect(image)
    assert len(hits) == 2
    for point in ((56, 93), (232, 65)):
        assert min(math.dist(hit["center"], point) for hit in hits) < 2


def test_open_lines_plain_ring_single_diameter_and_text_are_not_crossed_rings():
    image = np.full((182, 394, 3), 40, np.uint8)
    draw(image, (50, 64), (20, 20), 0, (202, 103, 155), directions=0)
    draw(image, (141, 64), (22, 17), 0, (164, 210, 251), directions=1)
    draw(image, (242, 64), (26, 26), 12, (236, 235, 232), ring=False)
    cv.circle(image, (325, 65), 23, (223, 218, 230), -1)
    cv.putText(image, "Q 0 O + 8 E", (18, 149), cv.FONT_HERSHEY_SIMPLEX, 1.0, (227, 251, 210), 2, cv.LINE_AA)
    assert detect(image) == []


def test_empty_and_invalid_frames():
    assert not detect(np.zeros((50, 60, 3), np.uint8))
    with pytest.raises(ValueError):
        detect(np.zeros((50, 60), np.uint8))
