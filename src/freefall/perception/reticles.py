"""Detect crossed circular and elliptical markers from single-frame geometry."""

from __future__ import annotations

from math import atan2, cos, degrees, hypot, radians, sin, sqrt

import cv2 as cv
import numpy as np

from .visual_change import _validate


# Sample an ellipse in its own coordinate frame. A perpendicular pair of
# diameters repeats every quarter turn, independent of screen orientation.
_THETA = np.arange(48, dtype=np.float32)[:, None] * (np.pi / 24)
_RADIUS = np.arange(29, dtype=np.float32)[None, :] / 16
_X, _Y = np.cos(_THETA) * _RADIUS, np.sin(_THETA) * _RADIUS
_RAYS = np.arange(48)


def _maps(image):
    # Chromatic separation is invariant to channel permutation. Also detect
    # thin contrasting marks lighter or darker than their local backgrounds.
    a, b, c = cv.split(image)
    spread = cv.subtract(cv.max(cv.max(a, b), c), cv.min(cv.min(a, b), c))
    for threshold in (50, 80):
        yield spread, threshold
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    kernel = np.ones((9, 9), np.uint8)
    for op in (cv.MORPH_TOPHAT, cv.MORPH_BLACKHAT):
        yield cv.morphologyEx(gray, op, kernel), 24


def _proposals(response, threshold):
    mask = cv.compare(response, threshold, cv.CMP_GE)
    contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    if len(contours) > 4096:
        return
    limit = 0.5 * min(mask.shape)
    found = 0
    for contour in sorted(contours, key=cv.contourArea, reverse=True):
        _, _, w, h = cv.boundingRect(contour)
        if min(w, h) < 10 or max(w, h) > min(limit, 3.8 * min(w, h)):
            continue
        if not 0.28 < cv.contourArea(contour) / (w * h) < 0.93:
            continue
        # Second moments of the enclosed area are less sensitive to tips of
        # protruding strokes than an ellipse fit to the outermost points.
        m = cv.moments(contour)
        area = m["m00"]
        xx, yy, xy = m["mu20"] / area, m["mu02"] / area, m["mu11"] / area
        delta = hypot(xx - yy, 2 * xy)
        major = sqrt(max(0, 2 * (xx + yy + delta)))
        minor = sqrt(max(0, 2 * (xx + yy - delta)))
        if minor < 3.5 or minor < 0.22 * major:
            continue
        yield m["m10"] / area, m["m01"] / area, major, minor, 0.5 * atan2(2 * xy, xx - yy)
        found += 1
        if found >= 128:
            return


def _sample(response, ellipse):
    x, y, a, b, t = ellipse
    u = x + _X * (a * cos(t)) - _Y * (b * sin(t))
    v = y + _X * (a * sin(t)) + _Y * (b * cos(t))
    values = cv.remap(response, u, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return values.astype(np.float32), u, v


def _fit(response, proposal):
    values, x, y = _sample(response, proposal)
    peaks = 9 + values[:, 9:25].argmax(axis=1)
    baseline = np.maximum(values[:, 4:8].mean(axis=1), values[:, 25:].mean(axis=1))
    valid = values[_RAYS, peaks] - baseline > 10
    if np.count_nonzero(valid) < 18:
        return None
    points = np.column_stack((x[_RAYS, peaks], y[_RAYS, peaks]))[valid]
    (u, v), (minor, major), angle = cv.fitEllipse(points)
    if not (8 <= minor <= major and minor >= 0.22 * major and major <= 3.5 * proposal[2]):
        return None
    if abs(u - proposal[0]) + abs(v - proposal[1]) > 0.5 * proposal[3]:
        return None
    return u, v, major / 2, minor / 2, radians(angle - 90)


def _verify(response, ellipse, image):
    x, y, a, b, t = ellipse
    dx, dy = hypot(a * cos(t), b * sin(t)), hypot(a * sin(t), b * cos(t))
    h, w = response.shape
    if not (dx <= x < w - dx and dy <= y < h - dy):
        return None
    values, u, v = _sample(response, ellipse)
    peaks = 13 + values[:, 13:20].argmax(axis=1)
    inner = values[:, 5:11].mean(axis=1)
    outer = values[:, 21:25].mean(axis=1)
    # The rim must stand out against both the center field and its exterior.
    ring = values[_RAYS, peaks] - np.maximum(inner, outer) > 10
    support = float(ring.mean())
    if support < 0.80 or ring.reshape(4, 12).sum(axis=1).min() < 6:
        return None
    phase = int(np.argmax(inner.reshape(4, 12).mean(axis=0)))
    spokes = phase + 12 * np.arange(4)
    between = inner[(spokes + 6) % len(inner)]
    contrast = inner[spokes] - (between + np.roll(between, 1)) / 2
    center = float(values[0, 0] - between.mean())
    if center < 12 or contrast.min() < 1 or contrast.mean() < 6 or np.median(contrast) < 5:
        return None
    # Return measured BGR samples on the fitted ring, never a named color.
    xs = np.rint(u[_RAYS, peaks][ring]).astype(int).clip(0, w - 1)
    ys = np.rint(v[_RAYS, peaks][ring]).astype(int).clip(0, h - 1)
    pixels = image[ys, xs]
    color = np.rint(np.median(pixels, axis=0)).astype(int).tolist()
    arms = float(np.mean(np.clip(contrast / 30, 0, 1)))
    confidence = 0.5 * support + 0.35 * arms + 0.15 * min(1, center / 30)
    return dict(
        box=[round(x - dx), round(y - dy), min(w, round(x + dx) + 1), min(h, round(y + dy) + 1)],
        center=[round(x), round(y)],
        radii=[round(a, 2), round(b, 2)],
        angle=round(degrees(t), 2),
        bgr=color,
        confidence=round(confidence, 4),
        ring_support=round(support, 4),
        spoke_support=round(arms, 4),
    )


def detect(image):
    """Return crossed rings in source pixels, strongest evidence first.

    Boxes are half-open XYXY around the rim, excluding protruding strokes.
    Radii are major and minor semiaxes. Angle is in image-plane degrees.
    Confidence summarizes geometric support and is not a probability.
    """
    _validate(image, 0)
    h, w = image.shape[:2]
    scale = min(1, 1280 / max(h, w))
    if scale < 1:
        image = cv.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA)
    hits = []
    for response, threshold in _maps(image):
        for proposal in _proposals(response, threshold):
            ellipse = _fit(response, proposal)
            if ellipse is not None and (hit := _verify(response, ellipse, image)):
                hits.append(hit)
    distinct = []
    for hit in sorted(hits, key=lambda h: -h["confidence"]):
        x, y = hit["center"]
        if any(
            hypot(x - p["center"][0], y - p["center"][1]) < 0.65 * min(hit["radii"][1], p["radii"][1]) for p in distinct
        ):
            continue
        distinct.append(hit)
    for hit in distinct:
        hit["center"] = [round(c / scale) for c in hit["center"]]
        hit["box"] = [min([w, h][i % 2], round(c / scale)) for i, c in enumerate(hit["box"])]
        hit["radii"] = [round(r / scale, 2) for r in hit["radii"]]
    return distinct
