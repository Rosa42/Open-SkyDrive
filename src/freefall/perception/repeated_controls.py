"""Visible strips and local caption crops in aligned sets of similar shapes.

All rectangles are half-open XYXY in this frame. No remembered target,
inferred label, activation area or ordering between frames is supplied.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .controls import _components, _intersection, _iou, _size
from .visual_change import _validate


def _interiors(mask):
    contours, hierarchy = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) > 6400:
        return []
    regions = []
    for i in sorted(range(len(contours)), key=lambda k: cv.contourArea(contours[k]), reverse=True)[:400]:
        if hierarchy[0, i, 3] < 0:
            continue
        contour = contours[i]
        x, y, w, h = cv.boundingRect(contour)
        if (
            min(w, h) < 8
            or max(w, h) > 8 * min(w, h)
            or not 0.00065 <= w * h / mask.size <= 0.76
            # Only a hole in the gradient mask encloses a flat interior.
            # A bright, compact stroke can itself be a repeated silhouette.
            or cv.contourArea(contour, oriented=True) < 0.49 * w * h
            or min(x, y, mask.shape[1] - x - w, mask.shape[0] - y - h) <= 0
        ):
            continue
        box = (x, y, x + w, y + h)
        if any(_iou(box, other) > 0.65 for other, _ in regions):
            continue
        regions.append((box, contour))
        if len(regions) > 96:
            return []
    return regions


def _aligned(a, b, axis):
    sa, sb = _size(a), _size(b)
    across = 1 - axis
    return (
        all(max(x, y) < 1.10 * min(x, y) for x, y in zip(sa, sb, strict=True))
        and abs(a[across] - b[across]) < 0.08 * min(sa[across], sb[across])
        and not _intersection(a, b)
    )


def _groups(boxes):
    for axis in (0, 1):

        def close(a, b, axis=axis):
            return _aligned(a, b, axis) and abs(a[axis] - b[axis]) <= 6 * min(_size(a)[axis], _size(b)[axis])

        for group in _components(boxes, close):
            if len(group) >= 3 and all(
                _aligned(boxes[i], boxes[j], axis) for k, i in enumerate(group) for j in group[:k]
            ):
                yield group, axis


def _continuous_strip(mask, axis):
    """Keep a solid central strip through both ends, excluding side cutouts."""
    inside = mask if not axis else mask.T
    h, w = inside.shape
    inset = max(1, round(0.04 * h))
    clear = inside[inset:-inset].all(axis=0)
    l = r = w // 2
    while l and clear[l - 1]:
        l -= 1
    while r < w and clear[r]:
        r += 1
    if not clear[w // 2] or r - l < max(5, 0.24 * w):
        return None
    valid = inside[:, l:r].all(axis=1)
    t, b = inset, h - inset
    while t and valid[t - 1]:
        t -= 1
    while b < h and valid[b]:
        b += 1
    return (l, t, r, b) if not axis else (t, l, b, r)


def _crops(edges, interior):
    """Potential compact strokes anywhere inside an independently measured shape."""
    mask = cv.bitwise_and(edges, cv.erode(interior, None, iterations=2, borderType=cv.BORDER_CONSTANT, borderValue=0))
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if len(contours) > 32:
        return []
    crops = []
    for c in contours:
        x, y, w, h = cv.boundingRect(c)
        if min(w, h) < 3 or max(w, h) > 5 * min(w, h) or not 0.003 <= w * h / mask.size <= 0.35:
            continue
        margin = max(1, round(0.18 * max(w, h)))
        box = (
            max(0, x - margin),
            max(0, y - margin),
            min(mask.shape[1], x + w + margin),
            min(mask.shape[0], y + h + margin),
        )
        l, t, r, b = box
        if interior[t:b, l:r].all():
            crops.append(box)
    return crops if len(crops) <= 4 else []


def measure(image):
    """Find repeated visible controls. Crop boxes are only proposals for a reader.

    box bounds the full contour. surface is an inscribed exposed strip. axis
    describes group alignment. label_boxes may be empty or contain distractors.
    """
    _validate(image, 0)
    h, w = image.shape[:2]
    scale = min(1.0, 768 / max(h, w))
    height, width = max(1, round(h * scale)), max(1, round(w * scale))
    small = cv.resize(image, (width, height), interpolation=cv.INTER_LINEAR)
    smooth = cv.GaussianBlur(small, (3, 3), 0.55)
    edges = cv.bitwise_not(cv.inRange(cv.morphologyEx(smooth, cv.MORPH_GRADIENT, None), (0, 0, 0), (10, 10, 10)))
    regions = _interiors(edges)
    groups = list(_groups([b for b, _ in regions]))
    result = []
    for group, axis in groups:
        for i in group:
            if any(i in other and axis != direction for other, direction in groups):
                continue
            (x, y, r, b), contour = regions[i]
            interior = np.zeros((b - y, r - x), np.uint8)
            cv.drawContours(interior, [contour], 0, 255, cv.FILLED, offset=(-x, -y))
            strip = _continuous_strip(interior, axis)
            if strip is None:
                continue
            crops = _crops(edges[y:b, x:r], interior)

            def source(rect, x=x, y=y):
                a, c, d, e = rect
                return [
                    round((x + a) * w / width),
                    round((y + c) * h / height),
                    round((x + d) * w / width),
                    round((y + e) * h / height),
                ]

            result.append(
                dict(
                    box=source((0, 0, r - x, b - y)),
                    surface=source(strip),
                    axis="xy"[axis],
                    members=len(group),
                    label_boxes=[source(rect) for rect in crops],
                )
            )
    return result
