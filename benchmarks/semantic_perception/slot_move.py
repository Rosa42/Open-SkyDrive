"""Explain a local scene change with the observed effect of a dispatched drag.

This check never identifies a new target. Only earlier facts can survive.
"""

import cv2 as cv
import numpy as np


def _patch(image, box, inset=0.15):
    x, y, r, b = box
    u, v = round((r - x) * inset), round((b - y) * inset)
    return cv.resize(image[y + v : b - v, x + u : r - u], (64, 64), interpolation=cv.INTER_AREA)


def _same(a, b):
    return cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0] >= 0.95 and cv.absdiff(a, b).max(axis=2).mean() < 12


def residual(before, after, item, delta):
    """Return unexplained differences, or None for any unverified move."""
    signature = item.get("signature", ())
    if item.get("op") != "drag" or len(signature) != 2 or before.shape != after.shape:
        return None
    h, w = before.shape[:2]
    regions = []
    for box, point in zip(signature, item.get("points", ())):
        x, y, r, b = box
        if (
            not (0 <= x < r <= w and 0 <= y < b <= h)
            or min(r - x, b - y) < 20
            or (r - x) * (b - y) > 0.04 * h * w
            or list(point) != [(x + r) // 2, (y + b) // 2]
        ):
            return None
        regions.append((r - x, b - y))
    if len(regions) != 2 or len(item["points"]) != 2:
        return None
    if any(not 0.78 < a / b < 1.28 for a, b in zip(*regions)):
        return None
    src, dst = signature
    if all(max(src[i], dst[i]) < min(src[i + 2], dst[i + 2]) for i in (0, 1)):
        return None
    original, cleared, start = _patch(before, src), _patch(after, src), _patch(before, dst)
    if (
        original.std(axis=(0, 1)).max() < 20
        or cleared.std(axis=(0, 1)).max() > 10
        or np.mean(cv.absdiff(original, cleared).max(axis=2) > 35) < 0.5
        or np.mean(cv.absdiff(start, _patch(after, dst)).max(axis=2) > 35) < 0.5
    ):
        return None
    # Small scale changes are common when a shape fits inside an outline.
    insets = (0.15, 0.12, 0.18, 0.10)
    if any(_same(original, _patch(before, dst, k)) for k in insets) or not any(
        _same(original, _patch(after, dst, k)) for k in insets
    ):
        return None
    rows, cols = delta.shape
    result = delta.copy()
    for x, y, r, b in signature:
        # Only the measured object's extent and one resampling cell at
        # the edges, never the bounding rectangle of the entire path.
        left, top = max(0, x * cols // w - 1), max(0, y * rows // h - 1)
        result[top : (b * rows + h - 1) // h + 1, left : (r * cols + w - 1) // w + 1] = 0
    return result
