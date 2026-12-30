"""Find one visible closed control containing only an upright check mark.

Pure geometry. The caller owns action permission, timing and any confirmation
of earlier operations. A successful detection does not establish those facts.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .symbol_memory import _box
from .visual_change import _validate


def _tick(mask):
    """Trace the two unequal arms along a connected mark's horizontal span."""
    height, width = mask.shape
    if not 0.50 < width / height < 2.2 or not 0.04 < mask.mean() < 0.57:
        return False
    # The centre of the ink should descend a short way, turn once and
    # rise considerably higher. Broad bowls and branched strokes fail.
    yy, xx = np.nonzero(mask)
    count = np.bincount(xx)
    if not count.all() or count.max() > height * 0.67:
        return False
    # A solid stroke only intersects a vertical line once. Do not let
    # disjoint branches average into a plausible check-shaped centreline.
    runs = mask[0] + ((~mask[:-1]) & mask[1:]).sum(axis=0)
    if np.any(runs > 1):
        return False
    x = (np.arange(width) + 0.5) / width
    y = (np.bincount(xx, weights=yy) / count + 0.5) / height
    turn = int(np.argmax(y))
    if not 0.14 < x[turn] < 0.54 or y[turn] < 0.68:
        return False
    ends = max(1, round(width * 0.09))
    left = float(np.median(y[:ends]))
    right = float(np.median(y[-ends:]))
    drop, rise = y[turn] - left, y[turn] - right
    if not (0.12 < drop < 0.75 * rise and rise > 0.47 and left - right > 0.21):
        return False
    expected = np.interp(x, [x[0], x[turn], x[-1]], [left, y[turn], right])
    return bool(np.mean(np.abs(y - expected)) < 0.08 and np.max(np.abs(y - expected)) < 0.19)


def _median(image, channel, mask):
    hist = cv.calcHist([image], [channel], mask, [256], [0, 256]).ravel()
    return float(np.searchsorted(hist.cumsum(), hist.sum() * 0.5))


def _single_mark(image, hull, bounds):
    x, y, r, b = bounds
    h, w = b - y, r - x
    inside = np.zeros((h, w), np.uint8)
    # Retain inward cuts in the rim as visible clutter. Tracing the actual
    # contour here would silently discard interruptions in the outline.
    cv.drawContours(inside, [hull], 0, 1, -1, offset=(-x, -y))
    pad = max(1, round(min(w, h) * 0.12))
    inner = cv.erode(inside, np.ones((2 * pad + 1,) * 2, np.uint8), borderValue=0)
    if not cv.countNonZero(inner):
        return False
    crop = image[y:b, x:r]
    background = tuple(_median(crop, c, inner) for c in range(3))
    channels = cv.split(cv.absdiff(crop, background))
    delta = cv.max(cv.max(channels[0], channels[1]), channels[2])
    peak = cv.minMaxLoc(delta, mask=inner)[1]
    if peak <= max(np.iinfo(crop.dtype).max * 0.09, 3 * _median(delta, 0, inner)):
        return False
    ink = inner & (delta > 0.40 * peak)
    n, labels, stats, _ = cv.connectedComponentsWithStats(ink)
    if n < 2:
        return False
    k = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
    l, t, a, d, pixels = stats[k].tolist()
    if int(ink.sum()) > 1.05 * pixels or max(a, d) < 0.2 * min(w, h):
        return False
    if not (l > pad and t > pad and l + a < w - pad and t + d < h - pad):
        return False
    return _tick(labels[t : t + d, l : l + a] == k)


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _possible_rims(contours, tree):
    """Only test enclosures of an interior, glyph-scale edge component."""
    bounds = [cv.boundingRect(c) for c in contours]
    candidates = set()
    for i, (x, y, a, b) in enumerate(bounds):
        if not 0.4 < a / b < 2.5:
            continue
        parent = tree[0, i, 3]
        while parent >= 0:
            l, t, w, h = bounds[parent]
            gap = min(x - l, y - t, l + w - x - a, t + h - y - b)
            if max(a, b) < 0.16 * min(w, h):
                break
            if gap > 0.08 * min(w, h):
                candidates.add(parent)
            parent = tree[0, parent, 3]
    for i in sorted(candidates):
        yield contours[i], bounds[i]


def find_mark(image, exclude=()):
    """Return a unique half-open xyxy button box, or None on absence or ambiguity."""
    _validate(image, 0)
    excluded = [_box(image, b) for b in exclude]
    h, w = image.shape[:2]
    # Per-channel edges permit isoluminant outlines and either polarity.
    contours, tree = cv.findContours(cv.Canny(image, 24, 64), cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    found = None
    for contour, (x, y, a, b) in _possible_rims(contours, tree):
        if min(x, y, w - x - a, h - y - b) <= 0 or max(a, b) > 6 * min(a, b):
            continue
        area = cv.contourArea(contour)
        hull = cv.convexHull(contour)
        if area < 0.68 * a * b or area < 0.92 * cv.contourArea(hull):
            continue
        box = (x, y, x + a, y + b)
        if any(_overlap(box, region) for region in excluded) or not _single_mark(image, hull, box):
            continue
        if found:
            # Adjacent contours of the same rim provide one observation.
            if _overlap(box, found) < 0.75 * max(a * b, _overlap(found, found)):
                return None
            if a * b < _overlap(found, found):
                continue
        found = box
    return found
