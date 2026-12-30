"""Measure a complete rectangular lattice and evidence outside its boundaries.

Rows run down the image, columns run across it. Each header list follows
that index order regardless of which side carries the labels. Boxes are
half-open xyxy coordinates. Occupancy describes visible interior texture,
not whether an application allows selecting a control.
"""

from __future__ import annotations

from statistics import median

import cv2 as cv
import numpy as np

from .symbol_memory import propose_symbols
from .visual_change import _validate


def _size(b, axis):
    return b[axis + 2] - b[axis]


def _center(b, axis):
    return (b[axis + 2] + b[axis]) / 2


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _overlap(a, b):
    return all(a[i] < b[i + 2] and b[i] < a[i + 2] for i in (0, 1))


def _comparable(a, b):
    return all(0.81 <= _size(a, i) / _size(b, i) <= 1 / 0.81 for i in (0, 1))


def _rectangles(image):
    edge = cv.Canny(cv.cvtColor(image, cv.COLOR_BGR2GRAY), 24, 56)
    minimum = max(10, min(edge.shape) * 0.02)
    pool = []
    # The inner boundary often survives when a nearby object touches an outer one.
    for mask in (edge, cv.dilate(edge, np.ones((3, 3), np.uint8))):
        for c in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv.boundingRect(c)
            if min(w, h) < minimum or max(w, h) > 8 * min(w, h):
                continue
            fill = cv.contourArea(c) / (w * h)
            if fill >= 0.87:
                pool.append((fill, (x, y, x + w, y + h)))
    out = []
    for _, box in sorted(pool, reverse=True):
        if not any(
            _comparable(box, b)
            and all(abs(_center(box, i) - _center(b, i)) < 0.15 * _size(b, i) for i in (0, 1))
            for b in out
        ):
            out.append(box)
    return out


def _neighbors(a, b):
    if not _comparable(a, b):
        return False
    d = [2 * abs(_center(a, i) - _center(b, i)) / (_size(a, i) + _size(b, i)) for i in (0, 1)]
    return min(d) <= 0.14 and 0.88 <= max(d) <= 2.5


def _groups(boxes):
    pending = set(boxes)
    while pending:
        group = [pending.pop()]
        for member in group:
            neighbors = [other for other in pending if _neighbors(member, other)]
            pending.difference_update(neighbors)
            group.extend(neighbors)
        yield group


def _axes(group):
    indices = []
    for axis in (0, 1):
        buckets = []
        tolerance = median(_size(b, axis) for b in group) * 0.16
        for b in sorted(group, key=lambda box: _center(box, axis)):
            if not buckets or _center(b, axis) - _center(buckets[-1][0], axis) > tolerance:
                buckets.append([])
            buckets[-1].append(b)
        centers = [median(_center(b, axis) for b in bucket) for bucket in buckets]
        steps = [v - u for u, v in zip(centers, centers[1:])]
        if steps and max(steps) > 1.16 * min(steps):
            return None
        indices.append({b: k for k, bucket in enumerate(buckets) for b in bucket})
    grid = {(indices[1][b], indices[0][b]): b for b in group}
    rows = max(indices[1].values()) + 1
    cols = max(indices[0].values()) + 1
    if rows * cols == len(grid) == len(group):
        return rows, cols, grid
    return None


def _occupancy(gradient, box):
    x, y, r, b = box
    pad = max(3, round(0.13 * min(r - x, b - y)))
    inside = gradient[y + pad : b - pad, x + pad : r - pad]
    if not inside.size:
        return "unknown"
    if inside.max() < 32:
        return "empty"
    strong = inside > 52
    if np.count_nonzero(strong) >= max(12, inside.size * 0.005):
        return "occupied"
    return "unknown"


def _text_regions(gradient, unit, bounds):
    pad = max(2, round(unit * 0.055))
    foreground = (gradient > 52).astype(np.uint8)
    x, y, r, b = bounds
    foreground[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad] = 0
    joined = cv.dilate(foreground, np.ones((2 * pad + 1,) * 2, np.uint8))
    stats = cv.connectedComponentsWithStats(joined)[2]
    return [
        (x + pad, y + pad, x + w - pad, y + h - pad)
        for x, y, w, h, _ in stats[1:].tolist()
        if min(w, h) > 2 * pad + 3
    ]


def _headers(rects, text, bounds, cells, axis):
    """Look in either normal direction for aligned labels, boxed or unboxed."""
    normal = 1 - axis
    unit = max(median(_size(b, i) for b in cells) for i in (0, 1))
    sides = []
    for side in (-1, 1):
        labels = []
        costs = []
        for cell in cells:
            candidates = []
            span = _size(cell, axis)
            for kind, pool in enumerate((rects, text)):
                for b in pool:
                    gap = bounds[normal] - b[normal + 2] if side < 0 else b[normal] - bounds[normal + 2]
                    shift = abs(_center(cell, axis) - _center(b, axis)) / span
                    if 0 <= gap <= unit and shift < 0.32 and 0.055 <= _size(b, axis) / span <= 1.12:
                        candidates.append((gap / unit + shift + 0.025 * kind, b))
            if candidates:
                cost, box = min(candidates)
                costs.append(cost)
                labels.append(list(box))
        if len(labels) == len(cells):
            # A subset of a nearby toolbar may coincide with some tracks.
            # Genuine labels repeat the same offset from their cells.
            offsets = [
                (_center(b, axis) - _center(cell, axis)) / _size(cell, axis) for b, cell in zip(labels, cells)
            ]
            if max(offsets) - min(offsets) < 0.20:
                sides.append((median(costs), labels))
    sides.sort()
    if len(sides) == 1 or len(sides) == 2 and sides[1][0] - sides[0][0] > 0.20:
        return sides[0][1], "observed"
    return [None] * len(cells), "ambiguous" if sides else "unknown"


def _members(image, gradient, rects, bounds, labels, unit):
    candidates = []
    for box in [*propose_symbols(image), *(b for b in rects if _occupancy(gradient, b) == "occupied")]:
        if _overlap(box, bounds) or any(_overlap(box, label) for label in labels):
            continue
        gap = max(max(bounds[i] - box[i + 2], box[i] - bounds[i + 2]) for i in (0, 1))
        if gap <= unit * 2 and min(_size(box, i) for i in (0, 1)) >= unit * 0.22:
            candidates.append(box)
    options = []
    for group in _groups(candidates):
        if len(group) < 2:
            continue
        result = _axes(group)
        if result and min(result[:2]) == 1:
            options.append([list(result[2][k]) for k in sorted(result[2])])
    if len(options) == 1:
        return options[0], "observed"
    return [], "ambiguous" if options else "unknown"


def measure(image):
    """Describe one complete measured grid. Missing geometry is never interpolated."""
    _validate(image, 0)
    rects = _rectangles(image)
    options = []
    for group in _groups(rects):
        if len(group) < 4:
            continue
        result = _axes(group)
        if result and min(result[:2]) >= 2:
            options.append(result)
    if len(options) != 1:
        return dict(
            status="ambiguous" if options else "unknown",
            shape=[], cells=[], headers=dict(row=[], col=[]), members=[],
            header_status=dict(row="unknown", col="unknown"), member_status="unknown",
        )
    rows, cols, grid = options[0]
    bounds = _union(grid.values())
    unit = min(median(_size(b, i) for b in grid.values()) for i in (0, 1))
    a, b, c = cv.split(cv.morphologyEx(image, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))
    gradient = cv.max(cv.max(a, b), c)
    cells = [
        dict(row=i, col=j, box=list(b), occupancy=_occupancy(gradient, b))
        for (i, j), b in sorted(grid.items())
    ]
    text = _text_regions(gradient, unit, bounds)
    headers, header_status = {}, {}
    for key, axis, line in (
        ("row", 1, [grid[i, 0] for i in range(rows)]),
        ("col", 0, [grid[0, j] for j in range(cols)]),
    ):
        headers[key], header_status[key] = _headers(rects, text, bounds, line, axis)
    labels = [b for line in headers.values() for b in line if b]
    members, member_status = _members(image, gradient, rects, bounds, labels, unit)
    return dict(
        status="observed", shape=[rows, cols], cells=cells, headers=headers,
        header_status=header_status, members=members, member_status=member_status,
    )
