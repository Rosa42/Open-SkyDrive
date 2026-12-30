"""Frame-local proposals for multiple rectangular image views and title evidence."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .controls import _area, _captions, _center, _inline_fragments, _intersection, _iou, _objects, _size
from .visual_change import _validate


def _gradients(image):
    """Contrast across each possible split, preserving isoluminant transitions."""

    def change(a, b):
        return cv.bitwise_not(cv.inRange(cv.absdiff(a, b), (0, 0, 0), (14, 14, 14)))

    x = change(image[:, 1:], image[:, :-1])
    y = change(image[1:], image[:-1])
    return cv.copyMakeBorder(x, 0, 0, 1, 0, cv.BORDER_CONSTANT), cv.copyMakeBorder(y, 1, 0, 0, 0, cv.BORDER_CONSTANT)


def _content(gray, gradients):
    """Remove a flat outer margin only where a long straight edge corroborates it."""
    h, w = gray.shape
    box = [0, 0, w, h]
    for axis in (0, 1):
        active = np.flatnonzero(np.ptp(gray, axis=axis) > 23)
        if not active.size:
            continue
        support = np.count_nonzero(gradients[axis], axis=axis) / (h if axis == 0 else w)
        for side, idx in ((active[0], axis), (active[-1] + 1, axis + 2)):
            if 0 < side < len(support):
                near = range(max(1, int(side) - 2), min(len(support), int(side) + 3))
                line = max(near, key=lambda i: support[i] - 0.04 * abs(i - side))
                if support[line] > 0.58:
                    box[idx] = line
    return box


def _tags(edges):
    """Compact badge contours can anchor a short, partly hidden seam."""
    h, w = edges.shape
    contours = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    if len(contours) > 3000:
        return []
    tags = []
    for c in contours:
        x, y, a, b = cv.boundingRect(c)
        if 6 <= b < 0.12 * h and 1.3 < a / b < 14 and a < 0.46 * w and cv.contourArea(c) > 0.74 * a * b:
            tag = [x, y, x + a, y + b]
            if all(_iou(tag, old) < 0.68 for old in tags):
                tags.append(tag)
                if len(tags) >= 64:
                    break
    return tags


def _aligned(box, tags, axis):
    """Estimate repeated title offsets only on the same edge of this candidate."""
    other = 1 - axis
    extent = _size(box)[other]
    nearby = [
        b
        for b in tags
        if _intersection(b, box) == _area(b)
        and min(b[other] - box[other], box[other + 2] - b[other + 2]) < 0.14 * extent
    ]
    proposals = []
    for a in nearby:
        height = _size(a)[1]
        offset = a[axis] - box[axis]
        if not 0 <= offset <= 1.5 * height:
            continue
        for b in nearby:
            if b[axis] <= a[axis + 2] or abs(height - _size(b)[1]) > 0.28 * height:
                continue
            if abs(a[other] - b[other]) <= 0.65 * height:
                proposals.append((b[axis] - offset, max(1, round(0.28 * height))))
    return proposals


def _splits(box, gradients, tags):
    l, t, r, b = box
    for axis, gradient in enumerate(gradients):
        local = gradient[t:b, l:r]
        rays = local.T if axis == 0 else local
        length, span = rays.shape
        margin = max(3, round(0.13 * span))
        support = np.count_nonzero(rays, axis=1) / span
        head = np.count_nonzero(rays[:, :margin], axis=1) / margin
        tail = np.count_nonzero(rays[:, -margin:], axis=1) / margin
        ends = np.minimum(head, tail)
        aligned = np.zeros(length, bool)
        for position, radius in _aligned(box, tags, axis):
            j = position - box[axis]
            aligned[max(0, j - radius) : j + radius + 1] = True
        visible = (support > 0.69) & ((ends > 0.25) | (support > 0.91))
        short = aligned & (ends > 0.25) & (support > 0.055)
        for j in np.flatnonzero(visible | short):
            split = int(j) + box[axis]
            small = min(j, length - j)
            if small < max(9, 0.035 * length):
                continue
            rank = support[j] + 0.15 * ends[j] + 0.25 * small / length + 1.15 * short[j]
            yield float(rank), axis, split, float(support[j]), bool(short[j])


def _scene(image, edges, box):
    """Reject featureless panels, thin menu strips and repeated small print."""
    l, t, r, b = box
    w, h = _size(box)
    if min(w, h) < 22 or max(w / h, h / w) > 5:
        return False
    inset = max(2, round(0.03 * min(w, h)))
    crop = image[t + inset : b - inset, l + inset : r - inset]
    details = edges[t + inset : b - inset, l + inset : r - inset]
    density = cv.countNonZero(details) / details.size
    coarse = cv.resize(crop, (9, 9), interpolation=cv.INTER_AREA)
    spread = float(cv.meanStdDev(coarse)[1].max())
    return spread > 18 and 0.003 < density < 0.42


def _partition(image, edges, gradients, tags, box, depth=0):
    if depth >= 6:
        return [(box, 1.0)]
    candidates = sorted(_splits(box, gradients, tags), reverse=True)
    tested = []
    for _, axis, p, support, paired in candidates:
        if any(axis == a and abs(p - q) <= 3 for a, q in tested):
            continue
        tested.append((axis, p))
        if len(tested) > 12:
            break
        left, right = list(box), list(box)
        left[axis + 2] = p
        right[axis] = p
        children = [part for part in (left, right) if _scene(image, edges, part)]
        if not children:
            continue
        if len(children) < 2:
            # Only trim an unmistakable border adjacent to a secondary strip.
            removed = right if children[0] == left else left
            if support < 0.9 or _area(children[0]) < _area(box) * 0.5:
                continue
            if any(_intersection(removed, tag) == _area(tag) for tag in tags):
                continue
        if not paired and len(children) == 2 and min(_size(c)[axis] for c in children) < 0.14 * _size(box)[axis]:
            continue
        result = []
        for child in children:
            for rect, score in _partition(image, edges, gradients, tags, child, depth + 1):
                result.append((rect, min(score, max(support, 0.7 if paired else 0.0))))
        return result
    return [(box, 1.0)]


def _label_view(box, score, tags, labels):
    w, h = _size(box)
    badges = [
        tag
        for tag in tags
        if _intersection(box, tag) >= 0.9 * _area(tag)
        and min(tag[1] - box[1], box[3] - tag[3]) <= min(1.25 * _size(tag)[1], 0.11 * h)
    ]
    inside = [line for line in labels if _intersection(box, line["box"]) >= 0.86 * _area(line["box"])]
    inside = _inline_fragments(inside, badges)
    candidates = []
    for label in inside:
        rect = label["box"]
        x, y = _center(rect)
        vertical = min(y - box[1], box[3] - y) / h
        side = min(x - box[0], box[2] - x) / w
        if vertical > 0.24:
            continue
        badge = next((b for b in badges if _intersection(rect, b) > 0.7 * _area(rect)), None)
        priority = 0.0
        if badge:
            height = _size(badge)[1]
            crowded = any(
                b != badge
                and abs(_center(badge)[1] - _center(b)[1]) < 0.4 * height
                and max(b[0] - badge[2], badge[0] - b[2]) < height
                for b in badges
            )
            priority = 0.06 if crowded else 0.35
        candidates.append((priority - vertical - 0.12 * side, label))
    candidates.sort(key=lambda e: -e[0])
    title = (
        candidates[0][1]
        if candidates and (len(candidates) == 1 or candidates[0][0] - candidates[1][0] > 0.08)
        else None
    )
    return dict(
        box=box,
        labels=inside,
        badges=badges,
        title=title["text"] if title else None,
        title_box=title["box"] if title else None,
        score=round(score, 3),
    )


def analyze_views(image, state):
    """Return screen-pixel boundaries and local OCR labels, never a selected view.

    Only current visible text is attached. A title may be None even when a
    visual badge is present. Scores measure relative boundary support only.
    """
    _validate(image, 0)
    h, w = image.shape[:2]
    result = dict(
        views=[],
        source={k: state.get(k) for k in ("stream", "epoch", "seq", "ms", "expires_ms")},
        ambiguous=False,
        reason="no_split",
    )
    if state.get("width", w) != w or state.get("height", h) != h:
        return dict(result, reason="size_mismatch")
    if min(h, w) < 32:
        return result
    scale = min(1.0, 640 / max(w, h))
    small = cv.resize(image, (max(2, round(w * scale)), max(2, round(h * scale))), interpolation=cv.INTER_LINEAR)
    H, W = small.shape[:2]
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, 25, 65)
    gradients = _gradients(small)
    box = _content(gray, gradients)
    if min(_size(box)) < 22:
        return result
    tags = _tags(edges)
    # Rulings alone do not supply evidence of separate images.
    length = max(9, round(min(H, W) / 30))
    kernel = np.ones((1, length), np.uint8)
    rules = cv.bitwise_or(
        cv.morphologyEx(edges, cv.MORPH_OPEN, kernel), cv.morphologyEx(edges, cv.MORPH_OPEN, kernel.T)
    )
    parts = _partition(small, cv.subtract(edges, rules), gradients, tags, box)
    if len(parts) < 2:
        return result

    def screen(rect):
        return [round(v * (w / W if i % 2 == 0 else h / H)) for i, v in enumerate(rect)]

    tags = [screen(b) for b in tags]
    labels = _captions(list(_objects(state.get("objects", []), w, h)))
    views = [_label_view(screen(b), s, tags, labels) for b, s in parts]
    views.sort(key=lambda v: (v["box"][1], v["box"][0]))
    titles = [v["title"].casefold() for v in views if v["title"]]
    repeated = len(set(titles)) != len(titles)
    return dict(result, reason="duplicate_titles" if repeated else "observed", ambiguous=repeated, views=views)
