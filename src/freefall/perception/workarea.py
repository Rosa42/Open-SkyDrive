"""Screen-only proposals for an inset editing surface and its visible parts.

Coordinates are half-open screen pixels. No application identity, object class,
or interaction outcome is assumed. The caller owns temporal and action checks.
"""

from __future__ import annotations

from math import pi

import cv2 as cv
import numpy as np

from .controls import _area, _captions, _center, _components, _intersection, _iou
from .controls import _objects, _siblings, _size, _target, _union
from .visual_change import _validate


def _edges(image, box, margin):
    """Refine coarse sides at the median position of a strong normal gradient."""
    h, w = image.shape[:2]
    support = []
    refined = list(box)
    offsets = np.arange(-margin, margin + 1)
    for axis in (0, 1):
        along = 1 - axis
        samples = np.linspace(box[along], box[along + 2] - 1, 31)[2:-2].astype(int)
        for index in (axis, axis + 2):
            side = box[index]
            across = np.clip(side + offsets, 0, (h if axis else w) - 1)
            patch = image[across[:, None], samples] if axis else image[samples, across[:, None]]
            delta = np.abs(np.diff(patch.astype(np.int16), axis=0)).max(axis=2)
            strong = (np.ptp(patch, axis=0).max(axis=1) >= 12) & (delta.max(axis=0) >= 5)
            if strong.mean() < 0.65:
                return None
            support.append(float(strong.mean()))
            refined[index] = int(np.median(across[delta.argmax(axis=0)[strong] + 1]))
    return refined, min(support)


def _frames(image):
    """Coarse color boundaries suffice for pane proposals. Retain full-resolution positions."""
    H, W = image.shape[:2]
    scale = min(1.0, 480 / max(H, W))
    low = cv.resize(image, (max(1, round(W * scale)), max(1, round(H * scale))), interpolation=cv.INTER_LINEAR)
    h, w = low.shape[:2]
    grad = cv.morphologyEx(low, cv.MORPH_GRADIENT, None)
    proposals = []
    # Retain a dim inset only if the same rectangle survives both finer
    # segmentations. Every proposal still needs all four full-size edges.
    weaker = []
    for threshold in (13, 10, 8):
        smooth = cv.inRange(grad, (0, 0, 0), (threshold,) * 3)
        for c in cv.findContours(smooth, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, d = cv.boundingRect(c)
            if not 0.04 <= a * d / (w * h) <= 0.72 or cv.contourArea(c) < 0.74 * a * d:
                continue
            rect = [round(x * W / w), round(y * H / h), round((x + a) * W / w), round((y + d) * H / h)]
            if min(_size(rect)) < 32 or min(rect[0], rect[1], W - rect[2], H - rect[3]) <= 0:
                continue
            if threshold == 13:
                proposals.append(rect)
            elif threshold == 10:
                weaker.append(rect)
            elif any(_iou(rect, p) >= 0.96 for p in weaker) and not any(_iou(rect, p) >= 0.96 for p in proposals):
                proposals.append(rect)
    seen = []
    for rect in sorted(proposals, key=_area, reverse=True)[:24]:
        edges = _edges(image, rect, round(2.5 / scale) + 2)
        if edges:
            box, score = edges
            if min(_size(box)) >= 32 and all(_iou(box, other) < 0.76 for other in seen):
                seen.append(box)
                yield box, score
                if len(seen) >= 8:
                    break


def _contours(image, box):
    """Keep closed foreground outlines and measure local edge strength."""
    w, h = _size(box)
    margin = max(3, round(0.015 * min(w, h)))
    l, t, r, b = box
    l += margin
    t += margin
    crop = image[t : b - margin, l : r - margin]
    h, w = crop.shape[:2]
    scale = min(1.0, 432 / max(h, w))
    if scale < 1:
        crop = cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_LINEAR)
    blur = cv.GaussianBlur(crop, (3, 3), 0.7)
    edges = cv.Canny(blur, 14, 38, L2gradient=True)
    edges = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    outlines = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    H, W = edges.shape
    if len(outlines) > 1500:
        return []
    gradient = cv.morphologyEx(blur, cv.MORPH_GRADIENT, None)
    parts = []
    for c in outlines:
        x, y, a, d = cv.boundingRect(c)
        if (
            x <= 0
            or y <= 0
            or x + a >= W
            or y + d >= H
            or min(a, d) < max(3, 0.01 * min(H, W))
            or not 0.00015 <= a * d / (W * H) <= 0.52
        ):
            continue
        area = cv.contourArea(c)
        if area < 0.19 * a * d:
            continue
        contrast = float(np.median(gradient[c[:, 0, 1], c[:, 0, 0]].max(axis=1)))
        if contrast < 10:
            continue
        rect = [l + round(x * w / W), t + round(y * h / H), l + round((x + a) * w / W), t + round((y + d) * h / H)]
        parts.append(
            dict(
                box=rect, contrast=contrast, compactness=4 * pi * area / cv.arcLength(c, True) ** 2, fill=area / (a * d)
            )
        )
        if len(parts) > 80:
            return []
    return parts


def _inline(a, b):
    """Find close, baseline-aligned strokes even where OCR missed the line."""
    x, y, r, d = a["box"]
    l, t, u, v = b["box"]
    height = min(d - y, v - t)
    # Closing small edge gaps can unite several strokes into one wide outline.
    compactness = min(a["compactness"], b["compactness"])
    return (
        max(d - y, v - t) <= height * 1.55
        and abs(d - v) <= 0.40 * height
        and -0.12 * height <= max(x - u, l - r) <= 0.53 * height
        and max(r - x, u - l) <= (5 if compactness < 0.3 else 1.55) * height
        and compactness < 0.55
    )


def _similar(a, b):
    wa, ha = a["size"]
    wb, hb = b["size"]
    return (
        max(wa / wb, wb / wa, ha / hb, hb / ha) < 1.24
        and abs(a["compactness"] - b["compactness"]) < 0.14
        and abs(a["fill"] - b["fill"]) < 0.13
        and a["text_like"] == b["text_like"]
    )


def _elements(image, box, objects, labels):
    parts = _contours(image, box)
    for part in parts:
        # Associate strokes to an OCR line only if the line contains the stroke,
        # so that an interior label does not absorb the surrounding panel.
        part["line"] = next(
            (
                i
                for i, line in enumerate(labels)
                if _intersection(line["box"], part["box"]) > 0.72 * _area(part["box"])
                and _intersection(line["box"], box) > 0.90 * _area(line["box"])
            ),
            None,
        )

    def same_line(a, b):
        if a["line"] is not None and b["line"] is not None:
            return a["line"] == b["line"]
        return _inline(a, b)

    elements = []
    w, h = _size(box)
    for group in _components(parts, same_line):
        pieces = [parts[i] for i in group]
        rect = _union([p["box"] for p in pieces])
        x, y = _center(rect)
        a, d = _size(rect)
        matches = [line for line in labels if _iou(rect, line["box"]) > 0.39]
        ids = [i for line in matches for i in line["text_ids"]]
        compactness = sum(p["compactness"] for p in pieces) / len(group)
        text_like = bool(matches or len(group) > 1 or (a / d > 2.2 and compactness < 0.19))
        elements.append(
            dict(
                box=rect,
                center=[round(x), round(y)],
                relative=[(x - box[0]) / w, (y - box[1]) / h],
                size=[a, d],
                id=_target(rect, objects, ids),
                text=matches[0]["text"] if len(matches) == 1 else "",
                text_ids=ids,
                text_like=text_like,
                compactness=round(compactness, 3),
                fill=round(sum(p["fill"] * _area(p["box"]) for p in pieces) / _area(rect), 3),
                contrast=round(sum(p["contrast"] for p in pieces) / len(group), 1),
            )
        )
    for item in elements:
        peers = [p for p in elements if p is not item]
        similar = [p for p in peers if _similar(item, p)]
        item["repeated"] = bool(similar)
        rect = item["box"]
        item["control_like"] = item["fill"] > 0.86 and any(_siblings(rect, p["box"]) for p in similar)
        item["draggable"] = (
            not item["control_like"]
            and 0.001 <= _area(rect) / _area(box) < 0.45
            and not any(_intersection(rect, p["box"]) for p in peers)
        )
    return sorted(elements, key=lambda p: (p["box"][1], p["box"][0]))


def _typeset(box, items):
    """A centered label filling a strip or tightly spaced prose is weak evidence."""
    if not all(p["text_like"] for p in items):
        return False
    if len(items) == 1:
        item = items[0]
        return item["size"][1] > 0.21 * _size(box)[1] and all(abs(pos - 0.5) < 0.15 for pos in item["relative"])
    for prev, line in zip(items, items[1:]):
        a, b = prev["box"], line["box"]
        height = min(_size(a)[1], _size(b)[1])
        align = min(abs(a[0] - b[0]), abs(a[2] - b[2]), abs(_center(a)[0] - _center(b)[0]))
        if align > height or not -0.2 * height <= b[1] - a[3] <= 1.4 * height:
            return False
    return True


def analyze_workarea(image, state):
    """Describe the most supported inset surface in the current BGR frame.

    A draggable flag denotes a visibly isolated candidate only. IDs are current
    observations, or None. Relative centers are measured from the surface origin.
    Contrast uses 8-bit channel differences. Compactness is mean 4πA/P² over
    outlines. A score ranks this frame's hypotheses and is not a probability.
    """
    _validate(image, 0)
    h, w = image.shape[:2]
    result = dict(
        box=None,
        elements=[],
        score=0.0,
        ambiguous=False,
        reason="no_surface",
        source={k: state.get(k) for k in ("stream", "epoch", "seq", "ms", "expires_ms")},
    )
    if state.get("height", h) != h or state.get("width", w) != w:
        return dict(result, reason="size_mismatch")
    objects = list(_objects(state.get("objects", []), w, h))
    labels = _captions(objects)
    panes = [(box, boundary, _elements(image, box, objects, labels)) for box, boundary in _frames(image)]
    candidates = []
    for box, boundary, elements in panes:
        # A uniform rectangular mark can be a drawing element. Only a pane
        # with visible contents is evidence of a nested interface.
        if any(
            contents and 0.17 * _area(box) < _area(b) < 0.88 * _area(box) and _intersection(box, b) > 0.96 * _area(b)
            for b, _, contents in panes
        ):
            continue
        independent = [p for p in elements if p["draggable"]]
        if not independent or sum(p["control_like"] for p in elements) > len(independent) or _typeset(box, independent):
            continue
        nontext = any(not p["text_like"] for p in independent)
        extent = sum(_area(p["box"]) for p in independent) / _area(box)
        if extent > 0.50 or (not nontext and extent > 0.18):
            continue
        score = boundary * (_area(box) / (w * h)) ** 0.5 * (1 if nontext else 0.68)
        candidates.append((score, box, elements))
    candidates.sort(key=lambda c: -c[0])
    if not candidates:
        return result
    score, box, elements = candidates[0]
    if len(candidates) > 1 and candidates[1][0] > 0.83 * score:
        return dict(result, ambiguous=True, reason="competing_surfaces")
    return dict(result, box=box, elements=elements, score=round(score, 4), reason="observed")
