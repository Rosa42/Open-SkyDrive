"""Session-local icon evidence for labeled fields in repeated surfaces.

Only a small masked thumbnail is kept. The descriptor does not identify
classes, select a label or authorize an operation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log

import cv2 as cv
import numpy as np


@dataclass(eq=False, frozen=True)
class Icon:
    aspect: float
    shape: np.ndarray
    core: np.ndarray
    colors: np.ndarray


def _distance(box, label):
    """Distance to an aligned label, allowing either axis and either side."""
    x, y, r, b = box
    l, t, u, v = label
    dx = max(0, x - u, l - r)
    dy = max(0, y - v, t - b)
    if dx and dy:
        return float("inf")
    if dx + dy > max(r - x, b - y):
        return float("inf")
    return dx + dy


def field_icon(image, box, labels, target):
    """Find one compact shape adjacent to this field, excluding all text.

    The field must be its unique closest aligned label. Multiple icons at
    the same field, or one icon shared between fields, supply no evidence.
    """
    if not 0 <= target < len(labels):
        return None
    l, t, u, v = box
    if not (0 <= l < u <= image.shape[1] and 0 <= t < v <= image.shape[0]) or min(u - l, v - t) < 20:
        return None
    crop = image[t:v, l:u]
    scale = min(1, 256 / max(u - l, v - t))
    if scale < 1:
        crop = cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    h, w = crop.shape[:2]
    gradient = cv.morphologyEx(crop, cv.MORPH_GRADIENT, None).max(axis=2)
    split, _ = cv.threshold(gradient, 0, 255, cv.THRESH_OTSU)
    edges = cv.compare(gradient, max(22, 0.5 * split), cv.CMP_GT)
    pad = max(3, round(min(h, w) * 0.05))
    edges[:pad] = edges[-pad:] = 0
    edges[:, :pad] = edges[:, -pad:] = 0
    fields = []
    for rect in labels:
        x, y, r, b = (round((a - k) * scale) for a, k in zip(rect, (l, t, l, t), strict=True))
        if not 0 <= x < r <= w or not 0 <= y < b <= h:
            return None
        fields.append((x, y, r, b))
        cv.rectangle(edges, (x - 1, y - 1), (r + 1, b + 1), 0, -1)
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    candidates = []
    for contour in contours:
        x, y, width, height = cv.boundingRect(contour)
        if min(width, height) < 9 or max(width, height) > 3 * min(width, height):
            continue
        if min(x, y, w - x - width, h - y - height) <= pad or cv.contourArea(contour) < 0.30 * width * height:
            continue
        bounds = (x, y, x + width, y + height)
        distances = [_distance(bounds, rect) for rect in fields]
        distance = distances[target]
        if distance == float("inf") or distance != min(distances):
            continue
        if sum(d <= distance + 1 for d in distances) != 1:
            return None
        candidates.append((bounds, contour))
    if len(candidates) != 1:
        return None
    (x, y, r, b), contour = candidates[0]
    silhouette = np.zeros((b - y, r - x), np.uint8)
    cv.drawContours(silhouette, [contour], 0, 255, -1, offset=(-x, -y))
    shape = cv.resize(silhouette, (32, 32), interpolation=cv.INTER_LINEAR) > 127
    core = cv.erode(shape.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    colors = cv.resize(crop[y:b, x:r], (32, 32), interpolation=cv.INTER_LINEAR)
    colors[~core] = 0
    return Icon((r - x) / (b - y), shape, core, colors)


def _compare(a, b):
    aspect = abs(log(a.aspect / b.aspect))
    overlap = float(np.count_nonzero(a.shape & b.shape) / np.count_nonzero(a.shape | b.shape))
    common = a.core & b.core
    if common.mean() < 0.08:
        return 0.0, False
    error = float(cv.absdiff(a.colors, b.colors)[common].mean() / 255)
    score = 1 - 0.2 * aspect - 0.5 * (1 - overlap) - 1.5 * error
    # For a uniformly filled mark, the silhouette carries nearly all the
    # shape evidence. Two different silhouettes may share the same fill.
    flat = min(float(icon.colors[icon.core].std(axis=0).max()) for icon in (a, b)) < 10
    supported = aspect <= 0.3 and overlap >= (0.92 if flat else 0.75) and error <= 0.11 and score >= 0.72
    return score, supported


def verify_icons(learned, visible, source, destination):
    """Require reciprocal uniqueness even relative to weak competitors."""
    if min(len(learned), len(visible)) < 2 or not 0 <= source < len(learned) or not 0 <= destination < len(visible):
        return None
    if any(icon is None for icon in (*learned, *visible)):
        return None
    a, b = learned[source], visible[destination]
    score, strong = _compare(a, b)
    if not strong:
        return None
    other_visible = max(_compare(a, icon)[0] for i, icon in enumerate(visible) if i != destination)
    other_learned = max(_compare(icon, b)[0] for i, icon in enumerate(learned) if i != source)
    if score - max(other_learned, other_visible) < 0.10:
        return None
    return dict(
        score=round(score, 4),
        visible_margin=round(score - other_visible, 4),
        learned_margin=round(score - other_learned, 4),
    )
