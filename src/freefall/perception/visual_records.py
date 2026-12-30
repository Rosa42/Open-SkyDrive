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


def _icon_region(image, box, labels, target):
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
    # The same channel maximum is evaluated once per sibling on a busy panel.
    blue, green, red = cv.split(cv.morphologyEx(crop, cv.MORPH_GRADIENT, None))
    gradient = cv.max(cv.max(blue, green), red)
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
    return crop, scale, *candidates[0]


def field_icon(image, box, labels, target):
    """Describe the unique shape for a field without retaining the source frame."""
    region = _icon_region(image, box, labels, target)
    if region is None:
        return None
    crop, _, (x, y, r, b), contour = region
    silhouette = np.zeros((b - y, r - x), np.uint8)
    cv.drawContours(silhouette, [contour], 0, 255, -1, offset=(-x, -y))
    shape = cv.resize(silhouette, (32, 32), interpolation=cv.INTER_LINEAR) > 127
    core = cv.erode(shape.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    colors = cv.resize(crop[y:b, x:r], (32, 32), interpolation=cv.INTER_LINEAR)
    colors[~core] = 0
    return Icon((r - x) / (b - y), shape, core, colors)


def _solid_detail(region, mark, box):
    """A filled spot embedded in a larger silhouette, not a separate printed stroke."""
    crop, scale, (x, y, r, b), contour = region
    origin = (box[0], box[1]) * 2
    l, t, u, v = (round((p - k) * scale) for p, k in zip(mark, origin, strict=True))
    w, h = u - l, v - t
    if min(w, h) < 5 or w * h > 0.32 * (r - x) * (b - y):
        return False
    if any(cv.pointPolygonTest(contour, (i, j), False) <= 0 for i in (l, u - 1) for j in (t, v - 1)):
        return False
    # Measure the central component, allowing OCR padding and slight off-centering.
    pad = max(2, min(w, h) // 3)
    patch = crop[max(y, t - pad) : min(b, v + pad), max(x, l - pad) : min(r, u + pad)]
    cx, cy = l + w // 2 - max(x, l - pad), t + h // 2 - max(y, t - pad)
    tone = np.median(patch[cy - 1 : cy + 2, cx - 1 : cx + 2], axis=(0, 1))
    mask = (np.abs(patch - tone).max(axis=2) <= 36).astype(np.uint8)
    contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    inside = [c for c in contours if cv.pointPolygonTest(c, (cx, cy), False) > 0]
    if len(inside) != 1:
        return False
    blob = inside[0]
    a, d, width, height = cv.boundingRect(blob)
    area = cv.contourArea(blob)
    return (
        min(a, d, patch.shape[1] - a - width, patch.shape[0] - d - height) > 0
        and 0.20 <= area / (w * h) <= 0.85
        and min(width, height) >= 0.7 * max(width, height)
        and mask[d : d + height, a : a + width].mean() >= 0.62
        and 4 * np.pi * area >= 0.70 * cv.arcLength(blob, True) ** 2
    )


def embedded_detail(image, cells, index, mark):
    """Verify an interior detail against independently identified sibling pictograms."""
    if not 0 <= index < len(cells):
        return False
    positions = []
    for i, (box, label) in enumerate(cells):
        region = _icon_region(image, box, [label], 0)
        if region is None or (i == index and not _solid_detail(region, mark, box)):
            return False
        crop, _, (x, y, r, b), _ = region
        positions.append(((x + r) / (2 * crop.shape[1]), (y + b) / (2 * crop.shape[0])))
    return all(max(axis) - min(axis) <= 0.16 for axis in zip(*positions))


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


def combined_icon(image, cells, index, mark):
    """Does a larger tracked region span one aligned pictogram and its label?"""
    if len(cells) < 3 or not 0 <= index < len(cells) or any(len(labels) != 2 for _, labels in cells):
        return False
    card, labels = cells[index]
    if any(mark[i] < card[i] or mark[i + 2] > card[i + 2] for i in (0, 1)):
        return False

    def intersection(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

    matched = [j for j, label in enumerate(labels) if intersection(mark, label)]
    if len(matched) != 1:
        return False
    j = matched[0]
    label = labels[j]
    overlap = intersection(mark, label)
    area = (mark[2] - mark[0]) * (mark[3] - mark[1])
    if overlap < 0.25 * area or overlap < 0.4 * (label[2] - label[0]) * (label[3] - label[1]):
        return False
    centers = []
    for i, (box, pair) in enumerate(cells):
        region = _icon_region(image, box, pair, j)
        if region is None:
            return False
        _, scale, (x, y, r, b), contour = region
        if cv.contourArea(contour) < 0.55 * (r - x) * (b - y):
            return False
        icon = [round(a / scale + start) for a, start in zip((x, y, r, b), (*box[:2], *box[:2]), strict=True)]
        if i == index:
            # Exclude a solid glyph and ordinary anti-aliased text. The
            # interior itself needs distinct chromatic regions, independent
            # of brightness, background, and the outline of the shape.
            mask = np.zeros((b - y, r - x), np.uint8)
            cv.drawContours(mask, [contour], 0, 1, -1, offset=(-x, -y))
            core = cv.erode(mask, np.ones((5, 5), np.uint8), borderValue=0)
            pixels = region[0][y:b, x:r][core > 0].astype(np.int16)
            if len(pixels) < 64:
                return False
            chroma = pixels - pixels[:, :1]
            lo, hi = np.percentile(chroma, [15, 85], axis=0)
            if max(hi - lo) < 48:
                return False
            shared = intersection(mark, icon)
            if (
                shared < 0.90 * (icon[2] - icon[0]) * (icon[3] - icon[1])
                or overlap + shared < 0.8 * area or intersection(icon, label)
            ):
                return False
        centers.append(tuple(
            ((icon[k] + icon[k + 2]) / 2 - box[k]) / (box[k + 2] - box[k]) for k in (0, 1)
        ))
    return all(max(axis) - min(axis) <= 0.1 for axis in zip(*centers))
