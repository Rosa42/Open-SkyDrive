"""Bind measured headers to a cyclic clock and a separate set of visual tags.

Input images are uint8 BGR. All boxes are half-open xyxy. This module neither
runs OCR nor provides a vocabulary of expected labels or colors.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import re
from unicodedata import normalize

import cv2 as cv
import numpy as np

from .visual_change import _validate

_DAY = 24 * 60
_SIMILAR = str.maketrans({"o": "0", "i": "1", "l": "1", "|": "1", "z": "2", "s": "5", "b": "8", "_": "?"})


def _box(image, box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if any(not isinstance(v, Integral) or isinstance(v, bool) for v in box):
        return None
    x, y, r, b = map(int, box)
    if 0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]:
        return [x, y, r, b]
    return None


def _reading(text):
    """Return candidate minutes and whether this is a literal clock reading."""
    if not isinstance(text, str) or len(text) > 20:
        return None
    original = "".join(normalize("NFKC", text).casefold().split())
    literal = bool(re.fullmatch(r"[0-9]{1,2}:[0-9]{2}", original))
    if not literal and len(re.findall(r"[^0-9:]", original)) > 1:
        return None
    text = original.translate(_SIMILAR)
    if re.fullmatch(r"[0-9]{4}", text):
        text = text[:2] + ":" + text[2:]
    if not re.fullmatch(r"[0-9?]{1,2}:[0-9?]{2}", text):
        return None
    choices = set()
    for digit in "0123456789" if "?" in text else "0":
        hour, minute = map(int, text.replace("?", digit).split(":"))
        if hour < 24 and minute < 60:
            choices.add(hour * 60 + minute)
    return choices, literal


def _at(label, rect):
    x, y, r, b = label
    l, t, u, v = rect
    overlap = max(0, min(r, u) - max(x, l)) * max(0, min(b, v) - max(y, t))
    smaller = min((r - x) * (b - y), (u - l) * (v - t))
    return (
        overlap >= 0.65 * smaller
        and abs(x + r - l - u) <= 0.8 * (r - x)
        and abs(y + b - t - v) <= 0.8 * (b - y)
        and u - l <= 2 * (r - x)
        and v - t <= 2 * (b - y)
    )


def _clock(image, headers, readings):
    candidates = []
    anchors = []
    for i, header in enumerate(headers):
        here = [value for rect, value in readings if _at(header, rect)]
        if not here:
            return "unknown", None
        x, y, r, b = header
        if np.ptp(image[y:b, x:r], axis=(0, 1)).max() < 12:
            return "unknown", None
        possible = set.intersection(*(choices for choices, _ in here))
        if not possible:
            return "ambiguous", None
        if any(exact for _, exact in here):
            anchors.append((i, next(iter(possible))))
        candidates.append(possible)
    if len(anchors) < 2:
        return "unknown", None
    # Positive visual progression over less than one full day. Two literal
    # anchors fix the step, even if midnight falls between them.
    (i, start), (j, second) = anchors[:2]
    step, remainder = divmod((second - start) % _DAY, j - i)
    if step == 0 or remainder or step * (len(headers) - 1) >= _DAY:
        return "ambiguous", None
    minutes = [(start + (k - i) * step) % _DAY for k in range(len(headers))]
    if any(t not in possibilities for t, possibilities in zip(minutes, candidates)):
        return "ambiguous", None
    exact = {index for index, _ in anchors}
    return "observed", dict(
        times=[f"{t // 60:02}:{t % 60:02}" for t in minutes],
        step_minutes=step,
        repaired_indices=[index for index in range(len(headers)) if index not in exact],
    )


def _failure(status):
    return dict(
        status=status,
        time_axis=None,
        times=[],
        time_boxes=[],
        tag_axis=None,
        tag_boxes=[],
        step_minutes=None,
        repaired_indices=[],
    )


def bind_axes(image, grid, objects=()):
    """Bind fresh OCR observations to a measured slot_grid result.

    Require two independent literal clock labels. Partial readings can
    corroborate the inferred interval but cannot supply an anchor. Never
    fill a wholly unobserved label. Index zero means top or left.
    """
    _validate(image, 0)
    if grid.get("status") != "observed":
        return _failure("ambiguous" if grid.get("status") == "ambiguous" else "unknown")
    shape = grid.get("shape", ())
    if len(shape) != 2:
        return _failure("unknown")
    headers = {}
    for axis, direction, count in (("row", 1, shape[0]), ("col", 0, shape[1])):
        status = grid.get("header_status", {}).get(axis, "observed")
        if status != "observed":
            return _failure("ambiguous" if status == "ambiguous" else "unknown")
        boxes = [_box(image, box) for box in grid.get("headers", {}).get(axis, ())]
        if len(boxes) != count or len(boxes) < 2 or not all(boxes):
            return _failure("unknown")
        boxes.sort(key=lambda box: box[direction])
        if any(a[direction + 2] > b[direction] for a, b in zip(boxes, boxes[1:])):
            return _failure("ambiguous")
        headers[axis] = boxes
    readings = []
    for obj in objects:
        if not isinstance(obj, dict) or obj.get("status") in ("missing", "ambiguous", "reappeared"):
            continue
        confidence = obj.get("confidence", 1)
        if type(confidence) not in (int, float) or not 0.8 <= confidence <= 1:
            continue
        box = _box(image, obj.get("box"))
        stamp = _reading(obj.get("text"))
        if box and stamp:
            readings.append((box, stamp))
    results = {axis: _clock(image, line, readings) for axis, line in headers.items()}
    found = [axis for axis, (status, _) in results.items() if status == "observed"]
    if len(found) > 1 or any(status == "ambiguous" for status, _ in results.values()):
        return _failure("ambiguous")
    if not found:
        return _failure("unknown")
    axis = found[0]
    other = "row" if axis == "col" else "col"
    if any(_describe(image, box) is None for box in headers[other]):
        return _failure("unknown")
    return dict(
        status="observed",
        time_axis=axis,
        time_boxes=headers[axis],
        tag_axis=other,
        tag_boxes=headers[other],
        **results[axis][1],
    )


@dataclass
class _Tag:
    tone: np.ndarray
    mask: np.ndarray | None
    ink: np.ndarray | None


def _background_distance(crop, tone):
    """Measure ink against a smooth gradient supported at both opposite margins."""
    flat = np.max(np.abs(crop - tone), axis=2)
    profiles = []
    for axis in (1, 0):
        profile = np.median(crop, axis=axis)
        extent = np.ptp(profile, axis=0)
        dominant = int(np.argmax(extent))
        if extent[dominant] < 9 or np.max(np.abs(np.diff(profile, axis=0))) > 7:
            continue
        if abs(profile[-1, dominant] - profile[0, dominant]) < 0.85 * extent[dominant]:
            continue
        residual = np.max(np.abs(crop - np.expand_dims(profile, axis=axis)), axis=2)
        direction = residual if axis else residual.T
        margin = max(2, round(0.12 * direction.shape[1]))
        if max(np.percentile(side, 90) for side in (direction[:, :margin], direction[:, -margin:])) < 9:
            profiles.append(residual)
    return profiles[0] if len(profiles) == 1 else flat


def _describe(image, box):
    bounds = _box(image, box)
    if not bounds:
        return None
    x, y, r, b = bounds
    if min(r - x, b - y) < 8:
        return None
    pad = max(1, round(0.10 * min(r - x, b - y)))
    crop = image[y + pad : b - pad, x + pad : r - pad]
    scale = min(1.0, 256 / max(crop.shape[:2]))
    if min(crop.shape[:2]) * scale < 4:
        return None
    if scale < 1:
        crop = cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    tone = np.median(crop, axis=(0, 1))
    distance = _background_distance(crop, tone)
    threshold = max(14, min(40, np.percentile(distance, 98) * 0.22))
    mask = (distance > threshold).astype(np.uint8)
    if mask.mean() > 0.50:
        return None
    # Ignore channel noise without assuming the symbol is one connected shape.
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    largest = stats[1:, cv.CC_STAT_AREA].max(initial=0)
    keep = stats[:, cv.CC_STAT_AREA] >= max(4, 0.001 * mask.size, largest * 0.02)
    keep[0] = False
    # A bounding rectangle can expose a sliver of the surrounding panel
    # at each rounded corner. Such fragments are not part of the glyph.
    for j in np.flatnonzero(keep):
        l, t, w, h, _ = stats[j]
        corner = (l == 0 or l + w == mask.shape[1]) and (t == 0 or t + h == mask.shape[0])
        if corner and w < mask.shape[1] * 0.25 and h < mask.shape[0] * 0.25:
            keep[j] = False
    mask = keep[labels].astype(np.uint8)
    if count < 2 or mask.sum() < max(8, 0.008 * mask.size):
        # A uniform swatch needs a visible boundary. Do not match an empty
        # portion of a panel as though it were a separate color label.
        surround = image[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad]
        if surround.shape[:2] != image.shape[:2] and np.ptp(surround, axis=(0, 1)).max() < 16:
            return None
        return _Tag(tone, None, None)
    l, t, w, h = cv.boundingRect(mask)
    if min(w, h) < 3:
        return None
    ink = np.median(crop[mask != 0], axis=0)
    # Normalize a glyph independently of the amount of space around it.
    u, v = round(40 * w / max(w, h)), round(40 * h / max(w, h))
    if min(u, v) < 3:
        return None
    binary = np.zeros((40, 40), np.uint8)
    a, d = (40 - u) // 2, (40 - v) // 2
    binary[d : d + v, a : a + u] = cv.resize(mask[t : t + h, l : l + w], (u, v), interpolation=cv.INTER_NEAREST)
    return _Tag(tone, binary, ink)


def _shape(a, b):
    if a.mask is None or b.mask is None:
        return 0.0
    union = cv.countNonZero(a.mask | b.mask)
    overlap = cv.countNonZero(a.mask & b.mask) / max(1, union)
    # Rescaling introduces a one-pixel quantization band. Discount a width
    # difference only if every stroke is still supported in both directions.
    if overlap > 0.55 and all(
        not cv.countNonZero(src.mask & (1 - cv.dilate(dst.mask, None))) for src, dst in ((a, b), (b, a))
    ):
        return 0.5 * (1 + overlap)
    return overlap


def match_tag(reference_image, box, image, axes):
    """Return a unique zero-based visual tag index, or None on uncertainty.

    A distinctive fill can identify a swatch. Repeated backgrounds require
    distinctive inner geometry. Conflicting fill and shape evidence abstain.
    """
    return TagMatcher(image, axes)(reference_image, box)


class TagMatcher:
    """Compare multiple historical patches against one observed set of headers.

    Construct once per current observation. Never cache a match across frames.
    """

    def __init__(self, image, axes):
        _validate(image, 0)
        self.tags = (
            [_describe(image, rect) for rect in axes.get("tag_boxes", ())] if axes.get("status") == "observed" else []
        )
        self.patches = {}

    def __call__(self, reference_image, box):
        _validate(reference_image, 0)
        h, w = reference_image.shape[:2]
        if reference_image.nbytes <= 65536 and _box(reference_image, box) == [0, 0, w, h]:
            key = reference_image.shape, reference_image.tobytes()
            if key in self.patches:
                return self.patches[key]
            result = _match_tag(_describe(reference_image, box), self.tags)
            if len(self.patches) < 32:
                self.patches[key] = result
            return result
        return _match_tag(_describe(reference_image, box), self.tags)


def _match_tag(ref, tags):
    if ref is None or len(tags) < 2 or any(tag is None for tag in tags):
        return None
    distances = [float(np.max(np.abs(ref.tone - tag.tone))) for tag in tags]
    near = sorted(range(len(tags)), key=distances.__getitem__)
    a, b = near[:2]
    color = a if distances[a] <= 24 and distances[b] - distances[a] >= 18 else None
    shapes = [_shape(ref, tag) for tag in tags]
    i, j = sorted(range(len(tags)), key=shapes.__getitem__, reverse=True)[:2]
    shape = i if shapes[i] >= 0.80 and shapes[i] - shapes[j] >= 0.10 else None
    if color is not None and shape is not None and color != shape:
        return None
    if color is not None:
        if ref.mask is not None and tags[color].mask is not None and shapes[color] < 0.72:
            return None
        return color
    if shape is None or np.max(np.abs(ref.ink - tags[shape].ink)) > 45:
        return None
    return shape
