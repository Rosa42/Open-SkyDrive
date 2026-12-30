"""Recheck an independently seen callout subject in the current pointer neighborhood.

The owner enforces stream, age, single-callout scope and revision boundaries.
No interpreted requests, IDs, decisions or references to old frames are retained.
"""

from dataclasses import dataclass, field
from hashlib import sha256
import json

import cv2 as cv
import numpy as np

from freefall.perception import symbol_memory, visual_clauses as vc
from freefall.perception.controls import _iou


@dataclass(frozen=True, eq=False)
class _Hint:
    shape: tuple
    pane: tuple
    pointer: tuple
    side: int
    fragments: tuple
    origin: tuple
    patch: np.ndarray = field(repr=False)


def _box(image, rect):
    if not isinstance(rect, (tuple, list)) or len(rect) != 4 or any(type(v) is not int for v in rect):
        return None
    x, y, r, b = rect
    if 0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]:
        return x, y, r, b


def _site(image, clause, *, missing):
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or not isinstance(clause, dict)
        or clause.get("kind") != "bubble"
        or clause.get("ambiguous") is not False
        or clause.get("missing") != (["subject"] if missing else [])
        or "subject" not in clause
        or (clause["subject"] is None) != missing
        or not isinstance(clause.get("fragments"), (list, tuple))
        or not clause.get("fragments")
        or type(clause.get("confidence")) not in (float, int)
        or not 0.78 <= clause["confidence"] <= 1
    ):
        return None
    pane = _box(image, clause.get("box"))
    pointer = _box(image, clause.get("pointer"))
    if not pane or not pointer or min(pane[2] - pane[0], pane[3] - pane[1]) < 10:
        return None
    color, quality = vc._rim(vc._crop(image, pane))
    if quality < 0.85 or vc._contrast(image, pane, color) < 0.80:
        return None
    pointers = list(vc._pointers(image, pane, color))
    if len(pointers) != 1 or pointers[0][0] != pointer:
        return None
    # Negative check only. A changed tag, glyph or reading must invalidate
    # the hint even if the pointer and subject appear to be identical.
    checks = []
    for part in clause["fragments"]:
        if not isinstance(part, dict):
            return None
        box = _box(image, part.get("box"))
        text = part.get("text", "")
        if not box or vc._inside(box, pane) != 1 or not isinstance(text, str) or not part.get("kind"):
            return None
        pixels = vc._crop(image, box)
        # A tone change or even a single interior stroke invalidates the
        # reference. Margins can contain compression noise from the moving
        # rim. Include them in a separate, exact grid of local mean colors.
        margin = min(pixels.shape[:2]) // 7
        center = pixels[margin:-margin, margin:-margin] if margin else pixels
        means = cv.resize(pixels, (4, 4), interpolation=cv.INTER_AREA)
        identity = (box, part["kind"], text, part.get("stroke"), part.get("bgr"))
        try:
            check = sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode())
        except (TypeError, ValueError):
            return None
        check.update(center.tobytes())
        check.update(means.tobytes())
        checks.append(check.digest())
    return pane, pointer, pointers[0][1], tuple(checks)


def _window(image, pointer, side, size):
    """Search along the pointer normal only. Bounds are relative to the subject."""
    axis = int(side < 2)
    bounds = []
    for i, length in enumerate(size):
        before, after = 1.4, 1.4
        if i == axis:
            before, after = (0.45, 1.8) if side % 2 == 0 else (1.8, 0.45)
        bounds.append(
            (
                max(0, round(pointer[i] - before * length)),
                min(image.shape[1 - i], round(pointer[i + 2] + after * length)),
            )
        )
    (x, r), (y, b) = bounds
    return x, y, r, b


def _peak(search, patch, threshold):
    h, w = patch.shape[:2]
    if search.shape[0] < h * 1.5 or search.shape[1] < w * 1.5:
        return None
    scores = cv.matchTemplate(search, patch, cv.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv.minMaxLoc(scores)
    if score < threshold:
        return None
    scores[max(0, y - h // 4) : y + h // 4 + 1, max(0, x - w // 4) : x + w // 4 + 1] = -1
    if score - cv.minMaxLoc(scores)[1] >= 0.25:
        return x, y


def _edges(image):
    a, b, c = cv.split(cv.morphologyEx(image, cv.MORPH_GRADIENT, None))
    return cv.max(a, cv.max(b, c))


def _locate(image, pane, pointer, hint):
    patch = hint.patch
    h, w = patch.shape[:2]
    unit = pane[3] - pane[1]
    window = _window(image, pointer, hint.side, (w, h))
    crop = vc._crop(image, window)
    peak = _peak(crop, patch, 0.90)
    if not peak or _peak(_edges(crop), _edges(patch), 0.80) != peak:
        return None
    x, y = window[0] + peak[0], window[1] + peak[1]
    box = x, y, x + w, y + h
    if not vc._subjects(pointer, hint.side, [box], unit) or vc._inside(box, pane):
        return None
    for i, length in enumerate((w, h)):
        shift = box[i] - hint.origin[i] - (pointer[i] - hint.pointer[i])
        if abs(shift) > max(2, length * 0.12):
            return None
    # Even a visually different object can compete for the same pointer.
    nearby = vc._local_symbols(image, pointer, 2.3 * unit)
    candidates = vc._subjects(pointer, hint.side, nearby, unit)
    if len(candidates) > 1 or any(_iou(box, other) < 0.8 for other in candidates):
        return None
    source = symbol_memory._describe(patch, (0, 0, w, h))
    current = symbol_memory._describe(image, box)
    if source and current and symbol_memory._score(source, current) >= 0.90:
        return box


def capture(image, clause):
    """Take a detached hint only from a unique, already observed subject."""
    site = _site(image, clause, missing=False)
    if not site:
        return None
    pane, pointer, side, fragments = site
    origin = _box(image, clause["subject"])
    unit = pane[3] - pane[1]
    if not origin or not vc._subjects(pointer, side, [origin], unit) or vc._inside(origin, pane):
        return None
    patch = vc._crop(image, origin).copy()
    if min(patch.shape[:2]) < 10 or max(patch.shape[:2]) > 2.3 * unit or _edges(patch).std() < 6:
        return None
    patch.setflags(write=False)
    hint = _Hint(image.shape, pane, pointer, side, fragments, origin, patch)
    if _locate(image, pane, pointer, hint) == origin:
        return hint


def recover(image, clause, hint):
    """Return the freshly measured box or abstain. Never replace an observed subject."""
    if not isinstance(hint, _Hint):
        return None
    site = _site(image, clause, missing=True)
    if not site or image.shape != hint.shape:
        return None
    pane, pointer, side, fragments = site
    if side != hint.side or fragments != hint.fragments:
        return None
    for old, current in ((hint.pane, pane), (hint.pointer, pointer)):
        span = min(old[2] - old[0], old[3] - old[1])
        if max(abs(i - j) for i, j in zip(old, current)) > max(2, 0.06 * span):
            return None
    return _locate(image, pane, pointer, hint)


@dataclass(frozen=True)
class Detection:
    """A current box only, never a cross-frame hint."""

    box: tuple


def discover(image, clause):
    """Measure one missing subject from two independent transforms of current pixels."""
    site = _site(image, clause, missing=True)
    if not site:
        return None
    pane, pointer, side, _ = site
    parts = clause["fragments"]
    tags = [p for p in parts if p["kind"] == "tag"]
    if len(tags) != 1 or tags[0].get("text") or any(p.get("stroke") for p in parts):
        return None
    part = tags[0]
    tag = tuple(part["box"])
    group = _box(image, part.get("group_box", tag))
    if not group or vc._inside(tag, group) != 1 or vc._inside(group, pane) != 1:
        return None
    if len(parts) != 1:
        # Allow additional data only in a distinct, completely read group.
        # Never pass a subset of the fragments on to the parser.
        siblings = [p for p in parts if p is not part]
        if (
            part.get("group") is None or sum(p["kind"] == "number" for p in siblings) != 1
            or any(p.get("group") != siblings[0].get("group") for p in siblings)
            or any(type(p.get("confidence")) not in (int, float) or not 0.8 <= p["confidence"] <= 1 for p in parts)
        ):
            return None
        for sibling in siblings:
            area = _box(image, sibling.get("group_box"))
            if (
                sibling["kind"] not in ("number","symbol")
                or sibling.get("group") is None or sibling["group"] == part["group"]
                or not area or vc._inside(area, pane) != 1 or vc._inside(sibling["box"], area) != 1
                or vc._inside(area, group) or (sibling["kind"] == "symbol" and sibling.get("text"))
            ):
                return None
    unit = pane[3] - pane[1]
    radius = round(2.3 * unit)
    x, y = max(0, pointer[0] - radius), max(0, pointer[1] - radius)
    crop = image[y : pointer[3] + radius, x : pointer[2] + radius]

    def hits(view):
        # Treat even nested competitors as distinct observations.
        result = []
        for l, t, r, b in symbol_memory.propose_symbols(view):
            box = x + l, y + t, x + r, y + b
            if vc._subjects(pointer, side, [box], unit):
                result.append(box)
        return result

    if hits(crop):
        return None
    enhanced = cv.addWeighted(crop, 2, cv.GaussianBlur(crop, (5, 5), 1), -1, 0)
    first = hits(enhanced)
    second = hits(cv.cvtColor(crop, cv.COLOR_BGR2HSV))
    if len(first) > 1 or len(second) > 1:
        return None
    if first and second:
        a, b = first[0], second[0]
        if max(abs(u - v) for u, v in zip(a, b)) > 1 or _iou(a, b) < 0.90:
            return None
        candidates = (a, b)
    else:
        if __package__:
            from . import slot_boundary
        else:
            import slot_boundary
        pair = slot_boundary.pair(crop, (x,y), pointer, side, unit)
        if not pair:
            return None
        # A weak response from another detector can veto the new evidence
        # but never establish the subject on its own.
        extras = first + second
        if any(_iou(view, item) < 0.90 for view in pair for item in extras):
            return None
        candidates = (*pair, *extras)
    if any(symbol_memory.spanning_stroke(image, rect) for rect in {tag, group}):
        return None
    # Reuse the raw search and gradient. A competing peak anywhere in the
    # pointer neighborhood invalidates either projection.
    edges = _edges(crop)
    descriptors = []
    for rect in dict.fromkeys(candidates):
        patch = vc._crop(image, rect)
        if vc._inside(rect, pane) or min(patch.shape[:2]) < 10 or max(patch.shape[:2]) > 2.3 * unit:
            return None
        edge = _edges(patch)
        peak = rect[0] - x, rect[1] - y
        if edge.std() < 6 or _peak(crop, patch, 0.90) != peak or _peak(edges, edge, 0.80) != peak:
            return None
        descriptor = symbol_memory._describe(image, rect)
        if descriptor is None or any(symbol_memory._score(descriptor, d) < 0.90 for d in descriptors):
            return None
        descriptors.append(descriptor)
    subject = candidates[0]
    if len(parts) != 1:
        if __package__:
            from . import slot_evidence
        else:
            import slot_evidence
        parsed = slot_evidence.parse(dict(clause, subject=subject, missing=[]), image)
        if (
            not parsed or set(parsed) != {"kind", "subject", "tag", "time"}
            or parsed["kind"] != "request" or tuple(parsed["tag"]) != tag or parsed["subject"] != subject
        ):
            return None
    return Detection(subject)
