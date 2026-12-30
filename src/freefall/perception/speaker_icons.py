"""Recover a visible key from its previously confirmed field illustration.

The caller owns the lifetime of the roster, the speech interval and any OCR
conflict checks. A visible illustration alone does not establish who spoke.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .visual_change import _validate
from .visual_records import Icon, _compare, field_icon


def _smooth(icon):
    """Reduce rasterization differences without bleeding in a new background."""
    if icon is None or icon.core.mean() < 0.08:
        return None
    mask = icon.core
    weights = cv.GaussianBlur(mask.astype(np.float32), (0, 0), 1)
    diffuse = cv.GaussianBlur(icon.colors.astype(np.float32), (0, 0), 1)
    colors = np.zeros_like(icon.colors)
    colors[mask] = np.rint(diffuse[mask] / weights[mask, None]).astype(np.uint8)
    if cv.meanStdDev(colors, mask=mask.view(np.uint8))[1].max() < 10:
        return None
    return Icon(icon.aspect, icon.shape, mask, colors)


def _similarity(a, b):
    """Require matching outline, color and contrast placement in the interior."""
    # Cheap rejection before the masked appearance comparison. A key cannot
    # be supported if its outline is distorted or its interior color differs.
    if max(a.aspect, b.aspect) > 1.36 * min(a.aspect, b.aspect):
        return 0.0
    common = a.core & b.core
    delta = cv.mean(cv.absdiff(a.colors, b.colors), mask=common.view(np.uint8))[:3]
    if sum(delta) > 3 * 255 * 0.2:
        return 0.0
    score, supported = _compare(a, b)
    if score < 0.65:
        return max(0.0, score)
    x, y = (icon.colors[common].astype(np.float32) for icon in (a, b))
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    if not norm:
        return 0.0
    texture = float(np.vdot(x, y) / norm)
    agreement = 0.75 * score + 0.25 * texture
    if not supported or texture < 0.78:
        # A weak competitor can block a match but cannot win one.
        return min(0.8, agreement)
    return min(1.0, agreement)


def learn(image, rows):
    """Return session-local references, or None for an incomplete/ambiguous set.

    Supply only confirmed key/value records for the given source frame.
    'key' denotes the first field, independent of screen orientation.
    """
    if image is None:
        return None
    _validate(image, 0)
    keys = set()
    examples = []
    for row in rows:
        fields = row.get("fields", ())
        key = row.get("key")
        if not isinstance(key, str) or not key.strip() or not row.get("stable") or row.get("ambiguous"):
            return None
        if not row.get("box") or len(fields) != 2 or any(f.get("ambiguous") or not f.get("box") for f in fields):
            return None
        normalized = " ".join(key.casefold().split())
        if normalized in keys or fields[0].get("text", key) != key:
            return None
        icon = _smooth(field_icon(image, row["box"], [f["box"] for f in fields], 0))
        if icon is None or any(_similarity(icon, ref) > 0.92 for _, ref in examples):
            return None
        keys.add(normalized)
        examples.append((key, icon))
    return tuple(examples) if len(examples) >= 2 else None


def _visible(image):
    """Propose compact visible components, including those inside larger panels."""
    # Mirror the extraction in visual_records.field_icon. Here a label and
    # enclosing card may both be absent, so the whole frame is searched.
    a, b, c = cv.split(cv.morphologyEx(image, cv.MORPH_GRADIENT, None))
    gradient = cv.max(a, cv.max(b, c))
    split, _ = cv.threshold(gradient, 0, 255, cv.THRESH_OTSU)
    edges = cv.compare(gradient, max(22, 0.5 * split), cv.CMP_GT)
    closed = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    height, width = image.shape[:2]
    contours = cv.findContours(closed, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)[0]
    for c in contours:
        x, y, w, h = cv.boundingRect(c)
        if min(w, h) < 9 or max(w, h) > 3 * min(w, h) or min(x, y, width - x - w, height - y - h) < 1:
            continue
        # Exterior strokes have negative oriented area; ignore the hole edges.
        if cv.contourArea(c, oriented=True) > -0.3 * w * h:
            continue
        silhouette = np.zeros((h, w), np.uint8)
        cv.drawContours(silhouette, [c], 0, 255, -1, offset=(-x, -y))
        shape = cv.resize(silhouette, (32, 32)) > 127
        core = cv.erode(shape.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        colors = cv.resize(image[y : y + h, x : x + w], (32, 32))
        colors[~core] = 0
        icon = _smooth(Icon(w / h, shape, core, colors))
        if icon is not None:
            yield (x, y, x + w, y + h), icon


def identify(image, references):
    """Return a single visible candidate, never an action or an inferred name."""
    if not references or len(references) < 2 or image is None:
        return None
    _validate(image, 0)
    candidate = None
    competing = 0.0
    for box, icon in _visible(image):
        ranked = sorted(((_similarity(ref, icon), key) for key, ref in references), reverse=True)
        score, key = ranked[0]
        if score < 0.79:
            competing = max(competing, score)
            continue
        if candidate is not None or score < 0.84:
            return None
        candidate = dict(key=key, box=box, score=score)
        competing = max(competing, ranked[1][0])
    if candidate is None or candidate["score"] - competing < 0.07:
        return None
    return dict(candidate, margin=candidate["score"] - competing)
