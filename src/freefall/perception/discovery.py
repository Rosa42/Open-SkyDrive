"""Category-agnostic discovery from a full BGR frame. No learned or scene-specific priors."""

from __future__ import annotations


import cv2 as cv
import numpy as np

from .visual_change import _validate


def ious(box, others):
    """IoU of one half-open box with an Nx4 array."""
    x, y, r, b = box
    l, t, u, v = others.T
    overlap = np.maximum(0, np.minimum(u, r) - np.maximum(l, x)) * np.maximum(0, np.minimum(v, b) - np.maximum(t, y))
    return overlap / np.maximum(1, (r - x) * (b - y) + (u - l) * (v - t) - overlap)


def _segments(mask, size, mode):
    """Bound extraction cost on textured inputs. Keep holes too, including nested panels."""
    h, w = mask.shape
    W, H = size
    rows = []
    contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    for c in sorted(contours, key=cv.contourArea, reverse=True)[:240]:
        x, y, a, b = cv.boundingRect(c)
        fraction = a * b / (h * w)
        if not 0.00024 <= fraction <= 0.58 or min(a, b) < 4 or max(a / b, b / a) > 14:
            continue
        compact = cv.contourArea(c) / (a * b)
        if compact < 0.14:
            continue
        # Small closed objects and larger surfaces both compete for the proposal budget.
        quality = (0.3 + compact) * min(1.0, (fraction / 0.007) ** 0.25) * min(1.0, (0.18 / fraction) ** 0.38)
        rect = [round(x * W / w), round(y * H / h), round((x + a) * W / w), round((y + b) * H / h)]
        rows.append((quality, rect, mode))
    return rows


def _contrasts(im):
    # All channels treated symmetrically. Local colour *variation*, never a colour key.
    smooth = cv.blur(im, (25, 25))
    diff = cv.subtract(im, smooth, dtype=cv.CV_16S)
    a, b, c = cv.split(diff)
    span = cv.max(a, cv.max(b, c)) - cv.min(a, cv.min(b, c))
    chroma = cv.convertScaleAbs(span)
    grey = cv.absdiff(cv.cvtColor(im, cv.COLOR_BGR2GRAY), cv.cvtColor(smooth, cv.COLOR_BGR2GRAY))
    return cv.max(chroma, grey)


def discover(image, limit=32):
    """Return at most limit anonymous proposals, in original image coordinates."""
    _validate(image, 0)
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("expected 1..128 candidates")
    H, W = image.shape[:2]
    scale = min(1, 640 / max(H, W))
    im = cv.resize(image, (max(1, round(W * scale)), max(1, round(H * scale))), interpolation=cv.INTER_AREA)
    im = cv.GaussianBlur(im, (3, 3), 0.65)
    edge = cv.Canny(im, 28, 78, L2gradient=True)
    contrast = _contrasts(im)
    rows = []
    for k in (3, 9):
        # Prefer filling small gaps in a boundary over closing large empty areas.
        mask = cv.morphologyEx(edge, cv.MORPH_CLOSE, np.ones((k, k), np.uint8))
        rows.extend(_segments(mask, (W, H), "edge"))
    for threshold in (35, 60):
        mask = cv.compare(contrast, threshold, cv.CMP_GT)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 7), np.uint8))
        rows.extend(_segments(mask, (W, H), "contrast"))
    if not rows:
        return []
    # NMS suppresses near-duplicate contours while retaining nested parts.
    rows.sort(key=lambda item: -item[0])
    boxes = np.array([r[1] for r in rows], dtype=np.float64)
    hidden = np.zeros(len(rows), bool)
    candidates = []
    for i, (quality, box, method) in enumerate(rows):
        if hidden[i]:
            continue
        hidden |= ious(boxes[i], boxes) > 0.64
        candidates.append({"box": box, "method": method, "label": None, "quality": round(quality, 4)})
        if len(candidates) == limit:
            break
    return candidates
