"""Bounded, category-independent region proposals for one BGR frame."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .visual_change import _validate


def _edges(image, threshold):
    # A change in any channel is sufficient, independently of the absolute hue.
    diff = cv.morphologyEx(image, cv.MORPH_GRADIENT, None)
    return cv.bitwise_not(cv.inRange(diff, (0, 0, 0), (threshold,) * 3))


def _segments(mask, rows, factor):
    h, w = mask.shape
    area = h * w
    contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    # A noise or halftone field can have thousands of pinholes. Leave that
    # scale to the other, more strongly grouped masks, without positional bias.
    if len(contours) > 2048:
        return
    for contour in contours:
        x, y, a, b = cv.boundingRect(contour)
        short, long = min(a, b), max(a, b)
        if short < 5 or long > 12 * short:
            continue
        pixels = a * b
        frac = pixels / area
        if not 0.00012 <= frac <= 0.58:
            continue
        compact = cv.contourArea(contour) / pixels
        if compact < 0.16:
            continue
        # Favour closed shapes, tapering tiny marks, thin lines and broad
        # background panels without hard-coding a target's expected dimensions.
        scale_weight = min(1, (frac / 0.008) ** 0.28) * min(1, (frac / 0.002) ** 0.2) * min(1, (0.18 / frac) ** 0.38)
        quality = (0.34 + compact) * scale_weight * min(1, 2 * short / long) ** 0.47
        rows.append((quality, (x * factor, y * factor, a * factor, b * factor)))


def discover(image, limit=32):
    """Return ranked, anonymous, half-open XYXY proposals in source coordinates."""
    _validate(image, 0)
    if type(limit) is not int or not 1 <= limit <= 128:
        raise ValueError("expected 1..128 candidates")
    H, W = image.shape[:2]
    scale = min(1, 640 / max(H, W))
    # Even dimensions keep the two masks on one grid. A bilinear 2:1 resize
    # averages each 2x2 source tile, and costs little at non-integral scales.
    w, h = 2 * round(W * scale / 2), 2 * round(H * scale / 2)
    if min(w, h) < 5:
        return []
    im = cv.resize(image, (w, h), interpolation=cv.INTER_LINEAR)
    rows = []
    edge = _edges(im, 32)
    for k in (3, 9):
        mask = cv.morphologyEx(edge, cv.MORPH_CLOSE, np.ones((k, k), np.uint8))
        # Close contours clipped by the frame border. The outer frame itself
        # fails the area test. Keep a separate unsealed pass at the coarse scale.
        cv.rectangle(mask, (0, 0), (w - 1, h - 1), 255, 1)
        _segments(mask, rows, 1)
    # On the coarser grid keep only strong boundaries. This can separate
    # nearby objects that weak texture joined on the first pass.
    coarse = _edges(cv.resize(im, (w // 2, h // 2), interpolation=cv.INTER_AREA), 96)
    _segments(coarse, rows, 2)
    _segments(cv.morphologyEx(coarse, cv.MORPH_CLOSE, None), rows, 2)
    if not rows:
        return []
    # OpenCV does the pairwise comparisons in native code.
    qualities, boxes = zip(*rows)
    keep = cv.dnn.NMSBoxes(boxes, qualities, 0.0, 0.5, top_k=512)
    result = []
    for i in keep[:limit]:
        quality, (x, y, a, b) = rows[int(i)]
        box = [round(x * W / w), round(y * H / h), round((x + a) * W / w), round((y + b) * H / h)]
        result.append(dict(box=box, method="edge", label=None, quality=round(quality, 4)))
    return result
