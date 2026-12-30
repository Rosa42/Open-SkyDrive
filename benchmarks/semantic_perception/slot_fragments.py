"""Verify spatial overlap between an OCR glyph and an independently observed illustration."""

from __future__ import annotations

import re
import unicodedata

import cv2 as cv
import numpy as np

from freefall.perception.symbol_memory import spanning_stroke


def pictogram(text):
    """Exclude text, punctuation, operators and symbols that can encode commands."""
    mark = text.strip()
    if len(mark) != 1 or unicodedata.category(mark) != "So" or unicodedata.normalize("NFKC", mark) != mark:
        return False
    name = unicodedata.name(mark, "")
    return bool(
        name
        and len(name.split()) <= 2
        and not re.search(
            r"\b(?:NO|NOT|STOP|WARNING|MARK|CROSS|CHECK|SIGN|SIGNAL|MULTIPLICATION|DIVISION|MINUS|PLUS|TIMES|X|"
            r"CANCEL|BLOCK|FORBIDDEN|PROHIBITED|DELETE|BACK|UNDO|REPEAT|ARROW|HAND|POINTING|BUTTON|ASTERISK)\b",
            name,
        )
    )


def inside(a, b):
    return b[0] <= a[0] < a[2] <= b[2] and b[1] <= a[1] < a[3] <= b[3]


def illustrated(image, tag, item):
    """Keep the entire original tag. A second label can describe only its one centered ink component."""
    if (
        image is None
        or item["kind"] != "text"
        or not pictogram(item.get("text", ""))
        or item.get("stroke")
        or tag.get("stroke")
        or tag.get("confidence", 0) < 0.835
        or tag.get("group") is None
        or tag["group"] != item.get("group")
        or not tag.get("group_box")
        or tag["group_box"] != item.get("group_box")
        or not inside(tag["box"], tag["group_box"])
        or not inside(item["box"], tag["box"])
        or not inside(tag["box"], (0, 0, image.shape[1], image.shape[0]))
    ):
        return False
    x, y, r, b = tag["box"]
    size = min(r - x, b - y)
    if size < 16 or spanning_stroke(image, tag["box"]) or spanning_stroke(image, item["box"]):
        return False
    pad = round(0.11 * size)
    crop = image[y + pad : b - pad, x + pad : r - pad]
    contrast = np.abs(crop.astype(float) - np.median(crop, axis=(0, 1))).max(axis=2)
    ink = (contrast > max(24, 0.35 * np.percentile(contrast, 98))).astype(np.uint8)
    if not 0.05 <= ink.mean() <= 0.4 or len(cv.findContours(ink, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]) != 1:
        return False
    a, c, w, h = cv.boundingRect(ink)
    if min(a, c, ink.shape[1] - a - w, ink.shape[0] - c - h) < 1 or min(w, h) < 0.72 * max(w, h):
        return False
    yy, xx = np.nonzero(ink)
    if max(abs(xx.mean() - ink.shape[1] / 2), abs(yy.mean() - ink.shape[0] / 2)) > 0.1 * size:
        return False
    # A thin mark, an arrow or a cancellation crossing a glyph is not
    # identifiable from containment alone. Require a solid central body.
    core = cv.distanceTransform(ink, cv.DIST_L2, 5)
    if core[round(yy.mean()), round(xx.mean())] < 0.18 * min(w, h):
        return False
    l, t, u, v = item["box"]
    xx, yy = xx + x + pad, yy + y + pad
    return ((xx >= l) & (xx < u) & (yy >= t) & (yy < v)).mean() >= 0.9
