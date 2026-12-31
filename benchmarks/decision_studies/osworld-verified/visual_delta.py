"""A pair of confirmed observations yields short-lived evidence, not success or permission."""

from collections import Counter

import cv2
import numpy as np
from PIL import ImageChops

from owl_policy import owl  # noqa: F401  # Set up the private perception module directory.
from ocr_capture import validate


def normalize(s):
    return " ".join(s.split()).casefold()


def _rows(lines, size):
    if not isinstance(lines, list):
        raise ValueError("invalid observations")
    rows = [validate(r, *size) for r in lines]
    return [r for r in rows if r["text"].isprintable() and normalize(r["text"])]


def _label(ink, before, now, old):
    # A narrow *new* vertical stroke on blank paper inside a changed, hollow rectangle.
    # Reject ambiguous strokes, missing labels, and marks already present on the old frame.
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    if n > 2000:
        return None
    bars, borders = [], []
    for x, y, w, h, area in stats[1:].tolist():
        if 1 <= w <= 4 and 10 <= h <= 54 and area >= w*h*0.88:
            tile = before[y:y+h,x:x+w]
            if np.ptp(tile, axis=(0,1)).max() <= 15:
                bars.append((x,y,w,h))
        if w >= 54 and 18 <= h <= 108 and w > 2*h and area < w*h*0.4:
            crop = ink[y:y+h,x:x+w]
            if min(crop[0].mean(), crop[-1].mean(), crop[:,0].mean(), crop[:,-1].mean()) >= 0.7:
                borders.append((x,y,w,h))

    matches = []
    for left, top, width, height in borders:
        inside = [(x,y,w,h) for x,y,w,h in bars if left+2 < x and x+w < left+width-2
                  and top+1 < y and y+h < top+height-1 and h >= height*0.32]
        if len(inside) != 1:
            continue
        x = inside[0][0]
        for row in now:
            a,b,c,d = row["box"]
            if a-6 <= x <= c+6 and -6 <= top-d <= max(20,d-b) and row["confidence"] >= 0.9:
                matches.append(row)
    if len(matches) != 1:
        return None
    label = matches[0]["text"]
    same = [r for r in old if normalize(r["text"]) == normalize(label)]
    if len(same) != 1 or same[0]["confidence"] < 0.9:
        return None
    if max(abs(u-v) for u,v in zip(same[0]["box"], matches[0]["box"], strict=True)) > 8:
        return None
    if sum(normalize(r["text"]) == normalize(label) for r in now) != 1:
        return None
    return label


def observe(image, lines, prior):
    rows = _rows(lines, image.size)
    counts = Counter(normalize(r["text"]) for r in rows)
    old, mask, focus = [], None, None
    if prior is not None:
        previous, earlier = prior
        if previous.size != image.size or previous.mode != "RGB" or image.mode != "RGB":
            raise ValueError("different frame geometry")
        old = _rows(earlier, previous.size)
        diff = np.asarray(ImageChops.difference(image, previous))
        mask = (diff.max(axis=2) >= 32).astype(np.uint8)
        focus = _label(mask, np.asarray(previous), rows, old)
    prior_text = {normalize(r["text"]) for r in old}
    entries = []
    for r in rows:
        if r["confidence"] < 0.9:
            continue
        name = normalize(r["text"])
        x,y,u,v = r["box"]
        if counts[name] != 1:
            status = "ambiguous"
        elif name in prior_text:
            status = "preexisting"
        elif mask is not None and int(mask[y:v,x:u].sum()) >= 10:
            status = "appeared"
        else:
            status = "unknown"
        entries.append(dict(r, status=status))
    return dict(rows=entries, focus=focus)


def field_label(view):
    return view["focus"]


def verdict(view, expected):
    if not normalize(expected):
        return "unspecified"
    return next((r["status"] for r in view["rows"] if normalize(r["text"]) == normalize(expected)), "unknown")
