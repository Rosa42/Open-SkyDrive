"""Offline proposal from two already aligned frames and a requested text transition."""

import cv2
import numpy as np


def label(text):
    if isinstance(text, str) and text.isprintable() and 0 < len(text.strip()) <= 64:
        return text.strip().casefold()
    return None


def choose(events, source, target, *, read_missing=None):
    wanted = label(source), label(target)
    if events is None or None in wanted or wanted[0] == wanted[1]:
        return None
    matches = []
    for event in events:
        states = []
        for key in ("old", "new"):
            text, score = event[key]
            value = label(text)
            if type(score) not in (float, int) or not 0 <= score <= 1:
                return None
            if value is None or score < 0.90:
                value = label(read_missing(event["box"], key)) if read_missing else None
                if value is None:
                    return None
            states.append(value)
        if tuple(states) == wanted:
            x, y, r, b = event["box"]
            matches.append(((x+r)//2, (y+b)//2))
    if not matches:
        return "refuse"
    return matches[0] if len(matches) == 1 else None


def line(rgb, *, linear=False):
    # Normalize contrast and trim flat background. No task-specific color table.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if np.median(gray) < 128:
        gray = 255-gray
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    h, w = gray.shape
    interior = [(x, y, x+a, y+b) for x, y, a, b, area in stats[1:n]
                if area >= 3 and x > 0 and y > 0 and x+a < w and y+b < h]
    if not interior:
        return None
    left, top, right, bottom = zip(*interior)
    trimmed = gray[min(top):max(bottom), min(left):max(right)]
    padded = cv2.copyMakeBorder(trimmed, 3, 3, 4, 4, cv2.BORDER_CONSTANT, value=255)
    normalized = (cv2.normalize(padded, None, 0, 255, cv2.NORM_MINMAX)
                  if linear else cv2.equalizeHist(padded))
    return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)


def observe(old, new, engine, *, linear=False):
    if old.size != new.size or old.mode != "RGB" or new.mode != "RGB":
        return None
    a, b = np.asarray(old), np.asarray(new)
    diff = cv2.absdiff(a, b)
    mask = cv2.inRange(diff, (0, 0, 0), (12, 12, 12))
    if cv2.countNonZero(mask) == mask.size:
        return [] if np.array_equal(a, b) else None
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(mask))
    if not 1 <= n-1 <= 8:
        return None
    boxes, crops = [], []
    for x, y, w, h, area in stats[1:].tolist():
        if w < 16 or h < 10 or w*h > mask.size//4 or area < w*h//3:
            return None
        boxes.append((x, y, x+w, y+h))
        for frame in (a, b):
            row = line(frame[y:y+h, x:x+w], linear=linear)
            if row is None:
                return None
            crops.append(row)
    reads = engine.recognize(crops)
    if len(reads) != len(crops):
        return None
    return [dict(box=box, old=reads[2*i], new=reads[2*i+1]) for i, box in enumerate(boxes)]
