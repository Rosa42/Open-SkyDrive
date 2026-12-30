"""Read back a sent translation of a direct OCR-only caption. Never propose input."""

from math import isfinite

import cv2 as cv
import numpy as np


_WINDOW_MS = 3200
_FRESH_MS = 1200


def _integer(value):
    return type(value) is int and value >= 0


def _time(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def _inside(box, outer):
    return (
        isinstance(box, (tuple, list))
        and len(box) == 4
        and all(map(_integer, box))
        and all(outer[i] <= box[i] < box[i + 2] <= outer[i + 2] for i in (0, 1))
    )


def _overlap(a, b):
    return all(min(a[i + 2], b[i + 2]) > max(a[i], b[i]) for i in (0, 1))


def _occupied(rows, region):
    return any(o.get("text") and o.get("box") and _overlap(o["box"], region) for o in rows)


def _reading(image, state, binding):
    """Return a direct, fresh publication with its detached ID and geometric support."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or not state
        or not binding
        or state.get("reset")
        or state.get("phase") == "baseline"
        or not state.get("stream")
        or not _integer(state.get("epoch"))
        or not _integer(state.get("seq"))
        or not _time(state.get("ms"))
        or binding.get("kind") != "placement"
        or binding.get("inspector", False) is not None
        or not _integer(binding.get("id"))
    ):
        return None
    canvas, region, caption = (binding.get(k) for k in ("box", "region", "caption"))
    if not _inside(canvas, (0, 0, image.shape[1], image.shape[0])) or not _inside(region, canvas):
        return None
    if not isinstance(caption, str) or not caption.strip():
        return None
    rows = [o for o in state.get("objects", ()) if o.get("id") == binding["id"]]
    if len(rows) != 1:
        return None
    row = rows[0]
    box, evidence = row.get("box"), row.get("evidence") or {}
    if (
        row.get("status") != "observed"
        or row.get("text") != caption
        or row.get("ambiguous")
        or set(evidence) != {"text"}
        or not isinstance(evidence["text"], dict)
        or not _inside(box, canvas)
    ):
        return None
    # The work area tightens the visible ink box. The OCR line may retain a
    # small margin, but it cannot be a fragment or a containing paragraph.
    for i in (0, 1):
        span = min(region[i + 2], box[i + 2]) - max(region[i], box[i])
        if span < 0.8 * max(region[i + 2] - region[i], box[i + 2] - box[i]):
            return None
    for peer in state["objects"]:
        if peer is row or not peer.get("text"):
            continue
        if peer["text"].casefold().split() == caption.casefold().split():
            return None
        if peer.get("box") and _overlap(peer["box"], region):
            return None
    seq, ms = evidence["text"].get("seq"), evidence["text"].get("ms")
    since = row.get("since")
    if (
        not _integer(since)
        or not _integer(seq)
        or not _time(ms)
        or not since <= seq <= state["seq"]
        or not 0 <= state["ms"] - ms <= _FRESH_MS
    ):
        return None
    return (row["id"], since, tuple(box), tuple(region)), (seq, ms)


def _crop(image, box):
    x, y, r, b = box
    return image[y:b, x:r]


def _edges(image, box):
    # Local contrast in any channel, independent of the fill behind the ink.
    return cv.morphologyEx(_crop(image, box), cv.MORPH_GRADIENT, None).max(axis=2)


def _empty(image, state, region, canvas):
    # An opaque cover may be completely flat inside the old rectangle. Check
    # its perimeter too, without using any pixels outside the work area.
    x, y, r, b = region
    left, top, right, bottom = canvas
    margin = max(left, x - 1), max(top, y - 1), min(right, r + 1), min(bottom, b + 1)
    return not _occupied(state["objects"], region) and _edges(image, margin).max() <= 20


def _same_strokes(before, after):
    # Equal-size crops at the commanded translation. Only raster rounding is
    # tolerated here, not an independent rescaling or search of the canvas.
    score = cv.matchTemplate(cv.copyMakeBorder(after, 2, 2, 2, 2, cv.BORDER_CONSTANT), before, cv.TM_CCORR_NORMED)
    _, best, _, (x, y) = cv.minMaxLoc(score)
    if best < 0.92:
        return False

    def strokes(edges):
        return (edges > max(20, 0.4 * np.percentile(edges, 99.5))).astype(np.uint8)

    # Pad both masks so no extra stroke can escape at the translated border.
    a = cv.copyMakeBorder(strokes(before), 2, 2, 2, 2, cv.BORDER_CONSTANT)
    b = cv.copyMakeBorder(strokes(after), 4 - y, y, 4 - x, x, cv.BORDER_CONSTANT)
    for src, dst in ((a, b), (b, a)):
        if not 0.02 <= src.mean() <= 0.65:
            return False
        missing = src * (1 - cv.dilate(dst, None))
        # A changed letter in a long line can pass a global similarity test.
        if missing.sum() > 0.015 * src.sum() or cv.boxFilter(missing, -1, (7, 7), normalize=False).max() > 6:
            return False
    return True


class TextDragProof:
    """The caller retains this preview only on a successful dispatch receipt."""

    def __init__(self, image, state, binding, destination):
        self.valid = False
        self.first = None
        self.confirmed = False
        if not _reading(image, state, binding):
            return
        if not isinstance(destination, (tuple, list)) or len(destination) != 2 or not all(map(_integer, destination)):
            return
        self.source = state["stream"], state["epoch"], image.shape
        self.start = state["seq"], state["ms"]
        self.canvas, self.caption = tuple(binding["box"]), binding["caption"]
        self.old_id = binding["id"]
        self.old_ids = {o.get("id") for o in state["objects"]}
        self.origin = tuple(binding["region"])
        self.end = tuple(destination)
        x, y, r, b = self.origin
        if min(r - x, b - y) < 8:
            return
        dx, dy = self.end[0] - (x + r) // 2, self.end[1] - (y + b) // 2
        self.target = x + dx, y + dy, r + dx, b + dy
        if not _inside(self.target, self.canvas) or _overlap(self.origin, self.target):
            return
        if not _empty(image, state, self.target, self.canvas):
            return
        self.strokes = _edges(image, self.origin)
        self.valid = True

    def reacquired(self, image, state, new):
        if not self.valid:
            return False
        result = self._observe(image, state, new)
        if result is None:
            self.valid = False
            return False
        return result

    def _observe(self, image, state, new):
        reading = _reading(image, state, new)
        if not reading:
            return None
        identity, stamp = reading
        seq, ms = state["seq"], state["ms"]
        if (
            (state["stream"], state["epoch"], image.shape) != self.source
            or tuple(new["box"]) != self.canvas
            or new["caption"] != self.caption
            or new["id"] in self.old_ids
            or any(o.get("id") == self.old_id for o in state["objects"])
            or not _empty(image, state, self.origin, self.canvas)
            or identity[1] <= self.start[0]
            or stamp[1] <= self.start[1]
            or not 0 < ms - self.start[1] <= (2 if self.confirmed else 1) * _WINDOW_MS
        ):
            return None
        region = new["region"]
        surface = _crop(image, self.canvas)
        if self.first is None:
            for i in (0, 1):
                size = self.origin[i + 2] - self.origin[i]
                if abs(region[i + 2] - region[i] - size) > max(2, 0.08 * size):
                    return None
                if abs((region[i] + region[i + 2]) / 2 - self.end[i]) > max(3, 0.12 * size):
                    return None
            if _overlap(region, self.origin):
                return None
            if not _same_strokes(self.strokes, _edges(image, self.target)):
                return None
            self.first = ms, identity, surface.copy()
        else:
            first_ms, track, sample = self.first
            if (
                identity != track
                or not 0 < ms - first_ms <= _WINDOW_MS
                or seq <= self.seq
                or ms <= self.ms
                or (self.confirmed and (seq != self.seq + 1 or ms - self.ms > 250))
                or cv.norm(sample, surface, cv.NORM_INF) > 2
            ):
                return None
            if stamp != self.stamp:
                if stamp[0] <= self.stamp[0] or stamp[1] <= self.stamp[1]:
                    return None
                self.confirmed = True
        self.seq, self.ms, self.stamp = seq, ms, stamp
        return self.confirmed
