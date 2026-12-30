"""Reproject delayed text detections into a continuously observed moving region."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import cv2 as cv

from .controls import _iou


def _area(box):
    x, y, r, b = box
    return (r - x) * (b - y)


def _coverage(rect, box):
    x, y, r, b = rect
    l, t, u, v = box
    return max(0, min(r, u) - max(x, l)) * max(0, min(b, v) - max(y, t)) / _area(rect)


def _continuous(obj, seq):
    return obj and obj["since"] <= seq and obj["status"] in ("appeared", "tracked", "moved")


def _motion(a, b):
    return max(abs(a[i] + a[i + 2] - b[i] - b[i + 2]) for i in (0, 1)) >= 4


@dataclass
class _Line:
    box: tuple
    text: str
    confidence: float
    template: object
    mean: tuple


def _lines(rows, image):
    h, w = image.shape[:2]
    for row in rows[:64]:
        box = row.get("box")
        text = row.get("text", row.get("label"))
        conf = row.get("confidence", 1)
        if not isinstance(text, str) or not text.strip() or type(conf) not in (float, int) or not 0.8 <= conf <= 1:
            continue
        if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(i) is not int for i in box):
            continue
        x, y, r, b = box
        if not (0 <= x < r <= w and 0 <= y < b <= h and min(r - x, b - y) >= 4 and (r - x) * (b - y) <= 65536):
            continue
        roi = image[y:b, x:r]
        gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
        if cv.meanStdDev(gray)[1][0, 0] >= 7:
            yield _Line(tuple(box), " ".join(text.split())[:160], conf, gray, cv.mean(roi)[:3])


def _groups(regions, lines):
    """Assign each line once. Favor compact groups over individual glyph contours."""
    choices = [[] for _ in lines]
    for ident, box in regions:
        area = _area(box)
        contained = [
            i
            for i, line in enumerate(lines)
            if 0.025 <= _area(line.box) / area <= 0.8 and _coverage(line.box, box) >= 0.92
        ]
        if not 1 <= len(contained) <= 8:
            continue
        density = sum(_area(lines[i].box) for i in contained) / area
        for i in contained:
            score = min(density, 0.8) + (1 if len(contained) >= 2 else 0)
            choices[i].append((score, ident, box))
    groups = {}
    for line, eligible in zip(lines, choices):
        if not eligible:
            continue
        eligible.sort(reverse=True)
        score, ident, box = eligible[0]
        if len(eligible) > 1 and score - eligible[1][0] < 0.03:
            continue
        groups.setdefault(ident, (box, []))[1].append(line)
    return groups


def _project(rect, before, now):
    x, y, r, b = before
    l, t, u, v = now
    sx, sy = (u - l) / (r - x), (v - t) / (b - y)
    if not 0.7 <= min(sx, sy) <= max(sx, sy) <= 1.4:
        return None
    a, c, d, e = rect
    return round(l + (a - x) * sx), round(t + (c - y) * sy), round(l + (d - x) * sx), round(t + (e - y) * sy)


def _locate(image, line, before, now):
    """Only search in the projected neighborhood, never rediscover a lost track by text."""
    projected = _project(line.box, before, now)
    if not projected:
        return None
    x, y, r, b = projected
    h, w = image.shape[:2]
    margin = min(5, max(2, round((b - y) * 0.1)))
    l, t, u, v = max(0, x - margin), max(0, y - margin), min(w, r + margin), min(h, b + margin)
    if u - l < r - x or v - t < b - y:
        return None
    target = line.template
    th, tw = target.shape
    if abs(tw - (r - x)) > 2 or abs(th - (b - y)) > 2 or tw > u - l or th > v - t:
        target = cv.resize(target, (r - x, b - y), interpolation=cv.INTER_LINEAR)
        th, tw = target.shape
    region = cv.cvtColor(image[t:v, l:u], cv.COLOR_BGR2GRAY)
    scores = cv.matchTemplate(region, target, cv.TM_CCOEFF_NORMED)
    _, corr, _, (dx, dy) = cv.minMaxLoc(scores)
    if not corr >= 0.89:
        return None
    delta = cv.absdiff(target, region[dy : dy + th, dx : dx + tw])
    # A single changed glyph may be invisible in a whole-line average.
    local = max(5, min(13, round(th / 3)))
    if (
        cv.mean(delta)[0] > 12
        or cv.countNonZero(cv.threshold(delta, 55, 255, cv.THRESH_BINARY)[1]) > 0.055 * delta.size
        or cv.minMaxLoc(cv.blur(delta, (local, local)))[1] > 64
    ):
        return None
    x, y = l + dx, t + dy
    mean = cv.mean(image[y : y + th, x : x + tw])[:3]
    if max(abs(a - b) for a, b in zip(line.mean, mean)) > 12:
        return None
    return [x, y, x + tw, y + th]


@dataclass
class _Group:
    seq: int
    ms: float
    source: tuple
    lines: list
    moved: bool = False
    child: int | tuple | None = None


def _direct_site(lines, regions):
    """Identify a single raw line's direct site at capture, before reprojection."""
    if len(lines) != 1:
        return None
    rect = lines[0].box
    # SemanticStream associates rectangles at this IoU. A competing track
    # makes the origin unsuitable for deduplication, even if one scores higher.
    tracks = [ident for ident, box in regions if _iou(rect, box) >= 0.54]
    if len(tracks) > 1:
        return None
    return tracks[0] if tracks else rect


class MovingText:
    """Single writer, one instance per SemanticStream. Pure evidence, never actions."""

    def __init__(self, *, ttl_ms=8000):
        if not isfinite(ttl_ms) or ttl_ms <= 0:
            raise ValueError("positive evidence lifetime required")
        self.ttl = ttl_ms
        self._epoch = None
        self._latest = -1
        self._groups = {}

    def _sync(self, packet):
        key = (packet["stream"], packet["epoch"])
        if key != self._epoch:
            self._epoch = key
            self._latest = -1
            self._groups.clear()

    def annotate(self, sample, rows, image, tracks, packet):
        """Consume an ordered OCR batch in source coordinates. Return accepted line count."""
        self._sync(packet)
        if (
            (sample.stream, sample.epoch) != self._epoch
            or not self._latest < sample.seq <= packet["seq"]
            or not 0 <= packet["ms"] - sample.ms <= self.ttl
            or image.shape != sample.image.shape
        ):
            return 0
        self._latest = sample.seq
        groups = _groups(sample.regions, list(_lines(rows, sample.image)))
        count = 0
        for ident, (source, lines) in groups.items():
            track = tracks.get(ident)
            if not _continuous(track, sample.seq):
                continue
            now = track["box"]
            moved = _motion(source, now)
            # Ignore stationary controls when no motion was observed. A same-frame
            # submission can be retained provisionally until a later movement.
            if not moved and sample.seq != packet["seq"] and ident not in self._groups:
                continue
            matched = [line for line in lines if _locate(image, line, source, now) is not None]
            if not matched:
                self._groups.pop(ident, None)
                continue
            previous = self._groups.get(ident)
            self._groups[ident] = _Group(
                sample.seq,
                sample.ms,
                source,
                matched,
                moved or bool(previous and previous.moved and track["since"] <= previous.seq),
                _direct_site(lines, sample.regions),
            )
            count += len(matched)
        return count

    def enrich(self, image, visible, packet):
        """Attach only still-visible lines. Keep direct OCR separate if the container has its own text."""
        self._sync(packet)
        count = 0
        # A reused object may already have a new direct reading, or the
        # previous projection may have expired or lost its anchor.
        for obj in visible.values():
            obj.pop("text_projection", None)
        for ident, group in list(self._groups.items()):
            obj = visible.get(ident)
            if (
                not _continuous(obj, group.seq)
                or not 0 <= packet["ms"] - group.ms <= self.ttl
                or packet["seq"] < group.seq
            ):
                del self._groups[ident]
                continue
            box = obj["box"]
            group.moved |= _motion(group.source, box)
            confirmed = []
            rows = []
            for line in group.lines:
                here = _locate(image, line, group.source, box)
                if here is not None:
                    confirmed.append(line)
                    rows.append(dict(text=line.text, box=here, confidence=line.confidence))
            if not confirmed:
                del self._groups[ident]
                continue
            group.lines = confirmed
            if not group.moved:
                continue
            rows.sort(key=lambda row: (row["box"][1], row["box"][0]))
            obj["text_rows"] = rows
            stamp = dict(seq=group.seq, ms=group.ms)
            obj["evidence"]["moving_text"] = stamp
            if not obj["text"]:
                obj["text"] = " ".join(row["text"] for row in rows)[:160]
                obj["evidence"]["text"] = stamp.copy()
                if group.child is not None and len(rows) == 1:
                    obj["text_projection"] = dict(
                        stream=packet["stream"],
                        epoch=packet["epoch"],
                        frame=packet["seq"],
                        owner=ident,
                        sample=stamp.copy(),
                        child=list(group.child) if isinstance(group.child, tuple) else group.child,
                    )
            count += 1
        return count
