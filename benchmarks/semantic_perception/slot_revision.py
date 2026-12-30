"""Bracket one OCR conflict inside a previously observed target pictogram.

The uncertain sample never becomes a fact. Missing or changed evidence
invalidates the request history. Only used before a grid or action exists.
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

if __package__:
    from .slot_evidence import _glyph, _text, _UPDATE
else:
    from slot_evidence import _glyph, _text, _UPDATE


def _near(a, b):
    return len(a) == len(b) == 4 and max(abs(x - y) for x, y in zip(a, b)) <= 3


def _same(a, b):
    if min(a.shape[:2]) < 6 or a.shape != b.shape or cv.meanStdDev(a)[1].max() < 8:
        return False
    delta = cv.absdiff(a, b).max(axis=2)
    return (
        delta.max() <= 35
        and (delta > 15).mean() <= 0.01
        and cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED).item() >= 0.995
    )


def _parts(sample, reading):
    parts = reading.get("revision", [])
    if parts and parts[0]["kind"] == "unread":
        parts = parts[1:]
    if (
        len(parts) not in (4, 5)
        or not _UPDATE.fullmatch(_text(parts[0]))
        or parts[1]["kind"] != "symbol"
        or any(p.get("stroke") for p in parts[:3])
        or not _glyph(parts[2], sample.image, "arrow")
    ):
        return []
    return parts


@dataclass
class Anchor:
    stream: str
    epoch: int
    seq: int
    ms: float
    audio: int
    verb: str
    boxes: tuple
    region: tuple
    image: np.ndarray
    pending: tuple | None = None

    def verify(self, sample, reading, audio, *, conflict):
        if (
            (sample.stream, sample.epoch, audio) != (self.stream, self.epoch, self.audio)
            or not self.seq < sample.seq
            or not 0 < sample.ms - self.ms <= 1400
            or not 0 < sample.ms - (self.pending[1] if self.pending else self.ms) <= 800
            or self.pending
            and sample.seq <= self.pending[0]
        ):
            return False
        parts = _parts(sample, reading)
        if not parts or _text(parts[0]) != self.verb:
            return False
        if conflict:
            if reading.get("clauses") or reading.get("issues") != ["unresolved_revision"]:
                return False
            extra = parts[-1]
            if extra["kind"] != "text" or len(_text(extra)) != 1:
                return False
            parts = parts[:-1]
            a, b, c, d = extra["box"]
            x, y, r, t = self.boxes[-1]
            if not (x - 1 <= a < c <= r + 1 and y - 1 <= b < d <= t + 1):
                return False
            check = (extra["box"],)
        else:
            if reading.get("issues") or not _complete(reading, parts) or not self.pending:
                return False
            check = (self.pending[2],)
        if len(parts) == 4 and (parts[-1]["kind"] != "tag" or parts[-1].get("stroke")):
            return False
        if any(not _near(p["box"], box) for p, box in zip(parts, self.boxes)):
            return False
        left, top, right, bottom = self.region
        live = sample.image[top:bottom, left:right]
        if not _same(self.image, live):
            return False
        for x, y, r, b in (*self.boxes, *check):
            crop = np.s_[y - top : b - top, x - left : r - left]
            if not _same(self.image[crop], live[crop]):
                return False
        if conflict:
            self.pending = sample.seq, sample.ms, extra["box"]
        return True


def _complete(reading, parts):
    clauses = reading.get("clauses", [])
    return (
        len(clauses) == 1
        and len(parts) == 4
        and parts[3]["kind"] == "tag"
        and clauses[0] == dict(kind="change", subject=parts[1]["box"], tag=parts[3]["box"])
    )


def anchor(sample, reading, audio):
    if type(audio) is not int or not reading.get("revision"):
        return None
    parts = _parts(sample, reading)
    if not _complete(reading, parts):
        return None
    boxes = tuple(p["box"] for p in parts)
    x, y, r, b = zip(*boxes)
    left, top, right, bottom = min(x) - 2, min(y) - 2, max(r) + 2, max(b) + 2
    if not (
        0 <= left < right <= sample.image.shape[1]
        and 0 <= top < bottom <= sample.image.shape[0]
        and (right - left) * (bottom - top) <= 160000
    ):
        return None
    return Anchor(
        sample.stream,
        sample.epoch,
        sample.seq,
        sample.ms,
        audio,
        _text(parts[0]),
        boxes,
        (left, top, right, bottom),
        sample.image[top:bottom, left:right].copy(),
    )
