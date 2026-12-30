"""Causal object evidence for one captured surface. No model or input-device access."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import cv2 as cv
import numpy as np

from .association import RegionTracker
from .discovery import discover, ious
from .moving_text import MovingText
from .stream import ChangeStream


@dataclass(frozen=True)
class Sample:
    stream: str
    epoch: int
    seq: int
    ms: float
    image: np.ndarray
    regions: tuple


def _patch(image, box):
    x, y, r, b = box
    return cv.resize(image[y:b, x:r], (24, 12), interpolation=cv.INTER_AREA)


def _similar(a, b, threshold):
    delta = cv.absdiff(a, b)
    return max(cv.mean(delta)[:3]) <= threshold and np.count_nonzero(cv.cvtColor(delta, cv.COLOR_BGR2GRAY) > 55) <= 18


def _box(row, w, h):
    rect = row.get("box")
    if not isinstance(rect, (list, tuple)) or len(rect) != 4 or any(type(n) is not int for n in rect):
        return None
    x, y, r, b = rect
    if 0 <= x < r <= w and 0 <= y < b <= h:
        return tuple(rect)


def _center(rect):
    x, y, r, b = rect
    return ((x + r) / 2, (y + b) / 2)


def _nearest(objects):
    if len(objects) < 2:
        return []
    centers = np.array([_center(o["box"]) for o in objects])
    distance = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(axis=-1)
    np.fill_diagonal(distance, np.inf)
    relations = []
    for i, j in enumerate(distance.argmin(axis=1)):
        dx, dy = centers[j] - centers[i]
        relations.append(dict(source=objects[i]["id"], nearest=objects[j]["id"], offset=[float(dx), float(dy)]))
    return relations


class SemanticStream:
    """One writer. Slow readers receive bounded copies and return only observations.

    A late result can annotate a continuously visible track after appearance
    verification. An unmatched box is valid only at its unchanged screen site.
    Never infer the identity of a previously missing instance from a label.
    """

    def __init__(self, stream_id, *, limit=32, max_gap_ms=120, label_ttl_ms=8000, detector=discover):
        if not isfinite(label_ttl_ms) or label_ttl_ms <= 0:
            raise ValueError("expected a positive evidence lifetime")
        self.change = ChangeStream(stream_id, max_gap_ms=max_gap_ms, motion=False)
        self.tracker = RegionTracker(max_gap_ms=max_gap_ms)
        self.detector = detector
        self.limit = limit
        self.ttl = label_ttl_ms
        self.moving = MovingText(ttl_ms=self.ttl)
        self._last = {}
        self._packet = None
        self._evidence = {}
        self._later = {}
        self._serial = 0

    def sample(self, image):
        if self._packet is None or image is not self._image:
            raise ValueError("expected the current source image")
        p = self._packet
        return Sample(
            p["stream"],
            p["epoch"],
            p["seq"],
            p["ms"],
            image.copy(),
            tuple((i, tuple(o["box"])) for i, o in self._last.items()),
        )

    def annotate(self, sample, rows, *, kind):
        """Submit late OCR or visual labels on the writer thread. Returns count accepted."""
        if kind not in ("text", "label"):
            raise ValueError("expected text or label")
        p = self._packet
        if (
            p is None
            or p["stream"] != sample.stream
            or p["epoch"] != sample.epoch
            or sample.seq <= self._later.get(kind, -1)
            or sample.seq > p["seq"]
            or not 0 <= p["ms"] - sample.ms <= self.ttl
        ):
            return 0
        self._later[kind] = sample.seq
        if kind == "text":
            self.moving.annotate(sample, rows, self._image, self._last, p)
        h, w = sample.image.shape[:2]
        source = np.asarray([b for i, b in sample.regions])
        accepted = 0
        for row in rows[:112]:
            rect = _box(row, w, h)
            name = row.get("label", row.get("text"))
            if not rect or not isinstance(name, str) or not name.strip():
                continue
            if kind == "text" and not 0.8 <= float(row.get("confidence", 1)) <= 1:
                continue
            if kind == "label" and (rect[2] - rect[0]) * (rect[3] - rect[1]) > 0.8 * w * h:
                continue
            track = None
            if len(source):
                overlap = ious(rect, source)
                j = int(overlap.argmax())
                if overlap[j] >= 0.54:
                    track, rect = sample.regions[j]
                    if track not in self._last or self._last[track]["since"] > sample.seq:
                        continue
            here = rect if track is None else tuple(self._last[track]["box"])
            patch = _patch(sample.image, rect)
            if not _similar(_patch(self._image, here), patch, 8 if kind == "text" else 17):
                continue
            key = (kind, track if track is not None else rect)
            self._serial += 1
            prior = self._evidence.get(key)
            value = " ".join(name.split())[:160]
            same = prior and prior[kind] == value and _similar(prior["patch"], patch, 8 if kind == "text" else 17)
            identity = prior["id"] if same else 1_000_000 + self._serial
            since = prior["since"] if same else sample.seq
            self._evidence[key] = dict(
                id=identity,
                track=track,
                box=rect,
                patch=patch,
                kind=kind,
                seq=sample.seq,
                ms=sample.ms,
                since=since,
                **{kind: value},
            )
            accepted += 1
            if len(self._evidence) > 128:
                del self._evidence[min(self._evidence, key=lambda k: self._evidence[k]["ms"])]
        return accepted

    def accepted_text(self, sample):
        """Read detached, still visible direct receipts from the latest OCR batch.

        This is a view of the current frame, never a new observation. Only
        use it immediately after annotate. Moving or projected text alone
        cannot supply a receipt. Do not enrich the shared state again.
        """
        p = self._packet
        if (
            not p
            or (sample.stream, sample.epoch) != (p["stream"], p["epoch"])
            or self._later.get("text") != sample.seq
            or not 0 <= p["ms"] - sample.ms <= self.ttl
        ):
            return ()
        rows = []
        for item in self._evidence.values():
            if item["kind"] != "text" or (item["seq"], item["ms"]) != (sample.seq, sample.ms):
                continue
            track = self._last.get(item["track"])
            if item["track"] is not None and (not track or track["since"] > sample.seq):
                continue
            box = track["box"] if track else item["box"]
            if not _similar(_patch(self._image, box), item["patch"], 8):
                continue
            rows.append(
                dict(
                    id=item["track"] if track else item["id"],
                    since=track["since"] if track else item["since"],
                    status=track["status"] if track else "observed",
                    box=list(box),
                    text=item["text"],
                    evidence={"text": dict(seq=sample.seq, ms=sample.ms)},
                )
            )
        return tuple(rows)

    def _enrich(self, ms):
        visible = {i: dict(t, label=None, text="", evidence={}) for i, t in self._last.items()}
        for key, item in list(self._evidence.items()):
            k = item["kind"]
            i = item["track"]
            target = visible.get(i)
            rect = target["box"] if target else item["box"]
            if (
                ms - item["ms"] > self.ttl
                or (i is not None and (not target or target["since"] > item["seq"]))
                or not _similar(_patch(self._image, rect), item["patch"], 8 if k == "text" else 17)
            ):
                del self._evidence[key]
                continue
            if target is None:
                target = dict(
                    id=item["id"],
                    box=list(rect),
                    status="observed",
                    velocity=[0, 0],
                    since=item["since"],
                    label=None,
                    text="",
                    evidence={},
                )
                visible[target["id"]] = target
            target[k] = item[k]
            target["evidence"][k] = dict(seq=item["seq"], ms=item["ms"])
        self.moving.enrich(self._image, visible, self._packet)
        return sorted(visible.values(), key=lambda t: (not bool(t["text"] or t["label"]), t["status"] != "moved"))

    def feed(self, image, ms, *, seq=None):
        p = self.change.feed(image, ms, seq=seq)
        self._packet = p
        self._image = image
        candidates = self.detector(image, limit=self.limit)
        data = self.tracker.update(image, [c["box"] for c in candidates], ms=p["ms"], seq=p["seq"], epoch=p["epoch"])
        if p["reset"]:
            self._last.clear()
            self._later.clear()
            self._evidence.clear()
        current = {}
        for o in data["tracks"]:
            if o["status"] == "ambiguous":
                continue
            old = self._last.get(o["id"])
            o["since"] = old["since"] if old else p["seq"]
            o["velocity"] = [0, 0]
            if old:
                o["velocity"] = [
                    round((a - b) * 1000 / (p["ms"] - self._ms), 1)
                    for a, b in zip(_center(o["box"]), _center(old["box"]))
                ]
            current[o["id"]] = o
        self._last = current
        self._ms = p["ms"]
        visible = self._enrich(p["ms"])
        h, w = image.shape[:2]
        return {
            **p,
            "schema": "semantic-change/1",
            "regions": [{"box": list(c["box"])} for c in candidates],
            "objects": visible,
            "width": w,
            "height": h,
            "events": p["events"] + data["events"],
            "relations": _nearest(visible),
        }

    def from_frame(self, frame):
        if not frame.jpeg:
            raise ValueError("missing JPEG")
        image = cv.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv.IMREAD_COLOR)
        if image is None or image.shape[:2] != (frame.height, frame.width):
            raise ValueError("frame dimensions do not match JPEG")
        return self.feed(image, frame.t * 1000, seq=frame.seq)
