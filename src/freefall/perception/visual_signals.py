"""Per-stream, causal text cue tracking. No models, task names or action dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import unicodedata

import cv2 as cv
import numpy as np

from .visual_change import _validate


def _normalize(value):
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _box(obj, width, height):
    box = obj.get("box")
    if not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(i) is not int for i in box):
        return None
    x, y, r, b = box
    if 0 <= x < r <= width and 0 <= y < b <= height:
        return tuple(box)
    return None


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _same(a, b):
    return _intersection(a, b) >= 0.6 * min(_area(a), _area(b))


def _anchor(box, objects):
    """Tight local enclosing surface if one was discovered, otherwise the cue itself."""
    area = _area(box)
    containers = [
        other
        for _, other in objects
        if 1.25 * area <= _area(other) <= 16 * area and _intersection(box, other) >= 0.9 * area
    ]
    return min(containers, key=_area, default=box)


@dataclass
class _Example:
    text: str
    image: np.ndarray
    stamp: dict

    def search(self, gray, reduced, scale):
        """Propose peaks on a thumbnail, then verify the original pixels locally."""
        h, w = self.image.shape
        rh, rw = max(1, h // scale), max(1, w // scale)
        small = cv.resize(self.image, (rw, rh), interpolation=cv.INTER_AREA)
        if max(cv.meanStdDev(small)[1].ravel()) < 3:
            return
        scores = cv.matchTemplate(reduced, small, cv.TM_CCOEFF_NORMED)
        H, W = gray.shape
        for _ in range(10):
            _, score, _, (x, y) = cv.minMaxLoc(scores)
            if score < 0.54:
                break
            scores[max(0, y - rh // 2) : y + rh // 2 + 1, max(0, x - rw // 2) : x + rw // 2 + 1] = -1
            x, y = round(x * W / reduced.shape[1]), round(y * H / reduced.shape[0])
            margin = scale + 2
            left, top = max(0, x - margin), max(0, y - margin)
            crop = gray[top : y + h + margin, left : x + w + margin]
            if crop.shape[0] < h or crop.shape[1] < w:
                continue
            local = cv.matchTemplate(crop, self.image, cv.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv.minMaxLoc(local)
            if score < 0.92:
                continue
            delta = cv.absdiff(crop[v : v + h, u : u + w], self.image)
            if cv.mean(delta)[0] > 14 or np.count_nonzero(delta > 60) > 0.05 * delta.size:
                continue
            x, y = left + u, top + v
            yield (x, y, x + w, y + h), score


class VisualSignals:
    """Track independently visible occurrences of caller-supplied literal phrases.

    Create one instance per stream and instruction revision. Only accepted OCR
    evidence from SemanticStream can seed a template. Reusing its pixels never
    renews the original OCR timestamp. A trigger says *when*, not *what* to do.
    """

    def __init__(self, trigger, preparation=(), *, max_gap_ms=250, ttl_ms=30000):
        self.phrases = {}
        for phase, values in (("trigger", trigger), ("preparation", preparation)):
            for value in [values] if isinstance(values, str) else values:
                phrase = _normalize(value)
                if not phrase or (phrase in self.phrases and self.phrases[phrase][0] != phase):
                    raise ValueError("expected nonempty, disjoint cue phrases")
                self.phrases[phrase] = (phase, value)
        if len(self.phrases) > 8 or not any(p == "trigger" for p, _ in self.phrases.values()):
            raise ValueError("supply a trigger and at most eight distinct phrases")
        if not all(isfinite(n) and n > 0 for n in (max_gap_ms, ttl_ms)):
            raise ValueError("positive timing bounds required")
        self.max_gap = max_gap_ms
        self.ttl = ttl_ms
        self._serial = 0
        self._examples = {}
        self._active = {}
        self._floor_seq = self._floor_ms = 0
        self._stream = self._seq = self._ms = None

    def consume(self, signal_id, *, now_ms=None):
        """Acknowledge a live trigger once. A disappearance or reset retires its ID."""
        row = self._active.get(signal_id) if type(signal_id) is int else None
        if row is None or row["phase"] != "trigger" or row["consumed"]:
            return False
        if now_ms is not None and not row["ms"] <= now_ms <= row["expires_ms"]:
            return False
        row["consumed"] = True
        return True

    def _observations(self, gray, objects, state):
        H, W = gray.shape
        for obj, rect in objects:
            evidence = obj.get("evidence", {})
            rows = obj.get("text_rows", ())
            text = _normalize(obj.get("text"))
            combined = " ".join(_normalize(row.get("text")) for row in rows)
            # A projected container can repeat all its child lines as a single
            # string. Don't veto its own individual OCR rows as conflicting.
            lines = (
                [] if rows and text == combined and text not in self.phrases else [(obj, rect, evidence.get("text"))]
            )
            for row in rows:
                lines.append((row, _box(row, W, H), evidence.get("moving_text")))
            for line, box, stamp in lines:
                text = _normalize(line.get("text"))
                if not text or not box or not stamp or not 0.8 <= line.get("confidence", 1) <= 1:
                    continue
                if not (
                    max(obj.get("since", 0), self._floor_seq) <= stamp["seq"] <= state["seq"]
                    and self._floor_ms <= stamp["ms"] <= state["ms"]
                    and state["ms"] - stamp["ms"] <= self.ttl
                ):
                    continue
                yield text, box, dict(source="ocr", seq=stamp["seq"], ms=stamp["ms"], object_id=obj["id"])

    def _detect(self, gray, objects, state):
        H, W = gray.shape
        self._examples = {
            k: sample for k, sample in self._examples.items() if state["ms"] - sample.stamp["ms"] <= self.ttl
        }
        lines = list(self._observations(gray, objects, state))
        hits = []
        for text, box, stamp in lines:
            if text not in self.phrases or any(_same(box, b) for _, b, _ in hits):
                continue
            if any(t != text and _same(box, b) for t, b, _ in lines):
                continue
            x, y, r, b = box
            patch = gray[y:b, x:r]
            if min(patch.shape) < 5 or patch.size > gray.size * 0.25 or cv.meanStdDev(patch)[1][0, 0] < 6:
                continue
            hits.append((text, box, stamp))
            previous = self._examples.get(text)
            if previous is None or stamp["seq"] > previous.stamp["seq"]:
                self._examples[text] = _Example(text, patch.copy(), stamp)
        if not self._examples:
            return hits
        scale = max(1, round(max(W, H) / 320))
        reduced = cv.resize(gray, (max(1, W // scale), max(1, H // scale)), interpolation=cv.INTER_AREA)
        proposals = []
        for text, example in self._examples.items():
            for box, similarity in example.search(gray, reduced, scale):
                if any(_same(box, b) for _, b, _ in hits) or any(t != text and _same(box, b) for t, b, _ in lines):
                    continue
                stamp = dict(example.stamp, source="template", similarity=round(similarity, 4))
                proposals.append((text, box, stamp))
        for text, box, stamp in proposals:
            if any(other != text and _same(box, b) for other, b, _ in proposals):
                continue
            if not any(_same(box, b) for _, b, _ in hits):
                hits.append((text, box, stamp))
        return hits

    def update(self, image, state):
        """Return appeared, continued and disappeared rows in full-frame XYXY coordinates."""
        ms, seq = state["ms"], state["seq"]
        _validate(image, ms)
        H, W = image.shape[:2]
        stream = (state["stream"], state["epoch"], W, H)
        gap = (
            state.get("reset")
            or state.get("phase") == "baseline"
            or (
                self._stream is not None
                and (stream != self._stream or seq != self._seq + 1 or not 0 < ms - self._ms <= self.max_gap)
            )
        )
        self._stream, self._seq, self._ms = stream, seq, ms
        old, self._active = self._active, {}
        if gap:
            self._examples.clear()
            self._floor_seq, self._floor_ms = seq, ms
        else:
            objects = [
                (obj, box)
                for obj in state["objects"]
                if obj.get("status") not in ("ambiguous", "reappeared", "missing")
                and (box := _box(obj, W, H)) is not None
            ]
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            hits = self._detect(gray, objects, state)
            for text, box, evidence in hits:
                phase, phrase = self.phrases[text]
                matches = [i for i, row in old.items() if row["phrase"] == phrase and _same(row["box"], box)]
                if len(matches) == 1:
                    ident = matches[0]
                    prior = old.pop(ident)
                else:
                    self._serial += 1
                    ident = self._serial
                    prior = None
                # Preserve a predecessor only for an unambiguous local switch.
                predecessors = [
                    i
                    for i, previous in old.items()
                    if phase == "trigger" and previous["phase"] == "preparation" and _same(previous["box"], box)
                ]
                predecessor = predecessors[0] if len(predecessors) == 1 else None
                self._active[ident] = dict(
                    id=ident,
                    event="continued" if prior else "appeared",
                    phase=phase,
                    phrase=phrase,
                    stream=stream[0],
                    epoch=stream[1],
                    seq=seq,
                    ms=ms,
                    first_ms=prior["first_ms"] if prior else evidence["ms"] if evidence["source"] == "ocr" else ms,
                    expires_ms=state["expires_ms"],
                    box=box,
                    anchor=_anchor(box, objects),
                    evidence=evidence,
                    preparation_id=prior["preparation_id"] if prior else predecessor,
                    consumed=prior["consumed"] if prior else False,
                )
        result = list(self._active.values())
        for row in old.values():
            result.append(
                dict(row, event="disappeared", ms=ms, seq=seq, expires_ms=ms, reason="reset" if gap else "missing")
            )
        return [
            dict(row, box=list(row["box"]), anchor=list(row["anchor"]), evidence=row["evidence"].copy())
            for row in result
        ]
