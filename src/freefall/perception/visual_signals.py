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


@dataclass(frozen=True)
class _Meter:
    """A single solid strip measured in the text's local coordinates."""

    ms: float
    vertical: bool
    offset: float
    width: int
    start: float
    end: float

    @property
    def length(self):
        return self.end - self.start

    def aligned(self, other):
        return (
            self.vertical == other.vertical
            and abs(self.offset - other.offset) <= max(2, self.width / 2)
            and abs(self.width - other.width) <= max(1, self.width / 3)
        )


def _meter(image, box, ms, prior=None):
    """Look beside the text, on either axis and with either contrast polarity."""
    x, y, r, b = box
    w, h = r - x, b - y
    cx, cy = (x + r) / 2, (y + b) / 2
    radius = round(max(w, h) * 1.4)
    left, top = max(0, int(cx) - radius), max(0, int(cy) - radius)
    crop = image[top : int(cy) + radius, left : int(cx) + radius]
    background = tuple(float(v) for v in np.median(image[y:b, x:r], axis=(0, 1)))
    delta = cv.absdiff(crop, background)
    contrast = cv.max(cv.max(delta[:, :, 0], delta[:, :, 1]), delta[:, :, 2])
    _, mask = cv.threshold(contrast, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    _, _, stats, _ = cv.connectedComponentsWithStats(mask)
    found = []
    for u, v, a, d, area in stats[1:].tolist():
        if not (u > 0 and v > 0 and u + a < crop.shape[1] and v + d < crop.shape[0]):
            continue
        if min(a, d) < 2 or area < 0.8 * a * d:
            continue
        # A shrinking strip can end in a stub shorter than its thickness.
        # Only a previously established strip at this same site can orient it.
        vertical = d > a
        if prior and min(a, d) <= prior.width and max(a, d) < 2 * prior.width:
            vertical = prior.vertical
        length, width = (d, a) if vertical else (a, d)
        if width > 0.5 * min(w, h):
            continue
        dx, dy = u + left - cx, v + top - cy
        start, cross, normal = (dy, dx, w) if vertical else (dx, dy, h)
        offset = cross + width / 2
        if not 0 <= abs(offset) - (normal + width) / 2 <= 1.5 * min(w, h):
            continue
        if np.max(contrast[v : v + d, u : u + a]) < 24:
            continue
        strip = _Meter(ms, vertical, offset, width, start, start + length)
        if length >= 2 * width or (prior and prior.aligned(strip)):
            found.append(strip)
    return found[0] if len(found) == 1 else None


def _reflow(previous, local, meters, history, ms):
    """Only explain shifted survivors if all remaining losses were near exhaustion."""
    # Existing stationary matches retain priority. Do not resolve overlapping claims here.
    occupied = [i for ids in local.values() for i in ids]
    if any(len(ids) > 1 for ids in local.values()) or len(occupied) != len(set(occupied)):
        return {}
    moving = {j: meters[j] for j, ids in local.items() if not ids}
    if not moving or None in moving.values():
        return {}
    candidates = {j: [] for j in moving}
    for i in previous.keys() - set(occupied):
        if len(history.get(i, ())) != 2:
            return {}
        a, b = history[i]
        delta = a.length - b.length
        tolerance = max(2, b.width / 2)
        if not a.aligned(b) or delta <= 2 * tolerance:
            return {}
        fixed = [end for end in ("start", "end") if abs(getattr(a, end) - getattr(b, end)) <= tolerance]
        if len(fixed) != 1:
            return {}
        step = delta * (ms - b.ms) / (b.ms - a.ms)
        expected = b.length - step
        error = max(2 * tolerance, step * 0.35)
        matches = [
            j
            for j, c in moving.items()
            if b.aligned(c)
            and abs(getattr(b, fixed[0]) - getattr(c, fixed[0])) <= tolerance
            and b.length - c.length > tolerance
            and abs(c.length - expected) <= error
        ]
        if expected <= error:
            # Quantization alone cannot prove expiry. A strip still compatible
            # with a visible reading must also block attribution to its peer.
            if matches or b.length > 2 * step:
                return {}
            continue
        if len(matches) != 1:
            return {}
        candidates[matches[0]].append(i)
    return {j: ids[0] for j, ids in candidates.items()} if all(len(ids) == 1 for ids in candidates.values()) else {}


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
        self._meters = {}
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
        history, self._meters = self._meters, {}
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
            meters, rebound = {}, {}
            for text in {value for value, _, _ in hits}:
                phrase = self.phrases[text][1]
                previous = {i: row["box"] for i, row in old.items() if row["phrase"] == phrase}
                group = {j: rect for j, (value, rect, _) in enumerate(hits) if value == text}
                if max(len(previous), len(group)) < 2:
                    continue
                local = {
                    j: [i for i, old_rect in previous.items() if _same(old_rect, rect)] for j, rect in group.items()
                }
                for j, adjacent in local.items():
                    track = history.get(adjacent[0]) if len(adjacent) == 1 else None
                    meters[j] = _meter(image, group[j], ms, track[-1] if track else None)
                if len(previous) > len(group):
                    rebound.update(_reflow(previous, local, meters, history, ms))
            for j, (text, box, evidence) in enumerate(hits):
                phase, phrase = self.phrases[text]
                matches = [i for i, row in old.items() if row["phrase"] == phrase and _same(row["box"], box)]
                if not matches and j in rebound:
                    matches = [rebound[j]]
                if len(matches) == 1:
                    ident = matches[0]
                    prior = old.pop(ident)
                else:
                    self._serial += 1
                    ident = self._serial
                    prior = None
                if meters.get(j) is not None:
                    self._meters[ident] = (*history.get(ident, ())[-1:], meters[j])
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
