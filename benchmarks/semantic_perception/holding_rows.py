"""Exact pixel continuity for short, direct captions during a reversible gesture.

History is read-only for the action selector. In particular it cannot create
or renew a request, extend a tracker, or re-arm a released mouse button.
"""

from __future__ import annotations
from collections import deque
import re
import unicodedata
import cv2 as cv
import numpy as np


def _key(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def _stationary(o):
    return (
        o.get("status") in ("tracked", "observed")
        and not any(o.get("velocity") or ())
        and not o.get("text_rows")
        and "moving_text" not in o.get("evidence", {})
        and type(o.get("id")) is int
        and type(o.get("text")) is str
    )


def _inside(a, area):
    x, y, r, b = a
    l, t, u, v = area
    return l <= x < r <= u and t <= y < b <= v


def _touches(a, area):
    x, y, r, b = a
    l, t, u, v = area
    return x < u and l < r and y < v and t < b


def _stamp(o):
    evidence = o.get("evidence", {}).get("text", {})
    return evidence.get("seq"), evidence.get("ms")


def _item(o):
    return o["id"], tuple(o["box"]), o["text"]


def _padded_word(labels, raw):
    """One exact anchor and a tighter copy of its adjacent word.

    Both complete crops have already passed the same pixel-continuity
    check. Keep both geometries so the caller can check all text and ink.
    """
    if len(labels) != 2 or len(raw) != 2 or labels[0][0] == labels[1][0]:
        return False
    received = {s: box for box, s in raw}
    accepted = {s: box for _, box, s in labels}
    if len(received) != 2 or accepted.keys() != received.keys() or not all(received):
        return False
    same = [s for s in received if received[s] == accepted[s]]
    if len(same) != 1:
        return False
    anchor = received[same[0]]
    name = next(s for s in received if s != same[0])
    outer, inner = received[name], accepted[name]
    h = min(inner[3] - inner[1], anchor[3] - anchor[1])
    aligned = min(inner[3], anchor[3]) - max(inner[1], anchor[1])
    spacing = max(anchor[0], inner[0]) - min(anchor[2], inner[2])
    return (
        _inside(inner, outer)
        and 0 < spacing <= h
        and aligned >= 0.8 * max(anchor[3] - anchor[1], inner[3] - inner[1])
        and max(abs(a - b) for a, b in zip(inner, outer, strict=True)) <= 0.3 * h
        and inner[2] - inner[0] >= 0.8 * (outer[2] - outer[0])
        and inner[3] - inner[1] >= 0.8 * (outer[3] - outer[1])
    )


class HoldingRows:
    """Use one difference map and one previous image, never a video queue."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.scope = self.last = self.changed = self.image = self.delta = None
        self.stamps = deque(maxlen=64)
        self.receipts = deque(maxlen=24)

    def update(self, state, image, delivery):
        q, ms = state["seq"], state["ms"]
        scope = state["stream"], state["epoch"], image.shape
        if (
            not scope[0]
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
            or image.dtype != np.uint8
            or image.nbytes > 12 * 1024 * 1024
            or state.get("reset")
            or state.get("phase") == "baseline"
            or type(q) is not int
            or not 0 <= q < 2**31
        ):
            self.reset()
            return
        if self.scope != scope or q != self.last[0] + 1 or not 0 < ms - self.last[1] <= 250:
            self.reset()
            self.scope = scope
            h, w = image.shape[:2]
            self.span = next(n for n in (16, 8, 4, 1) if w % n == 0)
            self.changed = np.full((h, w // self.span), q, np.int32)
            self.image = image.copy()
            self.delta = np.empty_like(self.image)
        else:
            # Sum absolute differences within horizontal blocks. A change
            # in even one channel vetoes the entire block. No cancellation,
            # no overflow (at most 16 * 3 * 255), no block straddles rows.
            cv.absdiff(self.image, image, dst=self.delta)
            delta = self.delta.reshape(-1, 3 * self.span)
            sums = cv.reduce(delta, 1, cv.REDUCE_SUM, dtype=cv.CV_32S)
            self.changed[sums.reshape(self.changed.shape) != 0] = q
            np.copyto(self.image, image)
        self.last = q, ms
        self.stamps.append(self.last)
        while self.receipts and ms - self.receipts[0][0][1] > 8100:
            self.receipts.popleft()
        if not delivery:
            return
        sample, accepted, raw = delivery
        stamp = (sample.seq, sample.ms)
        if (
            (sample.stream, sample.epoch, sample.image.shape) != scope
            or stamp not in self.stamps
            or sample.seq >= q
            or not 0 < ms - sample.ms <= 900
            or (self.receipts and (stamp[0] <= self.receipts[-1][0][0] or stamp[1] <= self.receipts[-1][0][1]))
        ):
            self.receipts.clear()
            return
        h, w = image.shape[:2]
        if len(raw) > 112 or any(
            not isinstance(row.get("text"), str)
            or len(row.get("box") or ()) != 4
            or not _inside(row["box"], (0, 0, w, h))
            for row in (*accepted, *raw)
        ):
            self.receipts.clear()
            return

        def intact(rect):
            x, y, r, b = rect
            return cv.norm(image[y:b, x:r], sample.image[y:b, x:r], cv.NORM_INF) == 0

        # Keep unaccepted and mismatched rows as vetoes. No recognized text
        # or coordinate is synthesized by the history.
        rows = tuple((tuple(r["box"]), r["text"]) for r in raw)
        proof = tuple(_item(o) for o in accepted if _stationary(o) and _stamp(o) == stamp and intact(o["box"]))
        self.receipts.append((stamp, proof, rows))

    def read(self, state, area, first, *, guard=None):
        if (
            self.last != (state["seq"], state["ms"])
            or not self.scope
            or state.get("reset")
            or self.scope[:2] != (state["stream"], state["epoch"])
            or state.get("phase") == "baseline"
            or not self.receipts
            or self.receipts[-1][0][0] >= self.last[0]
            or self.last[1] - self.receipts[-1][0][1] > 900
        ):
            return ()
        x, y, r, b = area
        h, w = self.image.shape[:2]
        if not _inside(area, (0, 0, w, h)):
            return ()
        left, right = x // self.span, (r + self.span - 1) // self.span
        since = int(self.changed[y:b, left:right].max())
        if first is not None and since > first:
            return ()
        guard = guard or area
        if not _inside(guard, (0, 0, w, h)) or not _inside(area, guard):
            return ()
        result = []
        for stamp, proof, rows in self.receipts:
            if stamp[0] < since or first is not None and stamp[0] < first:
                continue
            local = [(box, s) for box, s in rows if _touches(box, guard)]
            labels = [(i, box, s) for i, box, s in proof if _touches(box, guard)]
            if not local or len(local) != len(labels) or any(not _inside(box, area) for box, s in local):
                return ()
            if sorted(local) != sorted((box, s) for i, box, s in labels):
                if first is None or area != guard or not _padded_word(labels,local):
                    return ()
            result.append((stamp, labels, local))
        return result


def _help_text(plan, full, right):
    # Both halves must teach an operation and an effect. The visible
    # release clause is also required in the public gesture description.
    halves = [x.strip() for x in _key(full).split("·")]
    if len(halves) != 2 or halves[1] != _key(right):
        return None
    left, tail = halves
    first = re.fullmatch(r"hold(?: and (drag|move|slide|pull))? to ([a-z]+)", left)
    if not first or not re.fullmatch(r"release to [a-z]+", tail):
        return None
    instruction = _key(plan.get("gesture", "")).rstrip(".")
    if re.search(r"\b(?:not|never|no|unless|until|if|except|without|instead|but|stop|only|cancel)\b", instruction):
        return None
    if not re.search(r"(?:^|[.!] )" + re.escape(tail) + r"(?: it)?$", instruction):
        return None
    words = set(re.findall(r"\b[a-z]+\b", instruction))
    if (
        not {"hold", first[2]} <= words
        or first[1]
        and not words.intersection({first[1], "follow", "move", "drag", "track"})
    ):
        return None
    if any(
        " " + _key(s) + " " in " " + full.casefold().replace("·", " ") + " "
        for group in ("release", "avoid", "targets")
        for s in plan.get(group, ())
    ):
        return None
    return left


def _tight(a, b, h):
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) <= 0.20 * h


def _split(batch, left, right, box):
    if len(batch) != 2:
        return False
    x, y, r, b = box
    h = b - y
    (a, p), (z, t) = sorted(batch)
    if _key(t) != right or not _tight((a[0], a[1], a[3], z[1], z[2], z[3]), (x, y, b, y, r, b), h):
        return False
    if not x + h * 2 < z[0] < r - h * 2 or not 0 <= a[2] - z[0] <= 0.75 * h:
        return False
    # Overlapping crops can cut the first glyph twice. Reject any
    # additional word or a trailing mark without physical overlap.
    halves = _key(p).split("·")
    if len(halves) != 2 or halves[0].strip() != left:
        return False
    cut = halves[1].strip()
    return not cut or (re.fullmatch("[a-z]", cut) and a[2] - z[0] >= 0.30 * h)


def operating_legend(proof, state, plan, match, stop):
    """Recognize a split of a previously intact, unchanged instruction row."""
    history = getattr(proof, "history", None)
    if (
        not history
        or proof.failed
        or proof.last != (state["seq"], state["ms"])
        or proof.match != match
        or proof.scope[:2] != (state["stream"], state["epoch"])
        or match.get("source") != "speech"
        or not _stationary(stop)
        or not stop.get("box")
        or not _key(stop["text"]).startswith("release to ")
    ):
        return False
    right = _key(stop["text"])
    possible = []
    for o in state["objects"]:
        if not _stationary(o) or not o.get("box") or not _touches(o["box"], stop["box"]):
            continue
        left = _help_text(plan, o["text"], right)
        if left:
            possible.append((o, left))
    if not possible:
        return False
    full, left = possible[0]
    x, y, r, b = full["box"]
    h = b - y
    if h < 12 or r - x < h * 6 or any(l != left or not _tight(o["box"], full["box"], h) for o, l in possible):
        return False
    area = x - h, y - h // 2, r + h, b + h // 2
    # Compare exact pixels of the entire line plus a quarter line of
    # padding. Keep a larger exclusion zone for neighbouring text.
    band = x - h, y - h // 4, r + h, b + h // 4
    batches = history.read(state, band, None, guard=area)
    if not batches or batches[-1][0] < proof.start:
        return False
    intact = 0
    previous = None
    seen = set()
    split_stamps = set()
    for stamp, labels, local in batches:
        if len(local) == 1 and _tight(local[0][0], full["box"], h) and _help_text(plan, local[0][1], right) == left:
            if stamp[0] < proof.start[0] and stamp[1] < proof.start[1]:
                intact += 1
        elif intact >= 2 and _split(local, left, right, full["box"]) and (not previous or previous == sorted(local)):
            previous = sorted(local)
            split_stamps.add(stamp)
        else:
            return False
        seen.update((stamp, item) for item in labels)
    if intact < 2 or not previous or batches[-1][0][1] + 900 < state["ms"]:
        return False
    parts = []
    for o in state["objects"]:
        if not (o.get("text") or o.get("text_rows")):
            continue
        if not o.get("box"):
            return False
        if not _touches(o["box"], area):
            continue
        if not _stationary(o) or (_stamp(o), _item(o)) not in seen:
            return False
        if not any(o is row for row, _ in possible):
            parts.append(o)
    return (
        len(parts) == 2
        and any(o is stop for o in parts)
        and _stamp(stop) in split_stamps
        and all(_stamp(o) == _stamp(stop) for o in parts)
        and sorted((tuple(o["box"]), o["text"]) for o in parts) == previous
    )
