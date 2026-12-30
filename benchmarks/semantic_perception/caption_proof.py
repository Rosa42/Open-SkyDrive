"""Corroborate segmentations of one unchanged caption during a spoken hold.

This evidence can never acquire an object, supply a command, remove other
readings or last beyond a single action. Keep only the reference pixels, an
accumulated stability map and short, source-stamped text receipts.
"""

from collections import deque
import re
import unicodedata

import cv2 as cv
import numpy as np


def _normal(s):
    return unicodedata.normalize("NFKC", s).casefold().strip(" \t")


def _inside(rect, other):
    x, y, r, b = rect
    l, t, u, v = other
    return l <= x < r <= u and t <= y < b <= v


def _near(rect, line):
    x, y, r, b = rect
    l, t, u, v = line
    return min(r, u) > max(x, l) and min(b, v) > max(y, t)


def _mark(image, rect):
    """Find an isolated slash. Verify the entire intervening space, not a subcrop."""
    x, y, r, b = rect
    h = b - y
    if h < 18 or r - x < 3 * h:
        return None
    pad = max(3, h // 6)
    rows, cols = image.shape[:2]
    wide = (x - pad, y - pad, r + pad, b + pad)
    if not _inside(wide, (0, 0, cols, rows)):
        return None
    region = image[y - pad : b + pad, x - pad : r + pad]
    edge = np.concatenate((region[0], region[-1], region[:, 0], region[:, -1]))
    bg = np.median(edge, axis=0).astype(np.int16)
    if np.abs(edge - bg).max() > 24:
        return None
    contrast = np.abs(region.astype(np.int16) - bg).max(axis=2)
    mask = contrast >= 32
    occupied = mask.any(axis=0)
    changes = np.diff(np.r_[False, occupied, False].astype(np.int8))
    runs = list(zip(np.where(changes == 1)[0], np.where(changes == -1)[0], strict=True))
    possible = []
    for i, (l, u) in enumerate(runs[1:-1], 1):
        a, d = runs[i - 1][1], runs[i + 1][0]
        if min(l - a, d - u) < 0.24 * h or not 0.12 * h <= u - l <= 0.55 * h:
            continue
        ys, xs = np.where(mask[:, l:u])
        if not len(ys) or contrast[ys, l + xs].max() < 75:
            continue
        height = int(np.ptp(ys) + 1)
        if height < 0.48 * h or height > 0.95 * h:
            continue
        if np.ptp(np.bincount(ys - ys.min())) > max(3, height * 0.16):
            continue
        positions = []
        for row in range(ys.min(), ys.max() + 1):
            line = xs[ys == row]
            if not len(line) or np.ptp(line) + 1 != len(line) or len(line) > round(0.30 * height):
                break
            positions.append(float(line.mean()))
        if len(positions) != height:
            continue
        z = np.arange(height)
        slope, bias = np.polyfit(z, positions, 1)
        if not (-0.68 <= slope <= -0.25 and np.max(np.abs(positions - (z * slope + bias))) <= 1.4):
            continue
        # No competing low-contrast stroke hidden by the main ink threshold.
        # Exclude one antialiased column immediately next to each word from
        # this weaker secondary veto. Both spaces already passed the ink mask.
        # At most a two-pixel antialiased endcap attached directly
        # to the verified slash. An isolated or longer mark still vetoes.
        weak_y, weak_x = np.where(contrast[:, a + 1 : d - 1] > 22)
        weak_x += a + 1
        exterior = (weak_x < l) | (weak_x >= u)
        count=int(exterior.sum())
        if count:
            outside = weak_x[exterior]
            top = weak_y[exterior]
            if (count>2 or int(np.ptp(top))!=count-1 or int(np.ptp(outside))!=0
                or outside[0] not in (l-1,u)
                or not np.all(mask[top,l if outside[0]==l-1 else u-1])
                or outside[0]==l-1 and top.min()<ys.max()-2
                or outside[0]==u and top.max()>ys.min()+2):
                continue
        origin = x - pad
        possible.append((origin + a, origin + l, origin + u, origin + d))
    return possible[0] if len(possible) == 1 else None


def _compatible(batch, text, line, marks):
    """One complete line or a complete independent split, never a mix of batches."""
    status, label = (s.strip() for s in text.split("/"))
    x, y, r, b = line
    height = b - y
    items = sorted(batch, key=lambda pair: pair[0][0])
    if not items or any(abs(t - y) > 0.26 * height or abs(v - b) > 0.26 * height for (_, t, _, v), _ in items):
        return False
    left, right = items[0][0], items[-1][0]
    if abs(x - left[0]) > 0.34 * height or abs(r - right[2]) > 0.34 * height:
        return False
    words = [_normal(s) for _, s in items]
    if len(items) == 1:
        return re.fullmatch(re.escape(status) + r"[ \t]*/[ \t]*" + re.escape(label), words[0]) is not None
    if len(items) not in (2, 3) or words[-1] != label:
        return False
    a, l, u, d = marks
    if not u <= right[0] <= d or not a <= left[2] <= d + height * 0.32:
        return False
    if len(items) == 2:
        if words[0] == status:
            return left[2] <= l
        return re.fullmatch(re.escape(status) + r"[ \t]*/1?", words[0]) is not None and left[2] >= u
    mid = items[1][0]
    return (
        words[0] == status
        and words[1] in ("/", "1")
        and left[2] <= l
        and a - 0.28 * height <= mid[0] <= l < u <= mid[2] <= d
    )


def _peer_snapshot(obj):
    """Keep only identity, extent and the literal lines. No visual state is reused."""
    rows = obj.get("text_rows") or ()
    box = obj.get("box")
    if (
        not 2 <= len(rows) <= 8
        or type(obj.get("id")) is not int
        or type(obj.get("since")) is not int
        or obj.get("status") not in ("moved", "tracked")
        or obj.get("text_projection")
        or "moving_text" not in obj.get("evidence", {})
        or not box
        or len(box) != 4
        or any(
            not isinstance(p.get("text"), str)
            or not p["text"]
            or len(p.get("box") or ()) != 4
            or not _inside(p["box"], box)
            for p in rows
        )
        or " ".join(p["text"] for p in rows) != obj.get("text")
    ):
        return None
    return obj["id"], obj["since"], tuple(p["text"] for p in rows), tuple(box), obj["status"]


class CaptionProof:
    def __init__(self, state, image, match, revision):
        self.start = state["seq"], state["ms"]
        self.last = self.start
        self.scope = state["stream"], state["epoch"], revision
        self.base = image.copy()
        self.stable = np.full(image.shape[:2], 255, np.uint8)
        self.match = match.copy()
        self.receipts = deque(maxlen=5)
        self.stamps = deque([self.start], maxlen=40)
        self.peers = deque(maxlen=40)
        self.peer_delivery = None
        self.corroborated = self.legend = False
        self.history = None
        self.failed = False

    def observe(self, state, image, revision, delivery):
        seq, ms = state["seq"], state["ms"]
        if (
            self.failed
            or state.get("reset")
            or not self.scope[0]
            or image.shape != self.base.shape
            or (state["stream"], state["epoch"], revision) != self.scope
            or seq != self.last[0] + 1
            or not 0 < ms - self.last[1] <= 250
            or ms - self.start[1] >= 3000
        ):
            self.failed = True
            return
        self.last = seq, ms
        self.stamps.append(self.last)
        # Motion and identity must outlive the OCR transit, even at a reversal.
        self.peers.append((self.last, [p for o in state.get("objects", ()) if (p := _peer_snapshot(o))]))
        self.corroborated = self.legend = False
        equal = cv.inRange(cv.absdiff(self.base, image), (0, 0, 0), (5, 5, 5))
        cv.bitwise_and(self.stable, equal, dst=self.stable)
        if not delivery:
            return
        sample, accepted, raw = delivery
        origin = sample.seq, sample.ms
        if (sample.stream, sample.epoch) != self.scope[:2] or sample.image.shape != self.base.shape:
            self.failed = True
            return
        if sample.seq < self.start[0]:
            return
        previous = self.receipts[-1][0] if self.receipts else (-1, -1)
        if (
            origin not in self.stamps
            or sample.ms < self.start[1]
            or not previous[0] < sample.seq < seq
            or not previous[1] < sample.ms < ms
            or ms - sample.ms > 900
        ):
            self.failed = True
            return
        if not all(isinstance(r.get("text"), str) and len(r.get("box") or ()) == 4 for r in (*accepted, *raw)):
            self.failed = True
            return
        # OCR may have been in flight. A matching sequence number alone is
        # insufficient to certify that its pixels agree with the frame.
        equal = cv.inRange(cv.absdiff(self.base, sample.image), (0, 0, 0), (5, 5, 5))
        cv.bitwise_and(self.stable, equal, dst=self.stable)
        proof = tuple(
            (q["id"], tuple(q["box"]), q["text"])
            for q in accepted
            if q.get("status") in ("observed", "tracked")
            and q.get("evidence", {}).get("text") == dict(seq=sample.seq, ms=sample.ms)
        )
        rows = tuple((tuple(q["box"]), q["text"]) for q in raw)
        self.receipts.append((origin, proof, rows))
        self.peer_delivery = seq

    def peer_reading(self, state, original, owner, child):
        """Prove a duplicate line on a different object during this hold only."""
        if (
            self.failed
            or not self.receipts
            or self.match != original
            or original.get("source") != "speech"
            or self.last != (state["seq"], state["ms"])
            or self.scope[:2] != (state["stream"], state["epoch"])
            # A direct reading is published on the tick after its delivery.
            or self.peer_delivery != state["seq"] - 1
        ):
            return False
        origin, _, raw = self.receipts[-1]
        stamp = dict(seq=origin[0], ms=origin[1])
        if (
            origin <= self.start
            or not 0 < self.last[1] - origin[1] <= 900
            or child.get("evidence") != dict(text=stamp)
            or owner.get("evidence") != dict(text=stamp, moving_text=stamp)
            or type(owner.get("since")) is not int
            or type(child.get("since")) is not int
            or not 0 <= owner["since"] <= origin[0]
            or not 0 <= child["since"] <= origin[0]
        ):
            return False
        track = []
        for moment, peers in self.peers:
            if moment < origin:
                continue
            hits = [p for p in peers if p[0] == owner["id"]]
            if len(hits) != 1 or hits[0][1:3] != (owner["since"], tuple(p["text"] for p in owner["text_rows"])):
                return False
            if track:
                a, b = track[-1][3], hits[0][3]
                if any(abs(a[i] - b[i]) > 0.2 * (a[i % 2 + 2] - a[i % 2]) for i in range(4)):
                    return False
            track.append(hits[0])
        if len(track) < 3 or len(track) != self.last[0] - origin[0] + 1 or track[0][4] != "moved":
            return False
        before, current = track[0][3], track[-1][3]
        dx, dy = current[0] - before[0], current[1] - before[1]
        if not (dx or dy) or current != tuple(owner["box"]):
            return False
        rows = owner["text_rows"]
        x, y, r, b = before
        pad = child["box"][3] - child["box"][1]
        nearby = [(box, s) for box, s in raw if _near(box, (x - pad, y - pad, r + pad, b + pad))]
        if len(nearby) != len(rows) or len(set(s for _, s in nearby)) != len(rows):
            return False
        for row in rows:
            matches = [box for box, s in nearby if s == row["text"]]
            if len(matches) != 1 or not _inside(matches[0], before):
                return False
            a, t, u, v = matches[0]
            projected = (a + dx, t + dy, u + dx, v + dy)
            if max(abs(i - j) for i, j in zip(row["box"], projected, strict=True)) > 0.10 * (v - t):
                return False
        return True

    def confirms(self, state, original, obj, parts, text):
        if (
            self.failed
            or self.match != original
            or original.get("source") != "speech"
            or (state["seq"], state["ms"]) != self.last
            or (state["stream"], state["epoch"]) != self.scope[:2]
            or not parts
            or len(parts) > 4
        ):
            return False
        line = tuple(obj["box"])
        x, y, r, b = line
        h = b - y
        area = (x - h, y - h // 3, r + h, b + h // 3)
        rows, cols = self.stable.shape
        if not _inside(area, (0, 0, cols, rows)):
            return False
        l, t, u, v = area
        tile = self.stable[t:v, l:u]
        if cv.countNonZero(tile) != tile.size:
            return False
        marks = _mark(self.base, line)
        if not marks:
            return False
        expected = set()
        sources = set()
        for p in [obj, *parts]:
            stamp = p.get("evidence", {}).get("text") or {}
            origin = stamp.get("seq"), stamp.get("ms")
            if (
                type(p.get("id")) is not int
                or type(origin[0]) is not int
                or type(origin[1]) not in (int, float)
                or not _inside(p["box"], area)
                or p.get("status") not in ("observed", "tracked")
                or p.get("text_rows")
                or any(p.get("velocity") or ())
                or "moving_text" in p.get("evidence", {})
                or not isinstance(p.get("text"), str)
            ):
                return False
            expected.add((origin, p["id"], tuple(p["box"]), p["text"]))
            sources.add(origin)
        if len(sources) < 2 or len(expected) != 1 + len(parts):
            return False
        first = min(sources)
        if self.last[1] - first[1] > 2000:
            return False
        receipts = self.receipts
        if first < self.start:
            if not self.history:
                return False
            receipts = self.history.read(state,area,first[0])
            if not receipts or receipts[0][0]!=first or receipts[-1][0]<self.start:
                return False
        observed = set()
        for origin, proof, rows in receipts:
            if origin < first:
                continue
            local = [(box, s) for box, s in rows if _near(box, area)]
            labels = [(i, box, s) for i, box, s in proof if _near(box, area)]
            if (
                not _compatible(local, text, line, marks)
                or len(labels) != len(local)
                or any(not _inside(box, area) for box, _ in local)
            ):
                return False
            for i, box, s in labels:
                matched = [b for b, w in local if w == s and max(abs(a - bb) for a, bb in zip(b, box)) <= 0.42 * h]
                if len(matched) != 1:
                    return False
                observed.add((origin, i, box, s))
        if not expected <= observed:
            return False
        self.corroborated = True
        return True
