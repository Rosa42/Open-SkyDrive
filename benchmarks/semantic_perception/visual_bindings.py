"""Short-lived, local visual evidence for previously recognized repeating controls.

No OCR, model selection or input dispatch here. A cycle can only restore a
previously observed caption in a separate shortcut view of the current frame.
Never pass that view to a pointer controller or a planner.
"""

from __future__ import annotations

from collections import deque

import cv2 as cv
import numpy as np


def _thumb(image, box):
    x, y, r, b = box
    return cv.resize(image[y:b, x:r], (64, 20), interpolation=cv.INTER_AREA)


def _overlap(a, b):
    x, y, r, v = a
    l, t, u, h = b
    common = max(0, min(r, u) - max(x, l)) * max(0, min(v, h) - max(y, t))
    return common / max(1, (r - x) * (v - y) + (u - l) * (h - t) - common)


def _surround(box, shape):
    x, y, r, b = box
    h, w = shape[:2]
    padding = max(2, (b - y) // 2)
    return max(0, x - padding), max(0, y - padding), min(w, r + padding), min(h, b + padding)


def _change(a, b):
    delta = cv.absdiff(a, b)
    gray = cv.cvtColor(delta, cv.COLOR_BGR2GRAY)
    return max(cv.mean(delta)[:3]), cv.countNonZero(cv.threshold(gray, 40, 255, cv.THRESH_BINARY)[1]) / gray.size


def _text(obj):
    return " ".join(obj.get("text", "").casefold().split())


def _surround_changed(delta):
    """An isolated adjacent animation cannot rearm an unchanged caption."""
    h, w = delta.shape[:2]
    return all(max(cv.mean(delta[y : y + h // 2, x : x + w // 2])[:3]) > 12 for y in (0, h // 2) for x in (0, w // 2))


def _same_dimming(before, after, glyph):
    """Test a contrast reduction in place, without aligning or searching for the caption."""
    a, b = before[glyph], after[glyph]
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    dim = cv.cvtColor(b, cv.COLOR_BGR2GRAY)
    level, contrast = cv.meanStdDev(gray)
    current, reduced = cv.meanStdDev(dim)
    if reduced.item() < 6 or current.item() >= 0.9 * level.item() or reduced.item() >= 0.85 * contrast.item():
        return False
    if cv.matchTemplate(gray, dim, cv.TM_CCOEFF_NORMED)[0, 0] < 0.99:
        return False
    # A single translucent overlay can change the channel offsets while
    # retaining the same contours. Check every pixel, including the margins.
    gain = reduced.item() / contrast.item()
    offset = np.asarray(cv.mean(b)[:3], np.float32) - gain * np.asarray(cv.mean(a)[:3], np.float32)
    if offset.min() < -3 or offset.max() > 255 * (1 - gain) + 3:
        return False
    error = np.abs(after - (before.astype(np.float32) * gain + offset))
    if error[glyph].max() > 24:
        return False
    if error.max() <= 24:
        return True
    # A control can also dim within an entirely unchanged surround.
    untouched = cv.absdiff(before, after)
    untouched[glyph] = 0
    return untouched.max() <= 8


class _DimRead:
    """A provisional OCR reading on a continuously tracked, stationary caption."""

    def __init__(self, image, cycle):
        x, y, r, b = cycle.site
        l, t, u, v = _surround(cycle.site, image.shape)
        self.region = np.s_[t:v, l:u]
        self.glyph = np.s_[y - t : b - t, x - l : r - l]
        self.reference = image[self.region].copy()
        self.frames = deque(maxlen=64)
        self.since = None
        self.stamp = None
        self.restored = False

    def observe(self, cycle, image, state, changed):
        track = None
        for obj in state["objects"]:
            if obj["id"] == cycle.identity:
                if track is not None:
                    return False
                track = obj
                continue
            overlap = _overlap(obj["box"], cycle.site)
            if overlap >= 0.6 or (obj.get("text") and (overlap or _text(obj) == cycle.title)):
                return False
        if not track or track.get("status") not in ("tracked", "moved"):
            return False
        since = track.get("since")
        if type(since) is not int or not 0 <= since <= cycle.start or (self.since is not None and since != self.since):
            return False
        self.since = since
        if track.get("text") and track["text"] != cycle.caption:
            return False
        box = tuple(track["box"])
        current = image[self.region]
        if not changed:
            if box != cycle.site or cycle.box != cycle.site or cv.norm(current, self.reference, cv.NORM_INF) > 8:
                return False
            if self.frames:
                self.restored = True
            return True
        # Thresholding a dimmed edge may shrink its detected box slightly.
        # Do not follow a translation. Always compare at the original pixels.
        x, y, r, b = cycle.site
        if self.restored or not (x <= box[0] and y <= box[1] and r >= box[2] and b >= box[3]):
            return False
        if _overlap(box, cycle.site) < 0.97 or not _same_dimming(self.reference, current, self.glyph):
            return False
        self.frames.append((cycle.seq, cycle.last))
        if track.get("text"):
            evidence = track.get("evidence", {})
            text = evidence.get("text", {})
            seq, ms = text.get("seq"), text.get("ms")
            if "visual" in evidence or type(seq) is not int or (seq, ms) not in self.frames:
                return False
            if self.stamp is not None and ms < self.stamp:
                return False
            self.stamp = ms
        return True

    def fresh(self, cycle):
        return (
            self.restored and len(self.frames) >= 2 and self.stamp is not None and cycle.last - self.stamp <= cycle.ttl
        )


class VisualCycle:
    """Track one selected site, including a temporary loss of OCR due to dimming.

    The consumed state is the reference. The site must change locally, then
    recover both the glyphs and their surroundings. A global scene transition
    discards the reference. The caller creates a new cycle after each use.
    Retain a cycle while can_track. Only ready admits a recovered shortcut.
    Expired text suspends the shortcut without forgetting the visual transition.
    """

    def __init__(self, image, obj, state, *, ttl_ms=3500, max_gap_ms=250, refractory_ms=180):
        self.epoch = state["epoch"]
        self.stream = state["stream"]
        self.seq = self.start = state["seq"]
        self.ms = self.last = state["ms"]
        self.ttl = ttl_ms
        self.max_gap = max_gap_ms
        self.refractory = refractory_ms
        self.shape = image.shape
        self.site = tuple(obj["box"])
        self.box = self.site
        self.caption = obj["text"]
        self.title = _text(obj)
        self.identity = obj["id"]
        self.ocr_only = obj.get("status") == "observed" or (
            obj.get("status") == "visual_return" and obj.get("ocr_only") is True
        )
        self.read_ms = obj.get("evidence", {}).get("text", {}).get("ms", self.ms)
        self.patch = _thumb(image, self.site)
        self.context = _thumb(image, _surround(self.site, self.shape))
        self.scene = cv.resize(image, (32, 20), interpolation=cv.INTER_NEAREST)
        self.away = self.ready = False
        self.valid = bool(
            self.title
            and state["phase"] != "baseline"
            and obj.get("status") not in ("ambiguous", "missing", "reappeared")
            and 0 <= self.ms - self.read_ms <= ttl_ms
            and max(cv.meanStdDev(self.patch)[1].ravel()) >= 6
        )
        self.can_track = self.valid
        self._last_unmatched = self.ms
        self._dim = None
        self._bright_stamp = None
        if self.valid and not self.ocr_only:
            candidate = _DimRead(image, self)
            if candidate.observe(self, image, state, False):
                self._dim = candidate
        self.reason = "await_change" if self.valid else "invalid_reference"

    @property
    def suspended(self):
        return self.can_track and not self.valid

    def _discard(self, reason):
        self.valid = self.can_track = self.ready = False
        self.reason = reason

    def _reread(self, known, state):
        """Recover expired semantics only from one independently observed caption."""
        if len(known) != 1 or sum(_text(o) == self.title for o in state["objects"]) != 1:
            return
        obj = known[0]
        if obj.get("status") in ("ambiguous", "missing", "reappeared", "visual_return"):
            return
        if obj["id"] != self.identity:
            # Only OCR-only observations may acquire a new ID. The consumed
            # site's exact location and appearance must already have returned.
            if not self.ocr_only or obj.get("status") != "observed" or tuple(obj["box"]) != self.box:
                return
        evidence = obj.get("evidence", {})
        stamp = evidence.get("text", {}).get("ms")
        if (
            "visual" not in evidence
            and stamp is not None
            and self._last_unmatched < stamp <= self.last
            and self.last - stamp <= self.ttl
        ):
            self.read_ms = stamp
            self.valid = True

    def _locate(self, state):
        """Use small continuous displacements only when an unbroken track supports them."""
        track = next((o for o in state["objects"] if o["id"] == self.identity), None)
        if track is None:
            # An OCR-only region can vanish for the dark part of the cycle.
            # In this case only an exact return at the original site is eligible.
            return True
        if track.get("status") in ("ambiguous", "missing", "reappeared") or track.get("since", 0) > self.start:
            return False
        if _overlap(self.box, track["box"]) < 0.6:
            return False
        if track.get("status") == "moved":
            self.box = tuple(track["box"])
        return True

    def observe(self, image, state):
        """Call on *every* frame, even while speech or model selection is pending."""
        self.ready = False
        ms = state["ms"]
        if not self.can_track:
            return
        if (
            self.stream != state["stream"]
            or self.epoch != state["epoch"]
            or state.get("reset")
            or state["phase"] == "baseline"
            or state["seq"] != self.seq + 1
            or not 0 < ms - self.last <= self.max_gap
            or image.shape != self.shape
        ):
            self._discard("discontinuity")
            return
        if not self._locate(state):
            self._discard("identity_lost")
            return
        self.seq, self.last = state["seq"], ms
        if self._bright_stamp is not None:
            # Revalidate a held shortcut on every frame until delivery.
            self.read_ms, self._bright_stamp = self._bright_stamp, None
        self.valid = ms - self.read_ms <= self.ttl
        scene = cv.resize(image, (32, 20), interpolation=cv.INTER_NEAREST)
        similar = cv.inRange(cv.absdiff(self.scene, scene), (0, 0, 0), (22, 22, 22))
        if cv.countNonZero(similar) < 0.52 * similar.size:
            self._discard("scene_changed")
            return
        known = [o for o in state["objects"] if o.get("text") and _overlap(o["box"], self.box) >= 0.6]
        if any(_text(o) != self.title for o in known):
            self._discard("caption_changed")
            return
        mean, fraction = _change(self.patch, _thumb(image, self.box))
        delta = cv.absdiff(self.context, _thumb(image, _surround(self.box, self.shape)))
        context = max(cv.mean(delta)[:3])
        if mean > 16 or fraction > 0.20 or (context > 22 and _surround_changed(delta)):
            self.away = True
        changed = mean > 6 or fraction > 0.025 or context > 8
        if self._dim is not None and not self._dim.observe(self, image, state, changed):
            self._dim = None
        if changed:
            self._last_unmatched = ms
            self.reason = "await_visual_return" if self.valid else "await_fresh_text"
            return
        # Repeated use of our own template is never a new semantic observation.
        if self.suspended:
            self._reread(known, state)
            if self.suspended and not known and self._dim is not None and self._dim.fresh(self):
                self._bright_stamp, self.read_ms = self.read_ms, self._dim.stamp
                self.valid = True
            if self.suspended:
                self.reason = "await_fresh_text"
                return
        else:
            for obj in known:
                if obj.get("status") == "visual_return" or "visual" in obj.get("evidence", {}):
                    continue
                stamp = obj.get("evidence", {}).get("text", {}).get("ms")
                if stamp is not None and self.read_ms < stamp <= ms:
                    self.read_ms = stamp
        self.ready = self.away and ms - self.ms >= self.refractory
        self.reason = "ready" if self.ready else "refractory" if self.away else "await_change"

    def _current(self, state):
        return self.can_track and (self.stream, self.epoch, self.seq, self.last) == (
            state["stream"],
            state["epoch"],
            state["seq"],
            state["ms"],
        )


def cue_state(state, cycles):
    """Build a shortcut-only view. The original objects and their labels stay untouched.

    An OCR ID restart does not rearm a consumed control. If a duplicate caption
    exists, retain it alongside the recovered one so normal uniqueness gates
    reject the ambiguity.
    """
    if not cycles:
        return state
    objects = list(state["objects"])
    for cycle in cycles.values():
        if not cycle._current(state):
            continue
        objects = [
            o
            for o in objects
            if not (o["id"] == cycle.identity or (_text(o) == cycle.title and _overlap(o["box"], cycle.box) >= 0.6))
        ]
        if cycle.valid and cycle.ready:
            objects.append(
                dict(
                    id=cycle.identity,
                    text=cycle.caption,
                    box=list(cycle.box),
                    status="visual_return",
                    ocr_only=cycle.ocr_only,
                    evidence={"text": {"ms": cycle.read_ms}, "visual": {"seq": cycle.seq, "ms": cycle.last}},
                )
            )
    return {**state, "objects": objects}
