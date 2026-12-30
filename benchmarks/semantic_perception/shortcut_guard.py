"""A negative-only check for a previously observed group of shortcuts.

Only a sent, repeating action can supply the initial reference. Observe the
control dimming independently and returning before recognizing joint dimming.
Missing or inconsistent evidence discards the check. It never grants a key.
"""

from __future__ import annotations

import re

import cv2 as cv
import numpy as np

from freefall.perception.controls import _components, _siblings, _surface_boxes


def _words(value):
    return " ".join(re.findall(r"\w+", (value or "").casefold()))


def _inside(rect, box):
    x, y, r, b = rect
    l, t, u, v = box
    return l <= x < r <= u and t <= y < b <= v


def _group(image, state, bindings, cycle):
    """Find one fully named sibling group containing the executed site."""
    anchors = []
    for obj in state["objects"]:
        stamp = obj.get("evidence", {}).get("text", {})
        text = _words(obj.get("text"))
        if (
            not text
            or not obj.get("box")
            or obj.get("status") in ("ambiguous", "reappeared", "missing", "lost")
            or not obj.get("since", 0) <= stamp.get("seq", -1) <= state["seq"]
            or not 0 <= state["ms"] - stamp.get("ms", -1e9) <= cycle.ttl
        ):
            continue
        for key, caption in bindings:
            if text == caption or text.startswith(caption + " "):
                anchors.append((tuple(obj["box"]), key, obj.get("id")))
    if len({key for _, key, _ in anchors}) < 2:
        return None
    # Only enclosure geometry is needed. Skip per-control appearance
    # ranking and always measure the actual glyphs in the source frame.
    h, w = image.shape[:2]
    scale = min(1, 512 / max(h, w))
    view = cv.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    ratios = w / view.shape[1], h / view.shape[0]
    surfaces = [tuple(round(v * ratios[i % 2]) for i, v in enumerate(box)) for box in _surface_boxes(view)]
    candidates = []
    for group in _components(surfaces, _siblings):
        boxes = [surfaces[i] for i in group]
        if len(boxes) < 2 or sum(_inside(cycle.site, b) for b in boxes) != 1:
            continue
        keys = []
        for box in boxes:
            present = {key for rect, key, _ in anchors if _inside(rect, box)}
            if len(present) != 1:
                break
            keys.append(present.pop())
        if len(set(keys)) != len(boxes):
            continue
        primary = next(i for i, b in enumerate(boxes) if _inside(cycle.site, b))
        if (cycle.site, keys[primary], cycle.identity) in anchors:
            candidates.append((boxes, keys, primary))
    return candidates[0] if len(candidates) == 1 else None


def _sample(image, box):
    x, y, r, b = box
    pad = max(1, min(b - y, r - x) // 10)
    inner = image[y + pad : b - pad, x + pad : r - pad]
    glyph = cv.resize(cv.cvtColor(inner, cv.COLOR_BGR2GRAY), (72, 24), interpolation=cv.INTER_AREA)
    return glyph, float(np.median(glyph)), float(glyph.std())


def _scene(image):
    return cv.resize(image, (32, 24), interpolation=cv.INTER_NEAREST)


class ShortcutGuard:
    """Call observe before selection and sent only upon actual delivery."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._candidate = self._group = None
        self._reference = self._background = self._surface = None
        self._count = 0
        self._veto = self._armed = False
        self._threshold = None

    def sent(self, cycle, state):
        """The first delivered cycle in this view defines the usable appearance."""
        if self._group or self._candidate is None or cycle is None:
            return
        image, observed, bindings = self._candidate
        self._candidate = None
        if (
            not cycle.valid
            or state is not observed
            or cycle.start != state["seq"]
            or cycle.ms != state["ms"]
            or cycle.stream != state["stream"]
            or cycle.epoch != state["epoch"]
            or image.shape != cycle.shape
        ):
            return
        group = _group(image, state, bindings, cycle)
        if not group:
            return
        reference = [_sample(image, box) for box in group[0]]
        if any(level <= 0 or contrast < 6 for _, level, contrast in reference):
            return
        self._group, self._reference = group, reference
        self._background = _scene(image)
        self._surface = cycle.stream, cycle.epoch, image.shape, bindings
        self._last = cycle.start, cycle.ms
        self._deadline = cycle.ms + cycle.ttl
        self._gap = cycle.max_gap

    def observe(self, image, state, bindings):
        """Recheck independently sampled glyphs even when dimming interrupts OCR."""
        self._candidate = None
        entries = sorted((b["key"], _words(b["visible"])) for b in bindings or () if b.get("visible"))
        if state.get("reset") or state.get("phase") == "baseline" or len(entries) < 2:
            self.reset()
            return
        if not self._group:
            self._candidate = image, state, entries
            return
        seq, ms = state["seq"], state["ms"]
        if (
            (state["stream"], state["epoch"], image.shape, entries) != self._surface
            or seq != self._last[0] + 1
            or not 0 < ms - self._last[1] <= self._gap
            or (not self._armed and ms > self._deadline)
        ):
            self.reset()
            return
        self._last = seq, ms
        # A global cut or fade cannot serve as evidence of local disabling.
        scene = _scene(image)
        if np.mean(cv.absdiff(scene, self._background).max(axis=2) < 20) < 0.55:
            self.reset()
            return
        boxes, _, primary = self._group
        drops, lit = [], []
        for box, (old, level, contrast) in zip(boxes, self._reference, strict=True):
            glyph, current, texture = _sample(image, box)
            if texture < 3 or cv.matchTemplate(glyph, old, cv.TM_CCOEFF_NORMED)[0, 0] < 0.92:
                self.reset()
                return
            # Both the fill and the text contrast must attenuate.
            change = 1 - current / level, 1 - texture / contrast
            drops.append(min(change))
            lit.append(max(map(abs, change)) < 0.10)
        if self._threshold is None:
            if drops[primary] > 0.20 and all(value for i, value in enumerate(lit) if i != primary):
                self._threshold = drops[primary] * 0.5
            return
        if all(lit):
            self._armed = True
            self._veto = False
            self._count = 0
        elif self._armed:
            self._count = self._count + 1 if min(drops) >= self._threshold else 0
            # One sibling can finish its ordinary animation after the group
            # has dimmed. Require a full visual return to clear the veto.
            self._veto |= self._count >= 2

    def veto(self, key):
        return bool(self._veto and key in self._group[1])
