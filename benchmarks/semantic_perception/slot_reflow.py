"""Re-identify every surviving member of a compacted row after a proven placement."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from freefall.perception.symbol_memory import _describe, _score, propose_symbols

if __package__:
    from . import slot_selection as selection
else:
    import slot_selection as selection


def _members(image, originals):
    x, y, region = selection._region(image, originals)
    scales = list(map(selection._scale, originals))
    return [
        (x + a, y + t, x + r, y + b)
        for a, t, r, b in propose_symbols(region)
        if min(scales) * 0.7 <= min(r - a, b - t) <= max(scales) * 1.4
    ]


def _strip(boxes, axis):
    """Return measured center and spacing of one straight, uniformly spaced row."""
    centers = np.array([[(x + r) / 2, (t + b) / 2] for x, t, r, b in boxes])
    scale = min(map(selection._scale, boxes))
    if np.ptp(centers[:, 1 - axis]) > 0.08 * scale:
        return None
    spacing = np.diff(np.sort(centers[:, axis]))
    if len(spacing) and (spacing.min() < 0.95 * scale or np.ptp(spacing) > 0.1 * scale):
        return None
    return centers.mean(axis=0), np.median(spacing) if len(spacing) else None


def _registered(a, b):
    """An unselected survivor must keep its interior appearance under translation."""
    if any(abs(i - j) > 2 for i, j in zip(a.shape, b.shape)):
        return False
    if a.shape != b.shape:
        b = cv.resize(b, (a.shape[1], a.shape[0]))
    pad = max(2, round(0.16 * min(a.shape[:2])))
    core = np.s_[pad:-pad, pad:-pad]
    # Each detector edge has half a pixel of rounding on either observation.
    target = a[core]
    if not np.std(target, axis=(0, 1)).max() > 12:
        return False
    window = b[pad - 1 : 1 - pad, pad - 1 : 1 - pad]
    match = cv.matchTemplate(window, target, cv.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv.minMaxLoc(match)
    other = window[y : y + target.shape[0], x : x + target.shape[1]]
    return peak >= 0.92 and (cv.absdiff(target, other).max(axis=2) > 38).mean() <= 0.10


@dataclass(frozen=True)
class Row:
    frame: object
    ids: tuple
    boxes: tuple

    def agrees(self, prior, original):
        return (
            self.ids == prior.ids
            and self.frame.seq > prior.frame.seq
            and 0 < self.frame.ms - prior.frame.ms <= 1250
            and all(selection._aligned(x, y) for x, y in zip(self.boxes, prior.boxes))
            and selection.stable(prior.frame.image, self.frame.image, original)
        )


def measure(initial, originals, sample, grid, remaining):
    """Do not extrapolate a location. Match against all originals, including removed ones."""
    if not remaining or len(remaining) >= len(originals) or len(originals) < 2:
        return None
    icons = _members(sample.image, originals)
    if len(icons) != len(remaining):
        return None
    status = grid.get("member_status")
    if status == "observed":
        others = grid.get("members", ())
        if len(others) != len(icons) or any(sum(selection._aligned(b, a) for b in others) != 1 for a in icons):
            return None
    elif status != "unknown" or grid.get("members") or len(icons) != 1:
        return None
    # A group may shrink, but cannot move to another toolbar.
    size = min(map(selection._scale, originals))
    for axis in (0, 1):
        old, new = _strip(originals, axis), _strip(icons, axis)
        if old and new and np.max(np.abs(old[0] - new[0])) <= 0.08 * size:
            if new[1] is None or abs(old[1] - new[1]) <= 0.1 * size:
                break
    else:
        return None
    old = [_describe(initial, b) for b in originals]
    new = [_describe(sample.image, b) for b in icons]
    if any(value is None for value in old + new):
        return None
    scores = np.array([[_score(a, b) for b in new] for a in old])
    found = []
    for i in sorted(remaining):
        j = int(scores[i].argmax())
        rivals = np.delete(scores[:, j], i).max()
        if len(icons) > 1:
            rivals = max(rivals, np.delete(scores[i], j).max())
        if scores[i, j] < 0.90 or scores[i, j] - rivals < 0.18:
            return None
        x, y, r, b = originals[i]
        a, t, u, v = icons[j]
        if not _registered(initial[y:b, x:r], sample.image[t:v, a:u]):
            return None
        found.append(icons[j])
    if len(set(found)) != len(icons):
        return None
    return Row(sample, tuple(sorted(remaining)), tuple(found))
