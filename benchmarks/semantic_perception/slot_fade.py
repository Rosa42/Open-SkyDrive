"""A narrow veto check for a redundant, shrinking visual request.

Never recover an identity from a fade. Both earlier readings must have
independently resolved on the current view. A failed check preserves the veto.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np


def _geometry(item):
    if item.geometry is None:
        return None
    epoch, (x, y, r, b), (l, t, u, v) = item.geometry
    size = np.array([r - x, b - y, u - l, v - t], dtype=float)
    if min(size) < 20 or max(size) > 256:
        return None
    offset = np.array([l + u - x - r, t + v - y - b]) / (2 * size[:2])
    return epoch, size, offset


def _shrinking(first, second, last):
    measurements = [_geometry(item) for item in (first, second, last)]
    if any(g is None for g in measurements) or len({g[0] for g in measurements}) != 1:
        return False
    (_, a, u), (_, b, v), (_, c, w) = measurements
    scale = c / b
    return (
        np.max(np.abs(a / b - 1)) <= 0.05
        and 0.65 <= scale.min() <= scale.max() <= 0.92
        and np.ptp(scale) <= 0.04
        and max(np.linalg.norm(u - w), np.linalg.norm(v - w)) <= 0.06
    )


def _single_boundary(mask):
    """A background transition must traverse the patch, not just paint the icon."""
    side = cv.medianBlur(mask.astype(np.uint8), 3)
    for view in (side, side.T):
        if not np.all(np.count_nonzero(view[:, 1:] != view[:, :-1], axis=1) == 1):
            continue
        if np.ptp(view[:, 0]):
            continue
        x, y = np.arange(len(view)), view.sum(axis=1)
        if np.max(np.abs(np.polyval(np.polyfit(x, y, 1), x) - y)) <= 1.5:
            return True
    return False


def _consistent_blend(early, late, tags, target):
    """Check an alpha blend with a two-tone background using only observed crops."""
    h, w = late.shape[:2]
    original = cv.resize(early, (w, h), interpolation=cv.INTER_AREA).astype(float)
    current = late.astype(float)
    # Rounded corners are not pigment samples. Reserve a ring separate
    # from the illustration to estimate the direction of background change.
    y, x = np.indices((h, w))
    dy, dx = round(h * 0.12), round(w * 0.12)
    inside = np.s_[dy:-dy, dx:-dx]
    border = ((y < h * 0.22) | (y > h * 0.78) | (x < w * 0.20) | (x > w * 0.80))[inside]
    original, current = original[inside], current[inside]
    plain, mixed = original[border], current[border]
    ref, tone = np.median(plain, axis=0), np.median(mixed, axis=0)
    if np.percentile(np.abs(plain - ref).max(axis=1), 95) > 10:
        return False
    _, energy, axes = np.linalg.svd(mixed - tone, full_matrices=False)
    if energy[0] < 8 * np.sqrt(len(mixed)) or energy[1] > 0.25 * energy[0]:
        return False
    # In the orthogonal channels, the reference texture must survive with
    # a single attenuation factor. Flat swatches cannot demonstrate this.
    projection = np.eye(3) - np.outer(axes[0], axes[0])
    a, b = (original - ref) @ projection, (current - tone) @ projection
    ink = np.linalg.norm(a, axis=2) > 12
    if not 0.04 < ink.mean() < 0.55:
        return False
    alpha = np.vdot(a[ink], b[ink]) / np.vdot(a[ink], a[ink])
    if not 0.60 <= alpha <= 0.90:
        return False
    a, b = (p - p.mean(axis=(0, 1)) for p in (a, b))
    if np.vdot(a, b) <= 0.90 * np.linalg.norm(a) * np.linalg.norm(b):
        return False
    # A competing header consistent with *any* physical background vetoes
    # the check. Widen the possible range to include measurement error.
    low = alpha - 0.08
    feasible = [
        i for i, tag in enumerate(tags)
        if np.all(tone >= low * tag.tone - 18)
        and np.all(tone <= low * tag.tone + (1 - low) * 255 + 18)
    ]
    if feasible != [target]:
        return False
    residual = current - alpha * original
    direction = residual @ axes[0]
    bounds = np.percentile(direction[border], [10, 90])
    side = direction > bounds.mean()
    if np.ptp(bounds) < 18 or not _single_boundary(side):
        return False
    levels = np.array([np.median(residual[border & (side == value)], axis=0) for value in (False, True)])
    if levels.min() < -6 or levels.max() > (1 - alpha) * 255 + 6:
        return False
    error = np.abs(residual - levels[side.astype(int)]).max(axis=2)
    return bool(np.percentile(error, 95) <= 10 and np.percentile(error[ink], 95) <= 12 and error.max() <= 26)


def redundant_exit(evidence, index, matcher):
    """Test a single unresolved trailing tag. It contributes no support."""
    if index < 2:
        return False
    (first, one), (second, two), (last, value) = evidence[index - 2 : index + 1]
    uid, target = value["uid"], one.get("tag")
    if (
        value["kind"] != "request"
        or uid is None
        or value.get("tag") is not None
        or target is None
        or one != two
        or one != dict(value, tag=target)
        or not first.sequence < second.sequence < last.sequence
        or not 0 < last.ms - first.ms <= 2500
        or any(row["uid"] == uid and row != one for _, row in evidence[:index])
        or any(row["uid"] == uid for _, row in evidence[index + 1 :])
        or not _shrinking(first, second, last)
    ):
        return False
    tags = matcher.tags
    if len(tags) < 2 or any(tag is None for tag in tags):
        return False
    return all(_consistent_blend(old.tag, last.tag, tags, target) for old in (first, second))
