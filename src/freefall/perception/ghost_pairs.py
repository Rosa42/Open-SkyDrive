"""Within-frame correspondence between solid cards and faded outlined copies."""

from __future__ import annotations

from itertools import product

import cv2 as cv
import numpy as np

from .controls import analyze_controls
from .visual_change import _validate


def _border(patch, pad):
    """Count sides with repeated gaps in a tangential edge-strength profile."""
    dashed = solid = 0
    for image in (patch, patch.swapaxes(0, 1)):
        corner = pad + round(0.13 * (image.shape[1] - 2 * pad))
        for side in (image, image[::-1]):
            band = side[: 2 * pad + 1, corner:-corner].astype(np.int16)
            profile = np.max(np.abs(band[3:] - band[:-3]), axis=(0, 2))
            low, high = np.percentile(profile, [20, 80])
            if high < 12:
                continue
            active = profile > (low + high) / 2
            change = np.diff(np.pad(active.astype(np.int8), 1))
            peaks = np.flatnonzero(change == 1)
            periods = np.diff(peaks)
            if (
                high - low >= 10
                and low <= 0.6 * high
                and len(periods) >= 2
                and 0.2 <= active.mean() <= 0.8
                and periods.std() <= 0.35 * periods.mean()
            ):
                dashed += 1
            elif low >= 10:
                solid += 1
    return dashed, solid


def _foreground(roi):
    """Interpolate the local backdrop from opposite strips, including gradients."""
    h, w = roi.shape[:2]
    data = roi.astype(np.float32)
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    backdrop = data[:, :4].mean(axis=1, keepdims=True) * (1 - u) + data[:, -4:].mean(axis=1, keepdims=True) * u
    rest = data - backdrop
    backdrop += rest[:4].mean(axis=0, keepdims=True) * (1 - v) + rest[-4:].mean(axis=0, keepdims=True) * v
    contrast = np.max(np.abs(data - backdrop), axis=2).clip(0, 255).astype(np.uint8)
    level, _ = cv.threshold(contrast, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    mask = cv.compare(contrast, max(10, level * 0.60), cv.CMP_GT)
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if not 1 < count <= 100:
        return None
    i = int(np.argmax(stats[1:, cv.CC_STAT_AREA])) + 1
    x, y, a, b, pixels = stats[i].tolist()
    if min(a, b) < 9 or not 0.012 <= pixels / (w * h) <= 0.7 or pixels < cv.countNonZero(mask) * 0.65:
        return None
    # Preserve support for disconnected details substantial enough to distinguish
    # two otherwise similar marks. Reject clipped or diffuse silhouettes.
    keep = stats[:, cv.CC_STAT_AREA] >= max(8, 0.04 * pixels)
    keep[0] = False
    mask = keep[labels].astype(np.uint8)
    x, y, a, b = cv.boundingRect(mask)
    if x == 0 or y == 0 or x + a == w or y + b == h or max(a, b) > 5 * min(a, b):
        return None
    saturation = cv.mean(cv.cvtColor(roi, cv.COLOR_BGR2HSV)[:, :, 1], mask=mask)[0] / 255
    strength = cv.mean(contrast, mask=mask)[0]
    if strength < 16:
        return None
    # Shape drives correspondence. Saturation and contrast only establish the
    # relative fade between a continuous and a broken outer contour.
    shape = np.zeros((50, 50), np.float32)
    dx, dy = round(44 * a / max(a, b)), round(44 * b / max(a, b))
    u, v = (50 - dx) // 2, (50 - dy) // 2
    shape[v : v + dy, u : u + dx] = cv.resize(
        mask[y : y + b, x : x + a].astype(np.float32), (dx, dy), interpolation=cv.INTER_AREA
    )
    shape = cv.normalize(cv.GaussianBlur(shape, (5, 5), 0.9), None)
    return shape, round(saturation, 4), round(strength, 2), [x, y, x + a, y + b]


def _measure(image, box):
    x, y, r, b = box
    w, h = r - x, b - y
    if min(w, h) < 28 or max(w, h) > 4 * min(w, h):
        return None
    # Inspect both sides of an imperfect proposal without copying the full frame.
    pad = round(0.08 * min(w, h))
    H, W = image.shape[:2]
    patch = image[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad]
    patch = cv.copyMakeBorder(
        patch, max(0, pad - y), max(0, b + pad - H), max(0, pad - x), max(0, r + pad - W), cv.BORDER_REPLICATE
    )
    if max(w, h) > 192:
        scale = 192 / max(w, h)
        pad = max(2, round(pad * scale))
        patch = cv.resize(patch, (round(w * scale) + 2 * pad, round(h * scale) + 2 * pad), interpolation=cv.INTER_AREA)
    dashed, solid = _border(patch, pad)
    if dashed >= 2:
        role = "outline"
    elif solid >= 2 and not dashed:
        role = "solid"
    else:
        return None
    ph, pw = patch.shape[0] - 2 * pad, patch.shape[1] - 2 * pad
    inset = round(0.09 * min(ph, pw))
    margin = pad + inset
    signal = _foreground(patch[margin:-margin, margin:-margin])
    if signal is None:
        return None
    shape, saturation, contrast, (u, v, q, t) = signal
    glyph = [
        x + round((u + inset) * w / pw),
        y + round((v + inset) * h / ph),
        x + round((q + inset) * w / pw),
        y + round((t + inset) * h / ph),
    ]
    return shape, dict(
        role=role, dashed_sides=dashed, solid_sides=solid, glyph_box=glyph, saturation=saturation, contrast=contrast
    )


def _geometry(a, b):
    if a["group"] is not None and b["group"] is not None and a["group"] != b["group"]:
        return False
    x, y, r, d = a["box"]
    l, t, u, v = b["box"]
    if min(r, u) > max(x, l) and min(d, v) > max(y, t):
        return False
    ratio = (r - x) * (v - t) / ((d - y) * (u - l))
    return 0.65 <= ratio <= 1.55


def _compatible(a, b):
    if not _geometry(a, b):
        return False
    saturation = a["saturation"] - b["saturation"]
    strength = a["contrast"] / b["contrast"]
    return (saturation >= 0.10 and strength >= 0.65) or (saturation >= -0.06 and strength >= 1.35)


def _edges(image, row):
    x, y, r, b = row["glyph_box"]
    if min(r - x, b - y) < 10:
        return None
    crop = cv.resize(image[y:b, x:r], (48, 48), interpolation=cv.INTER_AREA)
    gradient = cv.morphologyEx(crop, cv.MORPH_GRADIENT, None).max(axis=2)
    return cv.GaussianBlur(gradient, (3, 3), 0.8)


def _correlation(a, b):
    if a is None or b is None or min(a[3:-3, 3:-3].std(), b[3:-3, 3:-3].std()) < 3:
        return 0.0
    return min(float(cv.matchTemplate(x, y[3:-3, 3:-3], cv.TM_CCOEFF_NORMED).max()) for x, y in ((a, b), (b, a)))


class Measurements:
    """One previous frame per observer. No assignments or action state."""

    def __init__(self):
        self.image = None
        self.values = {}
        self.hits = 0

    def read(self, image, box):
        if self.image is not None and image.shape == self.image.shape and tuple(box) in self.values:
            x, y, r, b = box
            pad = round(0.08 * min(r - x, b - y))
            region = np.s_[max(0, y - pad) : b + pad, max(0, x - pad) : r + pad]
            if np.array_equal(image[region], self.image[region]):
                self.hits += 1
                return self.values[tuple(box)]
        return _measure(image, box)


def ghost_pairs(image, candidates=None, *, limit=32, cache=None):
    """Return reciprocal, unambiguous cross-appearance pairs in a single BGR image.

    Pass an analyze_controls layout, control rows, or half-open XYXY boxes.
    Without proposals, discover controls from the image. Indices are local to
    this call. Source and destination are visual roles only. No actions, task
    permissions or labels are inferred. Similarity is not a probability.
    """
    _validate(image, 0)
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("expected 1..64 proposals")
    if candidates is None:
        candidates = analyze_controls(image, [])
    if isinstance(candidates, dict):
        candidates = candidates["controls"]
    H, W = image.shape[:2]
    rows, features, observed = [], {}, {}
    if cache is not None:
        cache.hits = 0
    for i, item in enumerate(candidates[:limit]):
        if not isinstance(item, dict):
            item = dict(box=item)
        box = item.get("box")
        row = dict(index=i, group=item.get("group"), box=None, reason="invalid")
        rows.append(row)
        if (
            not isinstance(box, (tuple, list))
            or len(box) != 4
            or any(type(n) is not int for n in box)
            or not (0 <= box[0] < box[2] <= W and 0 <= box[1] < box[3] <= H)
        ):
            continue
        row.update(box=list(box), reason="insufficient")
        if item.get("status") in ("missing", "ambiguous", "reappeared"):
            continue
        measured = cache.read(image, box) if cache is not None else _measure(image, box)
        observed[tuple(box)] = measured
        if measured is not None:
            features[i], details = measured
            row.update(details, reason="unmatched")
            row["glyph_box"] = list(details["glyph_box"])
    if cache is not None:
        cache.image = image.copy() if observed else None
        cache.values = observed
    sources = [i for i in features if rows[i]["role"] == "solid"]
    destinations = [i for i in features if rows[i]["role"] == "outline"]
    scores, silhouettes, texture, gradients = {}, {}, {}, {}
    for i, j in product(sources, destinations):
        a, b = rows[i], rows[j]
        if not _geometry(a, b):
            continue
        score = max(0.0, min(1.0, float(np.sum(features[i] * features[j]))))
        silhouettes[i, j] = score
        if _compatible(a, b):
            scores[i, j] = score
        elif score >= 0.94 and a["saturation"] <= 0.2 and a["contrast"] >= 1.25 * b["contrast"]:
            # A neutral source may gain a tint on a different background.
            # Require a separate check of the contours inside the silhouette.
            for k in (i, j):
                if k not in gradients:
                    gradients[k] = _edges(image, rows[k])
            correlation = _correlation(gradients[i], gradients[j])
            if correlation >= 0.90:
                scores[i, j] = score
                texture[i, j] = round(correlation, 4)
    dropped = len(candidates) - len(rows)
    matches, ambiguous = [], []
    for (i, j), score in scores.items():
        if score < 0.92:
            continue
        rivals = silhouettes if (i, j) in texture else scores
        other = max((s for (u, v), s in rivals.items() if (u == i) != (v == j)), default=0)
        reason = "truncated" if dropped else "competing" if score - other < 0.055 else "reciprocal"
        a, b = rows[i], rows[j]
        evidence = dict(
            source_glyph=a["glyph_box"],
            destination_glyph=b["glyph_box"],
            solid_sides=a["solid_sides"],
            dashed_sides=b["dashed_sides"],
            saturation=[a["saturation"], b["saturation"]],
            contrast=[a["contrast"], b["contrast"]],
            runner_up=round(other, 4),
        )
        if (i, j) in texture:
            evidence["edge_correlation"] = texture[i, j]
        pair = dict(
            source=a["box"],
            destination=b["box"],
            source_index=i,
            destination_index=j,
            score=round(score, 4),
            reason=reason,
            evidence=evidence,
        )
        if reason == "reciprocal":
            matches.append(pair)
            a["reason"] = b["reason"] = "matched"
        elif score >= other:
            ambiguous.append(pair)
            a["reason"] = b["reason"] = "ambiguous"
    unknown = [row["index"] for row in rows if row["reason"] not in ("matched", "ambiguous")]
    return dict(matches=matches, ambiguous=ambiguous, unknown=unknown, regions=rows, dropped=dropped)
