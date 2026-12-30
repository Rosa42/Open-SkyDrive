"""Compare visible small and large sequences by geometry, then inspect colour.

Boxes are half-open XYXY in source pixels. The interior point is a visual
location, not evidence of input authority. Indices follow the smaller group's
screen order. Scores quantify agreement, not a calibrated probability.
"""

from __future__ import annotations

from math import hypot, isfinite, log, sqrt

import cv2 as cv
import numpy as np

from .controls import _area, _size
from .visual_change import _validate


_y, _x = np.ogrid[-8:9, -8:9]
_INTERIOR = (_x * _x + _y * _y) <= 6.35**2


def _colour(image, box):
    """Ignore white highlights when a consistent chromatic interior is visible."""
    x, y, r, b = box
    pixels = cv.resize(image[y:b, x:r], (17, 17), interpolation=cv.INTER_LINEAR)[_INTERIOR].astype(np.float32)
    chroma = pixels.max(axis=1) - pixels.min(axis=1)
    cutoff = np.partition(chroma, 2 * len(chroma) // 3)[2 * len(chroma) // 3]
    chosen = pixels[chroma >= cutoff] if cutoff >= 18 else pixels
    representative = np.median(chosen, axis=0)
    close = np.abs(pixels - representative).max(axis=1) <= 30
    if cutoff >= 18:
        direction = representative - representative.mean()
        hues = pixels - pixels.mean(axis=1, keepdims=True)
        strength = np.linalg.norm(hues, axis=1) * np.linalg.norm(direction)
        close |= (chroma >= 0.18 * cutoff) & ((hues * direction).sum(axis=1) > 0.97 * strength)
    support = float(close.mean())
    return np.rint(representative).astype(int).tolist(), round(support, 3)


def _elements(image):
    """Find compact closed interiors without colour or position templates."""
    h, w = image.shape[:2]
    scale = min(1, 768 / max(w, h))
    interpolation = cv.INTER_AREA if scale < 0.45 else cv.INTER_LINEAR
    small = cv.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interpolation)
    sh, sw = small.shape[:2]
    if min(sh, sw) < 12:
        return []
    edges = cv.Canny(small, 18, 48, L2gradient=True)
    contours = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    accepted = []
    for c in sorted(contours, key=cv.contourArea, reverse=True)[:640]:
        l, t, a, d = cv.boundingRect(c)
        if min(a, d) < 6 or max(a, d) > 4 * min(a, d) or not 0.00015 * sh * sw <= a * d <= 0.16 * sh * sw:
            continue
        area = cv.contourArea(c)
        fill = area / (a * d)
        if fill < 0.54 or area < 0.86 * cv.contourArea(cv.convexHull(c)):
            continue
        x = round(l * w / sw)
        y = round(t * h / sh)
        r = round((l + a) * w / sw)
        b = round((t + d) * h / sh)
        box = [x, y, r, b]
        center = [(x + r) // 2, (y + b) // 2]
        # Nested inner and outer strokes describe one support, not two sites.
        if any(
            hypot(center[0] - s["point"][0], center[1] - s["point"][1]) < 0.24 * min(r - x, b - y) for s in accepted
        ):
            continue
        accepted.append(dict(box=box, point=center, fill=round(fill, 3)))
        if len(accepted) >= 96:
            break
    return accepted


def _lines(items):
    """Maximal contiguous rows, columns and oblique runs of similar shapes."""
    if len(items) < 2:
        return []
    centers = np.array([item["point"] for item in items], float)
    sizes = np.array([_size(item["box"]) for item in items], float)
    fill = np.array([item["fill"] for item in items])
    scale = np.sqrt(sizes.prod(axis=1))
    same = np.max(np.abs(np.log(sizes[:, None] / sizes)), axis=2) < 0.28
    same &= np.abs(fill[:, None] - fill) < 0.17
    difference = centers[:, None] - centers
    distances = np.linalg.norm(difference, axis=2)
    pairs = np.triu(same & (distances >= 0.75 * scale[:, None]) & (distances <= 5 * scale[:, None]), 1)
    if np.count_nonzero(pairs) > 512:
        return []
    lines = {}
    for i, j in zip(*np.nonzero(pairs), strict=True):
        tangent = difference[j, i] / distances[i, j]
        if tangent[np.abs(tangent).argmax()] < 0:
            tangent = -tangent
        normal = np.array([-tangent[1], tangent[0]])
        offset = centers - centers[i]
        along = offset @ tangent
        across = np.abs(offset @ normal)
        candidates = np.flatnonzero(same[i] & same[j] & (across < 0.21 * scale))
        ordered = candidates[np.argsort(along[candidates])]
        gap = np.diff(along[ordered])
        local = (scale[ordered[:-1]] + scale[ordered[1:]]) * 0.5
        # Break a run at overlapping shapes and substantial empty space.
        for run in np.split(ordered, np.flatnonzero((gap < 0.72 * local) | (gap > 4.6 * local)) + 1):
            if len(run) < 2 or i not in run or j not in run:
                continue
            key = tuple(run.tolist())
            residual = float((across[run] / scale[run]).mean())
            score = 1 - residual - float(np.std(np.log(scale[run])))
            if key not in lines or score > lines[key][0]:
                lines[key] = score, tangent.tolist()
    kept = []
    for key in sorted(lines, key=lambda k: (-len(k), -lines[k][0])):
        if any(set(key).issubset(existing) for existing in kept):
            continue
        kept.append(key)
        if len(kept) >= 48:
            break
    groups = []
    for key in kept:
        items_in_line = [items[i] for i in key]
        l, t, r, b = zip(*(m["box"] for m in items_in_line), strict=True)
        score, direction = lines[key]
        groups.append(
            dict(
                id=len(groups),
                members=items_in_line,
                box=[min(l), min(t), max(r), max(b)],
                direction=[round(v, 4) for v in direction],
                confidence=round(score, 3),
            )
        )
    return groups


def _geometry(group):
    items = group["members"]
    center = np.array([m["point"] for m in items])
    sizes = np.array([_size(m["box"]) for m in items])
    scale = float(np.sqrt(sizes.prod(axis=1)).mean())
    shape = float(np.mean(sizes.max(axis=1) / sizes.min(axis=1)))
    steps = np.linalg.norm(np.diff(center, axis=0), axis=1) / scale
    fill = sum(m["fill"] for m in items) / len(items)
    return scale, shape, steps, fill


def _pairings(groups):
    """No comparison of observed colours influences ordering or pair selection."""
    geometry = [_geometry(g) for g in groups]
    options = []
    for i, a in enumerate(groups):
        size, aspect, steps, fill = geometry[i]
        for j, b in enumerate(groups):
            scale, shape, gaps, density = geometry[j]
            if (
                len(steps) != len(gaps)
                or scale < size * 1.45
                or abs(log(aspect / shape)) > 0.25
                or abs(fill - density) > 0.18
            ):
                continue
            if any(_intersection_ratio(s["box"], c["box"]) > 0.25 for s in a["members"] for c in b["members"]):
                continue
            direct = float(np.max(np.abs(np.log(steps / gaps))))
            reverse = float(np.max(np.abs(np.log(steps / gaps[::-1]))))
            alignment = float(np.dot(a["direction"], b["direction"]))
            if min(direct, reverse) > 0.30:
                continue
            # Read parallel arrays in the same geometric direction. A rotated,
            # symmetric layout has two equally valid orders without more cues.
            if abs(direct - reverse) > 0.11:
                flipped = reverse < direct
                order = "spacing"
            elif abs(alignment) >= 0.92:
                flipped = alignment < 0
                order = "parallel"
            else:
                flipped = None
                order = "ambiguous"
            error = min(direct, reverse) if flipped is None else (reverse if flipped else direct)
            if error > 0.30:
                continue
            agreement = 1 - error
            support = min(1, 1 - 1 / (len(steps) + 1))
            score = 0.45 * agreement + 0.30 * min(a["confidence"], b["confidence"]) + 0.25 * support
            options.append(
                dict(reference_id=i, candidate_id=j, reversed=flipped, order=order, confidence=round(score, 3))
            )
    return sorted(options, key=lambda p: -p["confidence"])


def _intersection_ratio(a, b):
    l, t, r, d = a
    x, y, u, v = b
    return max(0, min(r, u) - max(l, x)) * max(0, min(d, v) - max(t, y)) / min(_area(a), _area(b))


def _relation(a, b):
    distance = sqrt(sum((x - y) ** 2 for x, y in zip(a["bgr"], b["bgr"], strict=True)) / 3)
    similarity = 1 / (1 + (distance / 40) ** 2)
    confidence = min(a["confidence"], b["confidence"])
    if confidence < 0.60 or 0.5 < similarity < 0.84:
        status = "unknown"
    else:
        status = "match" if similarity >= 0.84 else "mismatch"
    return status, round(similarity, 3), round(confidence * abs(2 * similarity - 1), 3)


def observe(image):
    """Locate groups and report visual correspondence. No click selection."""
    _validate(image, 0)
    groups = _lines(_elements(image))
    for group in groups:
        for item in group["members"]:
            if "bgr" not in item:
                item["bgr"], item["confidence"] = _colour(image, item["box"])
    options = _pairings(groups)
    out = dict(
        status="unknown",
        reason="no_pair",
        confidence=0.0,
        groups=groups,
        options=options[:8],
        reference=None,
        candidate=None,
        comparisons=[],
        mismatches=[],
        unknown=[],
    )
    if not options:
        return out
    best = options[0]
    if len(options) > 1 and best["confidence"] - options[1]["confidence"] < 0.06:
        out.update(status="ambiguous", reason="multiple_pairs")
        return out
    if best["reversed"] is None:
        out.update(status="ambiguous", reason="orientation")
        return out
    ref = groups[best["reference_id"]]
    candidate = groups[best["candidate_id"]]
    out.update(
        status="observed", reason=best["order"], confidence=best["confidence"], reference=ref, candidate=candidate
    )
    for i, a in enumerate(ref["members"]):
        j = len(candidate["members"]) - i - 1 if best["reversed"] else i
        b = candidate["members"][j]
        status, similarity, confidence = _relation(a, b)
        out["comparisons"].append(
            dict(
                index=i,
                candidate_index=j,
                status=status,
                point=b["point"],
                box=b["box"],
                bgr=b["bgr"],
                reference_bgr=a["bgr"],
                similarity=similarity,
                confidence=confidence,
            )
        )
        if status == "mismatch":
            out["mismatches"].append(i)
        if status == "unknown":
            out["unknown"].append(i)
    return out


def _same_layout(previous, current):
    if not previous or len(previous) != len(current):
        return False
    for old, new in zip(previous, current, strict=True):
        for a, b in zip(old, new, strict=True):
            if _intersection_ratio(a["box"], b["box"]) < 0.82 or abs(log(_area(a["box"]) / _area(b["box"]))) > 0.22:
                return False
    return True


class PaletteStream:
    """A causal stability check for one screen source. No hidden colour memory."""

    def __init__(self, *, max_gap_ms=200):
        if not isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("expected a positive finite gap")
        self.max_gap_ms = max_gap_ms
        self._last = None
        self._previous = []
        self._layout = []
        self._anchors = []
        self._counts = []
        self._since = None
        self._layouts = 0

    def feed(self, image, ms, *, seq=None, epoch=0):
        _validate(image, ms)
        if seq is None:
            seq = 0 if self._last is None else self._last[0] + 1
        if type(seq) is not int or type(epoch) is not int or min(seq, epoch) < 0:
            raise ValueError("invalid frame sequence")
        reset = "initial"
        if self._last is not None:
            i, e, t, shape = self._last
            if epoch < e or (epoch == e and (ms <= t or seq <= i)):
                raise ValueError("non-increasing frame order")
            if epoch != e:
                reset = "epoch"
            elif shape != image.shape:
                reset = "resize"
            elif seq != i + 1:
                reset = "missing_frame"
            elif ms - t > self.max_gap_ms:
                reset = "time_gap"
            else:
                reset = None
        out = observe(image)
        self._last = (seq, epoch, ms, image.shape)
        current = []
        for row in out["comparisons"]:
            pair = (out["reference"]["members"][row["index"]], out["candidate"]["members"][row["candidate_index"]])
            current.append(
                tuple(dict(box=tuple(s["box"]), bgr=tuple(s["bgr"]), confidence=s["confidence"]) for s in pair)
            )
        # Compare to the original stable layout as well as the previous
        # observation. Small per-frame drift can add up to a different site.
        same = not reset and _same_layout(self._layout, current) and _same_layout(self._previous, current)
        if not same:
            self._layout = current
            self._anchors = current.copy()
        if not same and self._previous and not reset:
            reset = "layout" if current else "unresolved"
        changes = []
        counts = []
        for i, pair in enumerate(current):
            row = out["comparisons"][i]
            unchanged = bool(same)
            if same:
                if any(_relation(a, b)[0] != "match" for a, b in zip(self._anchors[i], pair, strict=True)):
                    unchanged = False
                for side, old, new in zip(("reference", "candidate"), self._previous[i], pair, strict=True):
                    state, _, support = _relation(old, new)
                    if state != "match":
                        unchanged = False
                    if state == "mismatch":
                        changes.append(
                            dict(
                                side=side,
                                index=i,
                                before_bgr=list(old["bgr"]),
                                bgr=list(new["bgr"]),
                                confidence=support,
                            )
                        )
            n = self._counts[i] + 1 if unchanged else 1
            row["stable_frames"] = n if row["status"] != "unknown" else 0
            if row["stable_frames"] <= 1:
                self._anchors[i] = pair
            counts.append(row["stable_frames"])
        stable = min(counts, default=0)
        if stable <= 1:
            self._since = ms
        self._previous = current
        self._counts = counts
        self._layouts = self._layouts + 1 if same else int(bool(current))
        out.update(
            ms=ms,
            seq=seq,
            epoch=epoch,
            reset=reset,
            changes=changes,
            layout_frames=self._layouts,
            stable_frames=stable,
            stable_ms=ms - self._since,
        )
        return out
