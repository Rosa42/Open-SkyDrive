"""Evidence for repeated geometry in independent regions of one BGR frame."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import log, pi

import cv2 as cv
import numpy as np

from .regions_fast import discover
from .visual_change import _validate


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / min(_area(a), _area(b))


@dataclass
class _Glyph:
    box: list[int]
    aspect: float
    cavities: int
    edge: np.ndarray
    distance: np.ndarray
    near: np.ndarray


def _extract(image, box):
    left, top, right, bottom = box
    crop = image[top:bottom, left:right]
    h, w = crop.shape[:2]
    if min(h, w) < 10:
        return None
    scale = min(1, 144 / max(w, h))
    W, H = round(w * scale), round(h * scale)
    if min(H, W) < 10:
        return None
    crop = cv.resize(crop, (W, H), interpolation=cv.INTER_AREA)
    # Polarity and absolute hue are irrelevant to contour correspondence.
    b, g, r = cv.split(cv.morphologyEx(crop, cv.MORPH_GRADIENT, None))
    gradient = cv.max(cv.max(b, g), r)
    split, _ = cv.threshold(gradient, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    raw = cv.compare(gradient, max(10, 0.5 * split), cv.CMP_GT)
    count, labels, stats, _ = cv.connectedComponentsWithStats(raw)
    if count > 96:
        return None
    mask = np.zeros_like(raw)
    distinctive = False
    # Tight proposals sometimes cut a rounded frame into separate corner
    # fragments. A clipped peripheral component never reaches the interior.
    interior = set(np.unique(labels[H // 8 : H - H // 8, W // 8 : W - W // 8]))
    for i, (x, y, a, d, size) in enumerate(stats[1:].tolist(), 1):
        if size < 8 or min(a, d) < 3:
            continue
        touches_x, touches_y = x == 0 or x + a == W, y == 0 or y + d == H
        if i not in interior and (
            (touches_x and touches_y) or (touches_x and a > 0.65 * W) or (touches_y and d > 0.65 * H)
        ):
            continue
        # Remove enclosing rectangular or circular decorations, including rounded corners
        # and concentric outlines. Keep disconnected interior strokes together.
        component = cv.compare(labels[y : y + d, x : x + a], i, cv.CMP_EQ)
        contours = cv.findContours(component, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        outer = max(contours, key=cv.contourArea)
        area = cv.contourArea(outer)
        filled = area / ((a - 1) * (d - 1))
        extent = min(a / W, d / H)
        circular = 4 * pi * area > 0.82 * cv.arcLength(outer, True) ** 2
        if (filled > 0.86 and extent > 0.65) or (circular and extent > 0.84):
            # A decoration and the tip of the inner mark may touch. Only
            # remove the outer band, never the entire connected interior.
            cv.drawContours(component, [outer], 0, 0, max(10, round(0.12 * min(a, d))))
            if cv.countNonZero(component) < 0.02 * a * d:
                continue
            distinctive = True
        distinctive |= filled <= 0.97 and min(a, d) >= 6
        patch = mask[y : y + d, x : x + a]
        cv.bitwise_or(patch, component, dst=patch)
    if not distinctive:
        return None
    x, y, a, d = cv.boundingRect(mask)
    if min(a, d) < 10 or max(a, d) > 6 * min(a, d):
        return None
    tight = mask[y : y + d, x : x + a]
    if not 0.04 <= cv.countNonZero(tight) / (a * d) <= 0.68:
        return None
    # Count substantial enclosed spaces before normalization. A small loop
    # can disappear on the canonical grid while preserving high edge overlap.
    padded = cv.copyMakeBorder(tight, 1, 1, 1, 1, cv.BORDER_CONSTANT)
    _, spaces, voids, _ = cv.connectedComponentsWithStats(cv.bitwise_not(padded))
    enclosed = voids[:, cv.CC_STAT_AREA] >= 0.02 * a * d
    enclosed[[0, spaces[0, 0]]] = False
    cavities = int(np.count_nonzero(enclosed))
    # Preserve aspect ratio and orientation. A reflected silhouette or missing
    # interior stroke should not be explained away by geometric registration.
    u, v = round(40 * a / max(a, d)), round(40 * d / max(a, d))
    thumb = cv.resize(tight, (u, v), interpolation=cv.INTER_AREA)
    edge = np.zeros((48, 48), np.uint8)
    tx, ty = (48 - u) // 2, (48 - v) // 2
    edge[ty : ty + v, tx : tx + u] = cv.compare(thumb, 48, cv.CMP_GT)
    # Upsampling a small proposal also magnifies the gradient kernel.
    # Trim excess edge thickness before measuring contour distance.
    thickness = cv.distanceTransform(edge, cv.DIST_L2, 3)
    # For a strip, average distance approximates half the radius plus
    # half a pixel. Aim for three pixels of edge width but trim at most
    # one pixel per side to preserve small distinguishing details.
    trim = min(1, max(0, 2 * cv.mean(thickness, mask=edge)[0] - 2.5))
    edge = cv.compare(thickness, trim, cv.CMP_GT)
    if cv.countNonZero(edge) < 40:
        return None
    distance = cv.distanceTransform(cv.bitwise_not(edge), cv.DIST_L2, 3)
    bounds = [left + x * w // W, top + y * h // H, left + ((x + a) * w + W - 1) // W, top + ((y + d) * h + H - 1) // H]
    return _Glyph(bounds, a / d, cavities, edge, distance, cv.compare(distance, 2.2, cv.CMP_LE))


def _compare(a, b):
    aspect_error = abs(log(a.aspect / b.aspect))
    if aspect_error > 0.22 or a.cavities != b.cavities:
        return None
    directions = ((a, b), (b, a))
    coverage = [cv.mean(t.near, mask=s.edge)[0] / 255 for s, t in directions]
    if min(coverage) < 0.89:
        return None
    # A high average alone can hide a short, discriminating extra stroke.
    worst = max(cv.minMaxLoc(t.distance, mask=s.edge)[1] for s, t in directions)
    # Symmetric Chamfer distance tolerates the different apparent widths of a
    # thin contour after scaling. Coverage and the worst point still gate both directions.
    mean = sum(cv.mean(t.distance, mask=s.edge)[0] for s, t in directions) / 2
    score = 1 - 0.24 * mean - 0.55 * (1 - min(coverage)) - 0.21 * aspect_error
    if worst > 5.0 or score < 0.82:
        return None
    evidence = dict(
        cavities=a.cavities,
        coverage=[round(x, 4) for x in coverage],
        mean_distance=round(mean, 4),
        max_distance=round(worst, 4),
        aspect_error=round(aspect_error, 4),
    )
    strong = min(coverage) >= 0.96 and worst <= 3.8 and score >= 0.88
    return dict(score=round(score, 4), evidence=evidence, strong=strong)


def visual_pairs(image, candidates=None, *, limit=32):
    """Find unique repeated shapes, unresolved groups and unmatched regions.

    Supply half-open XYXY boxes or objects with box and unique integer/string
    id. Raw boxes and automatic proposals use their zero-based ordinal. Scores
    are geometric similarities, not probabilities. Uniqueness is local to the
    observed proposals in this frame. Truncation prevents a unique match.
    No semantic label or action is inferred.
    """
    _validate(image, 0)
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("expected 1..64 proposals")
    if candidates is None:
        candidates = discover(image, limit=128)
    H, W = image.shape[:2]
    regions, glyphs, seen = [], {}, set()
    for i, obj in enumerate(candidates[:limit]):
        if not isinstance(obj, dict):
            obj = {"box": obj}
        key, box = obj.get("id", i), obj.get("box")
        if type(key) not in (str, int) or key in seen:
            raise ValueError("expected unique integer or string ids")
        seen.add(key)
        row = dict(id=key, box=None, status="invalid")
        regions.append(row)
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or any(type(n) is not int for n in box)
            or not (0 <= box[0] < box[2] <= W and 0 <= box[1] < box[3] <= H)
        ):
            continue
        row["box"] = list(box)
        if obj.get("status") in {"missing", "ambiguous", "reappeared"}:
            row["status"] = "uncertain"
            continue
        glyph = _extract(image, box)
        if glyph is None:
            row["status"] = "insufficient"
            continue
        row.update(glyph_box=glyph.box, status="unmatched")
        glyphs[i] = glyph

    # Nested contours of one mark are one source of visual evidence.
    distinct = []
    for i in sorted(glyphs, key=lambda i: -_area(glyphs[i].box)):
        contained = [
            g.box
            for j, g in glyphs.items()
            if i != j
            and g.cavities
            and _area(g.box) < 0.5 * _area(glyphs[i].box)
            and _overlap(g.box, glyphs[i].box) >= 0.95
        ]
        if any(_overlap(a, b) < 0.1 for a, b in combinations(contained, 2)):
            regions[i]["status"] = "container"
            continue
        duplicate = next((j for j in distinct if _overlap(glyphs[i].box, glyphs[j].box) >= 0.75), None)
        if duplicate is None:
            distinct.append(i)
        else:
            regions[i].update(status="duplicate", duplicate_of=regions[duplicate]["id"])

    links, neighbors = {}, {i: set() for i in distinct}
    for i, j in combinations(sorted(distinct), 2):
        if _overlap(regions[i]["box"], regions[j]["box"]) > 0.1:
            continue
        proof = _compare(glyphs[i], glyphs[j])
        if proof is None:
            continue
        proof.update(
            ids=[regions[k]["id"] for k in (i, j)],
            boxes=[regions[k]["box"] for k in (i, j)],
            glyph_boxes=[glyphs[k].box for k in (i, j)],
        )
        links[i, j] = proof
        neighbors[i].add(j)
        neighbors[j].add(i)

    # A weak competitor may invalidate uniqueness but cannot create a match.
    matches, ambiguous, visited = [], [], set()
    for root in sorted(distinct):
        if root in visited or not neighbors[root]:
            continue
        group, pending = set(), {root}
        while pending:
            i = pending.pop()
            group.add(i)
            pending.update(neighbors[i] - group)
        visited.update(group)
        proofs = [p for (i, _), p in links.items() if i in group]
        if not any(p["strong"] for p in proofs):
            continue
        unique = len(group) == 2 and len(candidates) <= limit
        if unique:
            matches.append(proofs[0])
        else:
            reason = "truncated" if len(candidates) > limit else "alternatives"
            ambiguous.append(dict(ids=[regions[i]["id"] for i in sorted(group)], pairs=proofs, reason=reason))
        for i in group:
            regions[i]["status"] = "matched" if unique else "ambiguous"
    unknown = [r["id"] for r in regions if r["status"] not in {"matched", "ambiguous"}]
    return dict(
        matches=matches, ambiguous=ambiguous, unknown=unknown, regions=regions, dropped=len(candidates) - len(regions)
    )
