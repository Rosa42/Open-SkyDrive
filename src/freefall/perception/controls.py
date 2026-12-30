"""Screen-only UI structure. All indices and appearance hints are frame local.

The analysis describes likely affordances, not hit testing or authority. An
outer caption may name a region without being a valid click target itself.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .visual_change import _validate


def _size(box):
    x, y, r, b = box
    return r - x, b - y


def _area(box):
    w, h = _size(box)
    return w * h


def _center(box):
    x, y, r, b = box
    return (x + r) / 2, (y + b) / 2


def _intersection(a, b):
    x, y, r, d = a
    l, t, u, v = b
    return max(0, min(r, u) - max(x, l)) * max(0, min(d, v) - max(y, t))


def _iou(a, b):
    common = _intersection(a, b)
    return common / (_area(a) + _area(b) - common)


def _union(boxes):
    l, t, r, b = zip(*boxes)
    return [min(l), min(t), max(r), max(b)]


def _objects(objects, w, h):
    for obj in objects[:160]:
        box = obj.get("box")
        if (
            obj.get("status") in ("missing", "ambiguous", "reappeared")
            or type(obj.get("id")) is not int
            or not isinstance(box, (list, tuple))
            or len(box) != 4
            or any(type(v) is not int for v in box)
        ):
            continue
        l, t, r, b = box
        if 0 <= l < r <= w and 0 <= t < b <= h:
            yield obj


def _captions(objects):
    rows = []
    for obj in objects:
        text = " ".join((obj.get("text") or "").split())[:160]
        if not text:
            continue
        prior = next(
            (o for o in rows if o["text"].casefold() == text.casefold() and _iou(o["box"], obj["box"]) > 0.60), None
        )
        if prior is not None:
            prior["text_ids"].append(obj["id"])
        else:
            rows.append(dict(text=text, box=list(obj["box"]), text_ids=[obj["id"]]))
    # Contradictory OCR at the same site must not become a named option.
    return [
        row for row in rows if not any(other is not row and _iou(row["box"], other["box"]) > 0.73 for other in rows)
    ]


def _surface_boxes(image):
    """Closed silhouettes and faint inner borders, with near-duplicate suppression."""
    H, W = image.shape[:2]
    scale = min(1.0, 896 / max(H, W))
    h, w = max(1, round(H * scale)), max(1, round(W * scale))
    small = cv.resize(image, (w, h), interpolation=cv.INTER_AREA)
    small = cv.GaussianBlur(small, (3, 3), 0.55)
    edges = cv.Canny(small, 10, 32, L2gradient=True)
    gradient = cv.morphologyEx(small, cv.MORPH_GRADIENT, None)
    weak = cv.bitwise_not(cv.inRange(gradient, (0, 0, 0), (10, 10, 10)))
    boxes = []
    for mask in (edges, weak):
        contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
        if len(contours) > 6400:
            continue
        for c in sorted(contours, key=cv.contourArea, reverse=True)[:400]:
            x, y, a, b = cv.boundingRect(c)
            if (
                min(a, b) < 8
                or not 0.00065 <= a * b / (h * w) <= 0.76
                or max(a / b, b / a) > 8
                or cv.contourArea(c) < 0.75 * a * b
            ):
                continue
            box = [round(x * W / w), round(y * H / h), round((x + a) * W / w), round((y + b) * H / h)]
            if all(_iou(box, other) < 0.69 for other in boxes):
                boxes.append(box)
            if len(boxes) >= 96:
                return boxes
    return boxes


def _siblings(a, b):
    w, h = _size(a)
    u, v = _size(b)
    if max(w / u, u / w, h / v, v / h) > 1.23:
        return False
    x, y = _center(a)
    l, t = _center(b)
    dx, dy = 2 * abs(x - l) / (w + u), 2 * abs(y - t) / (h + v)
    return min(dx, dy) <= 0.20 and 0.90 <= max(dx, dy) <= 2.40


def _components(items, near):
    unseen = set(range(len(items)))
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        result = [start]
        for i in result:
            nearby = [j for j in unseen if near(items[i], items[j])]
            unseen.difference_update(nearby)
            result.extend(nearby)
        yield sorted(result)


def _outline_profile(image, box):
    """Profile the four sides. Highlighting can be lighter, darker or hue shifted."""
    x, y, r, b = box
    H, W = image.shape[:2]
    side = min(r - x, b - y)
    outside = max(2, min(9, round(side * 0.09)))
    inside = max(4, min(26, round(side * 0.13)))
    offsets = np.arange(-outside, inside + 1)
    s = np.linspace(0.3, 0.7, 9)
    xx = np.rint(x + (r - 1 - x) * s).astype(int)
    yy = np.rint(y + (b - 1 - y) * s).astype(int)
    left = np.clip(x + offsets, 0, W - 1)
    right = np.clip(r - 1 - offsets, 0, W - 1)
    top = np.clip(y + offsets, 0, H - 1)
    bottom = np.clip(b - 1 - offsets, 0, H - 1)
    profiles = np.stack(
        [image[yy[:, None], left], image[yy[:, None], right], image[top, xx[:, None]], image[bottom, xx[:, None]]]
    ).mean(axis=1)
    ends = profiles[:, [0, -1], :]
    spike = np.maximum(profiles - ends.max(axis=1, keepdims=True), ends.min(axis=1, keepdims=True) - profiles)
    contrast = spike.max(axis=2)
    peaks = contrast.max(axis=1)
    return float(np.median(peaks)), float(peaks.min()), int(np.ptp(contrast.argmax(axis=1)))


def _distinct_border(image, controls, indexes):
    edges = {i: _outline_profile(image, controls[i]["box"]) for i in indexes}
    first, second = sorted(indexes, key=lambda i: edges[i][0], reverse=True)[:2]
    score, minimum, spread = edges[first]
    if score > 22 and score - edges[second][0] > 13:
        return first
    # A neighbouring surface can brighten one or two sides. Only break a
    # close ranking with four aligned edges on the same unique leader.
    competitor = max(edges[i][1] for i in indexes if i != first)
    if score > edges[second][0] and minimum > 22 and competitor <= 22 and minimum - competitor > 13 and spread <= 2:
        return first
    return None


def _caption_score(box, line, grouped):
    w, h = _size(box)
    u, v = _size(line)
    dx, dy = [abs(a - b) for a, b in zip(_center(box), _center(line))]
    if _intersection(box, line) >= 0.83 * u * v and dx <= 0.34 * w and dy <= 0.27 * h:
        if 1.12 <= h / v <= 6 and w >= 0.95 * u and u * v <= 0.78 * w * h:
            return 0.94 + 0.05 * grouped - 0.25 * (dx / w + dy / h), "inside"
    if grouped:
        # A close external label is useful only when anchored to a repeated shape.
        a = dy - (h + v) * 0.5
        b = dx - (w + u) * 0.5
        if dx < 0.26 * w and -0.2 * v <= a <= min(v, h / 6) and u <= 1.65 * w:
            return 0.88 - 0.32 * abs(a) / v - 0.34 * dx / w, "adjacent"
        if dy < 0.24 * max(v, h) and -0.12 * v <= b <= min(0.75 * v, w / 6) and u <= 3 * w:
            return 0.85 - 0.35 * abs(b) / v - 0.32 * dy / h, "adjacent"
    return 0.0, None


def _target(box, objects, inside):
    ids = []
    for obj in objects:
        x, y = _center(obj["box"])
        if box[0] <= x < box[2] and box[1] <= y < box[3]:
            overlap = _iou(box, obj["box"])
            if overlap >= 0.54 or obj["id"] in inside:
                ids.append((overlap, obj["id"]))
    return max(ids)[1] if ids else None


def _region(box, regions):
    parents = [
        (_area(r), i)
        for i, r in enumerate(regions)
        if _area(r) > 1.12 * _area(box) and _intersection(r, box) >= 0.9 * _area(box)
    ]
    return min(parents)[1] if parents else None


def _adjacent_lines(a, b):
    if a["region"] != b["region"]:
        return False
    l, t, r, v = a["box"]
    x, y, u, z = b["box"]
    h = min(v - t, z - y)
    if max(v - t, z - y) > 1.58 * h:
        return False
    gap = max(t - z, y - v)
    if abs(t + v - y - z) < 0.65 * h:
        return -0.15 * h <= max(l - u, x - r) <= 1.15 * h
    aligned = min(abs(l - x), abs(r - u), abs(l + r - x - u) / 2) <= 0.65 * h
    return aligned and -0.2 * h <= gap <= 0.77 * h


def _paragraphs(lines, regions):
    for line in lines:
        line["region"] = _region(line["box"], regions)
    out = []
    for indices in _components(lines, _adjacent_lines):
        members = sorted((lines[i] for i in indices), key=lambda row: (row["box"][1], row["box"][0]))
        out.append(
            dict(
                text=" ".join(m["text"] for m in members),
                box=_union([m["box"] for m in members]),
                region=members[0]["region"],
                text_ids=[i for m in members for i in m["text_ids"]],
            )
        )
    return out


def _is_region(box, surfaces, labels, area):
    inside = [row["box"] for row in labels if _intersection(row["box"], box) > 0.88 * _area(row["box"])]
    if len(inside) > 1:
        centers = [_center(line)[1] for line in inside]
        if max(centers) - min(centers) > 0.7 * min(_size(line)[1] for line in inside):
            return True
    if _area(box) < 0.055 * area:
        return False
    if _area(box) > 0.28 * area:
        return True
    return not (
        any(_siblings(box, peer) for peer in surfaces)
        or any(_caption_score(box, line, False)[0] > 0.83 for line in inside)
    )


def _inline_fragments(labels, shapes):
    """Merge OCR word fragments only when a shared surface contains the line."""
    for label in labels:
        label["region"] = _region(label["box"], shapes)

    def same_line(a, b):
        if a["region"] is None or a["region"] != b["region"]:
            return False
        h = min(_size(a["box"])[1], _size(b["box"])[1])
        return abs(_center(a["box"])[1] - _center(b["box"])[1]) < 0.32 * h and _adjacent_lines(a, b)

    merged = []
    for group in _components(labels, same_line):
        items = sorted((labels[i] for i in group), key=lambda item: item["box"][0])
        merged.append(
            dict(
                text=" ".join(item["text"] for item in items),
                box=_union([item["box"] for item in items]),
                text_ids=[idx for line in items for idx in line["text_ids"]],
            )
        )
    return merged


def analyze_controls(image, objects):
    """Propose likely controls and reading order using a single BGR frame and visible objects.

    Scores and unique-outline states are relative visual hints, not calibrated
    intent or semantic selection. IDs come only from observed regions; None
    requests fresh grounding. Sibling and region indices are not persistent IDs.
    """
    _validate(image, 0)
    h, w = image.shape[:2]
    objects = list(_objects(objects, w, h))
    labels = _captions(objects)
    surfaces = _surface_boxes(image)
    regions = [box for box in surfaces if _is_region(box, surfaces, labels, h * w)]
    shapes = [box for box in surfaces if box not in regions]
    labels = _inline_fragments(labels, shapes)
    groups = list(_components(shapes, _siblings))
    repeated = {i for group in groups if len(group) > 1 for i in group}
    # Avoid treating small inlaid badges and glyph outlines as separate choices.
    nested = {
        i
        for i, box in enumerate(shapes)
        if any(
            j != i and _area(shapes[j]) > 1.45 * _area(box) and _intersection(box, shapes[j]) > 0.9 * _area(box)
            for j in repeated
        )
    }
    proposals = []
    for i, box in enumerate(shapes):
        if i in nested:
            continue
        for j, line in enumerate(labels):
            score, role = _caption_score(box, line["box"], i in repeated)
            if score:
                proposals.append((score, i, j, role))
    chosen = {}
    used = set()
    for score, i, j, role in sorted(proposals, reverse=True):
        if j in used or i in chosen:
            continue
        chosen[i] = (score, j, role)
        used.add(j)
    controls = []
    sibling_groups = []
    for members in groups:
        indexes = []
        for i in members:
            if i in nested or (i not in chosen and i not in repeated):
                continue
            box = shapes[i]
            score, j, role = chosen.get(i, (0.5, None, "shape"))
            label = labels[j] if j is not None else {}
            text_ids = label.get("text_ids", [])
            target = _target(box, objects, text_ids if role == "inside" else [])
            indexes.append(len(controls))
            controls.append(
                dict(
                    id=target,
                    box=box,
                    text=label.get("text", ""),
                    text_ids=text_ids,
                    score=round(score, 3),
                    caption_source=role,
                    group=None,
                    siblings=[],
                    selected=None,
                    region=_region(box, regions),
                )
            )
        if len(indexes) > 1:
            selected = _distinct_border(image, controls, indexes)
            for i in indexes:
                controls[i]["group"] = len(sibling_groups)
                controls[i]["siblings"] = [j for j in indexes if j != i]
                if selected is not None:
                    controls[i]["selected"] = selected == i
            sibling_groups.append(indexes)
    paragraphs = _paragraphs([line for j, line in enumerate(labels) if j not in used], regions)
    return dict(controls=controls, groups=sibling_groups, regions=regions, paragraphs=paragraphs)
