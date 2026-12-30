"""Frame-local layout evidence for callouts and mixed-content strips.

No recognition, identity transfer or interpretation of arrows/strikes is
performed. All boxes are half-open xyxy in input pixels. Scores describe
geometric support, not semantic confidence.
"""

from __future__ import annotations

import re

import cv2 as cv
import numpy as np

from .symbol_memory import _box, propose_symbols, spanning_stroke
from .visual_change import _validate


def _area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def _inside(a, b):
    """Fraction of a contained in b."""
    return (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        / _area(a)
    )


def _crop(image, box):
    x, y, r, b = box
    return image[y:b, x:r]


def _body(contour, x, y, w, h):
    """Trim narrow connected tails without moving broad rounded sides."""
    region = np.zeros((h, w), np.uint8)
    cv.drawContours(region, [contour], 0, 1, -1, offset=(-x, -y))
    rows = np.flatnonzero(region.sum(axis=1) >= w * 0.45)
    cols = np.flatnonzero(region.sum(axis=0) >= h * 0.45)
    if not len(rows) or not len(cols):
        return x, y, w, h
    l, t, r, b = map(int, (cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))
    if max(l, t, w - r, h - b) < max(3, 0.05 * h):
        return x, y, w, h
    return x + l, y + t, r - l, b - t


def _panes(small, sx, sy):
    gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    flat = cv.inRange(cv.morphologyEx(gray, cv.MORPH_GRADIENT, None), 0, 14)
    edges = cv.Canny(gray, 16, 48)
    found = {}
    for mask in (flat, edges, cv.morphologyEx(edges, cv.MORPH_CLOSE, None)):
        for contour in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, d = cv.boundingRect(contour)
            if not max(10, 0.035 * min(h, w)) <= d < h * 0.4 or a < 0.8 * d:
                continue
            if min(x, y, w - x - a, h - y - d) < 1:
                continue
            fill = cv.contourArea(contour) / (a * d)
            if 0.64 <= fill < 0.94:
                x, y, a, d = _body(contour, x, y, a, d)
                fill = min(1.0, cv.contourArea(contour) / (a * d))
            if fill >= 0.78:
                box = (round(x * sx), round(y * sy), round((x + a) * sx), round((y + d) * sy))
                found[box] = round(fill, 3)
    return sorted(found.items(), key=lambda p: -_area(p[0]))[:64]


def _rim(crop):
    h, w = crop.shape[:2]
    s = max(2, round(0.08 * h))
    strips = (
        crop[s, w // 4 : 3 * w // 4],
        crop[-s - 1, w // 4 : 3 * w // 4],
        crop[h // 4 : 3 * h // 4, s],
        crop[h // 4 : 3 * h // 4, -s - 1],
    )
    pixels = np.concatenate(strips, axis=0)
    color = np.median(pixels, axis=0).astype(np.uint8)
    quality = float(np.mean(np.max(np.abs(pixels.astype(np.int16) - color), axis=1) < 32))
    return color, quality


def _contrast(image, box, color):
    """Measure separation from the surrounding scene, regardless of polarity."""
    x, y, r, b = box
    p = min(max(2, round(0.085 * (b - y))), x, y, image.shape[0] - b, image.shape[1] - r)
    outer = np.concatenate((image[y - p, x:r], image[b + p - 1, x:r], image[y:b, x - p], image[y:b, r + p - 1]))
    return float(np.mean(np.max(np.abs(outer.astype(np.int16) - color), axis=1) > 36))


def _pointers(image, box, color):
    """Look for a short taper just beyond any side, narrowing away from the panel."""
    x, y, r, b = box
    unit = b - y
    margin = round(0.47 * unit)
    patches = (
        image[b : b + margin, x:r],
        image[max(0, y - margin) : y, x:r][::-1],
        image[y:b, r : r + margin].transpose(1, 0, 2),
        image[y:b, max(0, x - margin) : x][:, ::-1].transpose(1, 0, 2),
    )
    lo = tuple(int(i) - 42 for i in color)
    hi = tuple(int(i) + 42 for i in color)
    for side, patch in enumerate(patches):
        if not patch.size:
            continue
        mask = cv.inRange(patch, lo, hi)
        for skip in (0, round(0.055 * unit)):
            if skip >= len(mask):
                continue
            hits = []
            for contour in cv.findContours(mask[skip:], cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
                u, v, w, h = cv.boundingRect(contour)
                v += skip
                if not max(4, 0.06 * unit) <= h <= 0.42 * unit or v > 0.14 * unit or not 0.8 * h <= w <= 4 * h:
                    continue
                if w > 0.9 * unit or u < 1 or u + w >= mask.shape[1]:
                    continue
                counts = np.count_nonzero(mask[v : v + h, u : u + w], axis=1)
                third = max(1, h // 3)
                if counts[:third].mean() < 1.55 * counts[-third:].mean() or not 0.3 < counts.mean() / w < 0.78:
                    continue
                rect = (
                    (x + u, b + v, x + u + w, b + v + h),
                    (x + u, y - v - h, x + u + w, y - v),
                    (r + v, y + u, r + v + h, y + u + w),
                    (x - v - h, y + u, x - v, y + u + w),
                )[side]
                hits.append((rect, side))
            if hits:
                yield from hits
                break


def _subjects(pointer, side, boxes, height):
    axis = 1 if side < 2 else 0
    cross = 1 - axis
    center = (pointer[cross] + pointer[cross + 2]) / 2
    hits = []
    for box in boxes:
        length = box[axis + 2] - box[axis]
        width = box[cross + 2] - box[cross]
        if not 0.38 <= width / length <= 2.6 or length < 0.22 * height:
            continue
        gap = box[axis] - pointer[axis + 2] if side % 2 == 0 else pointer[axis] - box[axis + 2]
        offset = abs((box[cross] + box[cross + 2]) / 2 - center)
        if -0.15 * length <= gap <= min(height * 0.65, length * 0.6) and offset < width * 0.45:
            hits.append(box)
    return [a for a in hits if not any(_area(b) > _area(a) and _inside(a, b) > 0.92 for b in hits)]


def _local_symbols(image, region, radius, *, inline=False):
    """Search just the content strip or the immediate neighborhood of its pointer."""
    x, y, r, b = region
    radius = round(radius)
    x, y = max(0, x - radius), max(0, y - radius)
    crop = image[y : b + radius, x : r + radius]
    if inline and crop.shape[0] > 96:
        scale = 96 / crop.shape[0]
        small = cv.resize(crop, None, fx=scale, fy=scale)
        return [
            (x + round(l / scale), y + round(t / scale), x + round(u / scale), y + round(v / scale))
            for l, t, u, v in propose_symbols(small)
        ]
    return [(x + l, y + t, x + u, y + v) for l, t, u, v in propose_symbols(crop)]


def _fragment(kind, box, score, text="", **extra):
    return dict(kind=kind, box=box, text=text, stroke=None, confidence=round(score, 3), **extra)


def _components(mask, pane):
    x, y = pane[:2]
    for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        a, b, w, h = cv.boundingRect(c)
        yield (x + a, y + b, x + a + w, y + b + h), w, h, cv.contourArea(c) / (w * h)


def _lines(items, rect):
    """Order by lines without interleaving distinct columns in a compound label."""
    remaining = sorted(items, key=lambda item: rect(item)[1])
    while remaining:
        top = rect(remaining[0])
        middle = (top[1] + top[3]) / 2
        count = next((i for i, item in enumerate(remaining) if rect(item)[1] >= middle), len(remaining))
        yield from sorted(remaining[:count], key=lambda item: rect(item)[0])
        remaining = remaining[count:]


def _ordered(fragments, cells):
    groups = {}
    for f in fragments:
        rect = f["box"]
        cell = max((c for c in cells if _inside(rect, c) > 0.9), key=_area, default=rect)
        groups.setdefault(cell, []).append(f)
    result = []
    for i, cell in enumerate(_lines(groups, lambda a: a)):
        # Sort within a cell by line, then by x. Keep trailing graphics beside
        # the entire block rather than inserting them between two text lines.
        ordered = groups[cell]
        end = max((f["box"][2] for f in ordered if f["kind"] not in ("symbol", "tag")), default=None)
        tail = [] if end is None else [f for f in ordered if f["box"][0] >= end]
        ordered = [f for f in ordered if f not in tail]
        result.extend(dict(f, group=i, group_box=cell) for f in _lines(ordered, lambda item: item["box"]))
        result.extend(dict(f, group=i, group_box=cell) for f in sorted(tail, key=lambda item: item["box"][0]))
    return result


def _fragments(image, pane, color, labels, boxes, cells):
    x, y, r, b = pane
    h = b - y
    crop = _crop(image, pane)
    diff = np.max(np.abs(crop.astype(np.int16) - color), axis=2)
    mask = cv.inRange(diff, 48, 255)
    pad = max(2, round(0.085 * h))
    mask[:pad] = mask[-pad:] = 0
    mask[:, :pad] = mask[:, -pad:] = 0
    fragments = []
    ambiguous = False
    for rect, text in labels:
        if _inside(rect, pane) < 0.95:
            continue
        if any(_inside(rect, f["box"]) > 0.5 or _inside(f["box"], rect) > 0.5 for f in fragments):
            ambiguous = True
        kind = "number" if re.fullmatch(r"[+\-−]?\d[\d\s:./,%-]*", text.strip()) else "text"
        fragments.append(_fragment(kind, rect, 1.0, text=text))
    for rect, a, d, fill in _components(mask, pane):
        if fill < 0.835 or not 0.26 * h < d < 0.81 * h or not 0.65 < a / d < 3.5:
            continue
        if any(_inside(f["box"], rect) > 0.5 and _area(f["box"]) > _area(rect) * 0.65 for f in fragments):
            continue
        tone = np.median(_crop(image, rect)[::2, ::2], axis=(0, 1)).astype(int).tolist()
        fragments.append(_fragment("tag", rect, fill, bgr=tone))
    for rect in sorted(boxes, key=_area, reverse=True):
        if _inside(rect, pane) < 0.96 or not 0.2 * h < rect[3] - rect[1] < 0.9 * h:
            continue
        if any(_inside(rect, f["box"]) > 0.6 for f in fragments):
            continue
        fragments.append(_fragment("symbol", rect, 0.8))
    for f in fragments:
        l, t, u, v = f["box"]
        pad = max(1, round(0.03 * h))
        mask[max(0, t - y - pad) : v - y + pad, max(0, l - x - pad) : u - x + pad] = 0
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (max(3, round(0.10 * h)), max(2, round(0.025 * h))))
    ink = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    for rect, a, d, fill in _components(ink, pane):
        if a < h * 0.08 or d < h * 0.10 or fill * a * d < 0.006 * h * h:
            continue
        fragments.append(_fragment("unread", rect, min(0.65, fill)))
    return _ordered(fragments, cells), ambiguous


def observe_clauses(image, objects=(), boxes=None):
    """Read BGR pixels, optional current OCR rows/state and optional compact xyxy boxes.

    Omitting boxes requests a geometric symbol pass. An explicitly empty list
    disables it. A banner carries no inferred subject. Unread fragments, lost
    pointers and competing subject boxes must be resolved outside this module.
    """
    _validate(image, 0)
    h, w = image.shape[:2]
    rows = objects["objects"] if isinstance(objects, dict) else objects
    labels = [(_box(image, o["box"]), o["text"]) for o in rows if o.get("text") and o["text"].strip()]
    scale = min(1, 720 / max(h, w))
    small = cv.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
    sx, sy = w / small.shape[1], h / small.shape[0]
    panes = _panes(small, sx, sy)
    if boxes is not None:
        boxes = list(dict.fromkeys(_box(image, a) for a in boxes))
    clauses = []
    inspected = []
    for pane, fill in panes:
        if any(_inside(pane, c["box"]) > 0.85 for c in clauses):
            continue
        if any(_inside(pane, p) > 0.95 and _inside(p, pane) > 0.82 for p in inspected):
            continue
        x, y, r, b = pane
        color, quality = _rim(_crop(image, pane))
        if quality < 0.85 or _contrast(image, pane, color) < 0.80:
            continue
        pointers = list(_pointers(image, pane, color))
        if not pointers and (r - x) / (b - y) < 2.2:
            continue
        inspected.append(pane)
        cells = [
            p
            for p, _ in panes
            if p[3] - p[1] >= 0.4 * (b - y) and _area(p) < _area(pane) * 0.76 and _inside(p, pane) > 0.98
        ]
        embedded = _local_symbols(image, pane, 0.4 * (b - y), inline=True) if boxes is None else boxes
        pieces, ambiguous = _fragments(image, pane, color, labels, embedded, cells)
        pointer, subject = None, None
        missing = []
        if pointers:
            if len(pointers) > 1:
                ambiguous = True
            else:
                pointer, side = pointers[0]
                candidates = _local_symbols(image, pointer, 2.3 * (b - y)) if boxes is None else boxes
                hits = _subjects(pointer, side, candidates, b - y)
                if len(hits) == 1:
                    subject = hits[0]
                elif hits:
                    ambiguous = True
                else:
                    missing.append("subject")
        elif not (
            len(pieces) >= 2
            and any(p["kind"] in ("tag", "symbol") for p in pieces)
            and any(p["kind"] in ("number", "text", "unread") for p in pieces)
        ):
            continue
        if not pieces and subject is None:
            continue
        if not pieces:
            missing.append("fragments")
        if any(p["kind"] == "unread" for p in pieces):
            missing.append("ocr")
        lines = {}
        for p in pieces:
            l, t, u, v = p["box"]
            if p["kind"] in ("text", "number") or (p["kind"] == "unread" and u - l > v - t):
                hit = spanning_stroke(image, p["box"])
                if hit:
                    p["stroke"] = dict(hit, scope="fragment")
                # A line spanning a compound label may miss a tightly cropped
                # word. Describe its scope explicitly; never infer negation.
                group = p["group_box"]
                if not p["stroke"] and group != p["box"]:
                    if group not in lines:
                        hit = spanning_stroke(image, group)
                        lines[group] = dict(hit, scope="group") if hit else None
                    p["stroke"] = lines[group]
        clauses.append(
            dict(
                kind="bubble" if pointers else "banner",
                box=pane,
                pointer=pointer,
                subject=subject,
                fragments=pieces,
                confidence=round(min(fill, quality), 3),
                missing=missing,
                ambiguous=ambiguous,
            )
        )
    status = "missing" if not clauses else "ambiguous" if any(c["ambiguous"] for c in clauses) else "observed"
    return dict(status=status, clauses=clauses)
