"""Locate axis-aligned ruled tables and report current visual cell evidence.

An empty, labeled slot is a possible entry location. Pixels cannot establish
editability, focus or permission. Row and column indices are local to one frame.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .controls import _area, _center, _intersection, _iou, _objects, _target
from .visual_change import _validate


def _bands(mask, coverage=0.56):
    """Collapse the two contrasts of a separator into one band."""
    support = np.count_nonzero(mask, axis=1)
    ids = np.flatnonzero(support >= coverage * mask.shape[1])
    if not ids.size:
        return []
    groups = np.split(ids, np.flatnonzero(np.diff(ids) > 3) + 1)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups]


def _mid(band):
    return (band[0] + band[1] - 1) // 2


def _ruled(lines, bands, across):
    # A global projection alone would silently invent missing parts of merged cells.
    spans = [(a[1], b[0]) for a, b in zip(across, across[1:])]
    if min(b - a for a, b in spans) < 5:
        return False
    for a, b in bands:
        profile = np.any(lines[a:b], axis=0)
        if any(np.count_nonzero(profile[l:r]) < 0.76 * (r - l) for l, r in spans):
            return False
    return True


def _segments(gradient, length):
    # Repair tiny compression gaps before suppressing strokes shorter than a cell.
    closed = cv.morphologyEx(gradient, cv.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    lines = cv.morphologyEx(closed, cv.MORPH_OPEN, np.ones((1, length), np.uint8))
    # Connect contrasts on either side of a thick rule without expanding it.
    return cv.morphologyEx(lines, cv.MORPH_CLOSE, np.ones((5, 1), np.uint8))


def _regular_run(bands):
    """Longest sequence of *observed* separators with consistent pitch."""
    pitches = np.diff([_mid(b) for b in bands])
    best = (0, 0)
    for start, pitch in enumerate(pitches):
        if pitch < 10:
            continue
        end = start
        while end < len(pitches) and abs(pitches[end] - pitch) <= 0.14 * pitch:
            end += 1
        if end - start > best[1] - best[0]:
            best = start, end
    return best


def _partial(horizontal, vertical):
    """Recover partial rulings across styled cells from independent line runs.

    Row separators must visibly recur at a common pitch and every column must
    have its own long stroke. No missing separator is interpolated.
    """
    h, w = horizontal.shape
    length = max(16, round(min(h, w) * 0.07))
    kernel = np.ones((1, length), np.uint8)
    horizontal = cv.morphologyEx(horizontal, cv.MORPH_OPEN, kernel)
    vertical = cv.morphologyEx(vertical.T, cv.MORPH_OPEN, kernel)
    segments = cv.findContours(horizontal, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if len(segments) > 4096:
        return
    spans = [
        (x, x + a, y, y + b)
        for x, y, a, b in map(cv.boundingRect, segments)
        if a > 0.17 * w and b < 0.03 * h and a > 5 * b
    ]
    if len(spans) > 100:
        return
    used = set()
    found = []
    for left, right, _, _ in spans:
        tolerance = 0.025 * (right - left)
        aligned = [s for s in spans if abs(s[0] - left) < tolerance and abs(s[1] - right) < tolerance]
        if len(aligned) < 3 or tuple(aligned) in used:
            continue
        used.add(tuple(aligned))
        x0, x1, _, _ = np.median(aligned, axis=0).astype(int).tolist()
        t, b = min(s[2] for s in aligned), max(s[3] for s in aligned)
        ys = [(a + t, d + t) for a, d in _bands(horizontal[t:b, x0:x1], 0.18)]
        if len(ys) > 80:
            continue
        first, last = _regular_run(ys)
        if last - first < 3:
            continue
        t, b = ys[first][0], ys[last][1]
        inner = [
            (a + x0, d + x0) for a, d in _bands(vertical[x0:x1, t:b], 0.27) if a > tolerance and d < x1 - x0 - tolerance
        ]
        if len(inner) < 2:
            continue
        xs = [(x0, x0 + 1), *inner, (x1 - 1, x1)]
        # A single broken cell cannot, on its own, justify extending an edge.
        partial_row = any(np.mean(np.any(horizontal[a:d, x0:x1], axis=0)) < 0.74 for a, d in ys[first : last + 1])
        partial_col = any(np.mean(np.any(vertical[a:d, t:b], axis=0)) < 0.74 for a, d in inner)
        if not partial_row or not partial_col:
            continue
        if first:
            # A neighboring narrow index band needs aligned perpendicular rulings.
            u, v = ys[first - 1][1], ys[first][0]
            continuing = sum(np.mean(np.any(vertical[l:r, u:v], axis=0)) > 0.45 for l, r in inner) if v > u else 0
            if continuing >= 0.3 * len(inner):
                first -= 1
        ys = ys[first : last + 1]
        if (len(xs) - 1) * (len(ys) - 1) > 512 or any(
            b[0] - a[1] < 5 for bands in (xs, ys) for a, b in zip(bands, bands[1:])
        ):
            continue
        box = [xs[0][0], ys[0][0], xs[-1][1], ys[-1][1]]
        if any(_iou(box, b) > 0.8 for b in found):
            continue
        found.append(box)
        yield xs, ys
        if len(found) >= 8:
            return


def _lattices(image):
    h, w = image.shape[:2]
    radius = max(10, round(min(h, w) / 35))

    # Measure contrast normal to a line and its support along the line.
    def change(kernel):
        diff = cv.morphologyEx(image, cv.MORPH_GRADIENT, kernel)
        return cv.bitwise_not(cv.inRange(diff, (0, 0, 0), (12, 12, 12)))

    gy = change(np.ones((3, 1), np.uint8))
    gx = change(np.ones((1, 3), np.uint8))
    horizontal = _segments(gy, radius)
    vertical = _segments(gx.T, radius).T
    edges = cv.bitwise_or(gx, gy)
    n, labels, stats, _ = cv.connectedComponentsWithStats(cv.bitwise_or(horizontal, vertical), 8)
    if n > 4096:
        return
    found = 0
    for i in sorted(range(1, n), key=lambda j: -int(stats[j, 4])):
        l, t, a, b, _ = map(int, stats[i])
        if min(a, b) < 18 or a * b < 0.006 * w * h:
            continue
        sl = np.s_[t : t + b, l : l + a]
        mask = labels[sl] == i
        rows = mask & (horizontal[sl] > 0)
        cols = (mask & (vertical[sl] > 0)).T
        xs, ys = _bands(cols), _bands(rows)
        count = (len(xs) - 1) * (len(ys) - 1)
        if min(len(xs), len(ys)) < 3 or count > 512:
            continue
        if not _ruled(rows, ys, xs) or not _ruled(cols, xs, ys):
            continue
        yield [(x + l, y + l) for x, y in xs], [(x + t, y + t) for x, y in ys], edges, False
        found += 1
        if found >= 8:
            break
    if not found:
        for xs, ys in _partial(horizontal, vertical):
            yield xs, ys, edges, True


def _read(rect, objects):
    """Keep OCR fragments inside one cell. A boundary-crossing label is uncertain."""
    parts = []
    ids = []
    uncertain = False
    for obj in objects:
        text = " ".join((obj.get("text") or "").split())
        if not text:
            continue
        box = obj["box"]
        fraction = _intersection(rect, box) / _area(box)
        # OCR padding can straddle a rule. Substantial cross-cell spans remain
        # uncertain, but a small spill must not invalidate both neighbors.
        if fraction < 0.22:
            continue
        if fraction < 0.78:
            uncertain = True
            continue
        ids.append(obj["id"])
        same = next((other for other in parts if _iou(box, other[0]) > 0.5), None)
        if same:
            uncertain |= text.casefold() != same[1].casefold()
        else:
            parts.append((box, text))
    parts.sort(key=lambda item: (_center(item[0])[1], item[0][0]))
    return "" if uncertain else " ".join(s for _, s in parts), ids, uncertain


def _headers(occupied, background):
    """Score either exposed margin by contrast with the rest of its columns."""
    candidates = []
    for i in (0, len(occupied) - 1):
        other = np.arange(len(occupied)) != i
        density = occupied[i].mean()
        rest = occupied[other].mean()
        reference = np.median(background[other], axis=0)
        distinct = (np.max(np.abs(reference - background[i]), axis=-1) > 15).mean()
        if density >= 0.48 and (distinct >= 0.58 or density - rest > 0.4):
            candidates.append((density + 0.55 * distinct - rest * 0.5, i))
    candidates.sort(reverse=True)
    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.24:
        return [], True
    return [candidates[0][1]] if candidates else [], False


def _layers(occupied, backgrounds, hr, hc):
    """Look inside a pair of index margins for a separately styled labeled block."""
    if not hr or not hc:
        return
    rows, cols = occupied.shape
    ri = list(range(rows)) if hr[0] == 0 else list(reversed(range(rows)))
    ci = list(range(cols)) if hc[0] == 0 else list(reversed(range(cols)))
    ri, ci = ri[1:], ci[1:]
    while len(ri) > 1 and len(ci) > 1:
        i, j = ri[0], ci[0]
        if not occupied[i, j]:
            return
        active_rows = []
        for k in ri[1:]:
            if not occupied[k, j]:
                break
            active_rows.append(k)
        active_cols = []
        for k in ci[1:]:
            if not occupied[i, k]:
                break
            active_cols.append(k)
        if not active_rows or not active_cols:
            return
        body = backgrounds[np.ix_(active_rows, active_cols)]
        heading = backgrounds[i, active_cols] - np.median(body, axis=0)
        names = backgrounds[active_rows, j] - np.median(body, axis=1)
        if np.mean(np.max(np.abs(heading), axis=1) > 15) < 0.6 or np.mean(np.max(np.abs(names), axis=1) > 12) < 0.5:
            return
        hr.append(i)
        hc.append(j)
        ri, ci = active_rows, active_cols


def _describe(image, objects, xs, ys, edges, scale, partial, index=None):
    x_edges = [round(_mid(b) * scale[0]) for b in xs]
    y_edges = [round(_mid(b) * scale[1]) for b in ys]
    rows, cols = len(ys) - 1, len(xs) - 1
    cells = []
    occupied = np.zeros((rows, cols), bool)
    samples = np.empty((rows, cols, 9, 9, 3), np.uint8)
    for i in range(rows):
        for j in range(cols):
            rect = [x_edges[j], y_edges[i], x_edges[j + 1], y_edges[i + 1]]
            text, ids, uncertain = _read(rect, objects)
            # Compression ringing around the ruling should not count as handwriting.
            l, t, r, b = xs[j][1], ys[i][1], xs[j + 1][0], ys[i + 1][0]
            inset = max(1, round(0.08 * min(b - t, r - l)))
            l, t, r, b = l + inset, t + inset, r - inset, b - inset
            roi = image[t:b, l:r]
            samples[i, j] = cv.resize(roi, (9, 9), interpolation=cv.INTER_NEAREST)
            hits = cv.countNonZero(edges[t:b, l:r])
            ink = hits >= max(4, 0.004 * (r - l) * (b - t))
            occupied[i, j] = bool(text or ink)
            cells.append(
                dict(
                    row=i,
                    col=j,
                    box=rect,
                    center=[int(v) for v in _center(rect)],
                    id=_target(rect, objects, []),
                    text=text,
                    text_ids=ids,
                    ink=ink,
                    ambiguous=uncertain,
                )
            )
    backgrounds = np.median(samples, axis=(2, 3))
    hr, ar = _headers(occupied, backgrounds)
    hc, ac = _headers(occupied.T, backgrounds.swapaxes(0, 1))
    if index is not None:
        hr, hc, ar, ac = [0], [index], False, False
    ambiguous = ar or ac
    if not ambiguous:
        _layers(occupied, backgrounds, hr, hc)
    body_rows = [i for i in range(rows) if i not in hr and all(occupied[i, j] for j in hc)]
    body_cols = [j for j in range(cols) if j not in hc and all(occupied[i, j] for i in hr)]
    body = None
    if not ambiguous and (hr or hc) and body_rows and body_cols:
        body = [x_edges[body_cols[0]], y_edges[body_rows[0]], x_edges[body_cols[-1] + 1], y_edges[body_rows[-1] + 1]]
    for cell in cells:
        i, j = cell["row"], cell["col"]
        row = i in hr
        column = j in hc
        row_labels = [cells[i * cols + k] for k in hc] if not (column or row) else []
        col_labels = [cells[k * cols + j] for k in hr] if not (column or row) else []
        anchors = row_labels + col_labels
        labeled = bool(anchors) and all(not c["ambiguous"] and (c["ink"] or c["text"]) for c in anchors)
        if row or column:
            role = "corner" if row and column else "column_header" if row else "row_header"
        elif ambiguous or cell["ambiguous"]:
            role = "unknown"
        elif occupied[i, j]:
            role = "occupied"
        else:
            role = "entry" if labeled else "unknown"
        cell.update(
            header=row or column,
            role=role,
            entry=role == "entry",
            row_label=row_labels[-1]["text"] if row_labels else "",
            column_label=col_labels[-1]["text"] if col_labels else "",
            row_labels=[c["text"] for c in row_labels],
            column_labels=[c["text"] for c in col_labels],
            relative=[
                (cell["center"][k] - edges[0]) / (edges[-1] - edges[0]) for k, edges in enumerate((x_edges, y_edges))
            ],
        )
    reason = "ambiguous_headers" if ambiguous else "observed" if hr or hc else "unclassified"
    return dict(
        box=[x_edges[0], y_edges[0], x_edges[-1], y_edges[-1]],
        body_box=body,
        partial=partial,
        reason=reason,
        ambiguous=ambiguous,
        rows=rows,
        cols=cols,
        x_edges=x_edges,
        y_edges=y_edges,
        header_rows=hr,
        header_cols=hc,
        cells=cells,
    )


def _strip_bands(strip):
    gradient = cv.morphologyEx(strip, cv.MORPH_GRADIENT, np.ones((1, 3), np.uint8))
    ids = np.flatnonzero((gradient.max(axis=2) >= 8).mean(axis=0) > 0.60)
    return [(int(k[0]), int(k[-1]) + 1) for k in np.split(ids, np.flatnonzero(np.diff(ids) > 2) + 1) if len(k)]


def _index_rules(strip, centers):
    """Require visible ruling across the index strip between adjacent OCR centers."""
    lines = _strip_bands(strip)
    if not lines:
        return []

    def near(pos, gap):
        k = min(lines, key=lambda b: abs(_mid(b) - pos))
        return k if abs(_mid(k) - pos) < gap * 0.31 else None

    between = [near((x + y) / 2, y - x) for x, y in zip(centers, centers[1:])]
    if not all(between):
        return []
    lo = near(2 * centers[0] - _mid(between[0]), centers[1] - centers[0])
    # An exterior stripe visibly cutting through the final item is not a
    # complete cell. Accept only a ruler symmetric about the item's center.
    hi = near(2 * centers[-1] - _mid(between[-1]), 0.52 * (centers[-1] - centers[-2]))
    if not lo:
        return []
    return [lo, *between] + ([hi] if hi else [])


def _index_rows(image, labels, xs, index, top, first):
    """Read the actual row separators, rather than estimating pitch from OCR.

    Each row needs an index mark and a current text label. A label from an
    adjacent field may support a missing transcript, never a missing ruler.
    """
    left, right = _mid(xs[index]), _mid(xs[index + 1])
    pad = max(2, round(0.10 * (right - left)))
    if left + pad >= right - pad:
        return []
    strip = image[:, left + pad : right - pad]
    lines = _strip_bands(strip.transpose(1, 0, 2))
    start = next((i for i, b in enumerate(lines) if _mid(b) > top), 0)
    if not start or start + 1 >= len(lines):
        return []
    ys = lines[start - 1 : start + 1]
    if not ys[0][1] <= top < ys[1][0] or not ys[1][1] <= first < lines[start + 1][0]:
        return []
    pitch = _mid(lines[start + 1]) - _mid(ys[1])
    if pitch < 10:
        return []
    for band in lines[start + 1 :]:
        prev = ys[-1]
        if abs(_mid(band) - _mid(prev) - pitch) > 0.14 * pitch:
            break
        center = (_mid(prev) + _mid(band)) / 2
        if not any(xs[0][1] < x < xs[-1][0] and abs(y - center) < 0.26 * pitch for x, y, _ in labels):
            break
        # Exclude the ruling itself when verifying a visible index glyph.
        inset = max(1, round(0.08 * pitch))
        patch = strip[prev[1] + inset : band[0] - inset]
        if not patch.size:
            break
        background = np.median(patch, axis=(0, 1))
        mark = np.any(np.abs(patch - background) > 12, axis=2)
        if np.count_nonzero(mark) < max(4, 0.004 * mark.size):
            break
        ys.append(band)
    return ys


def _recover_column(strip, centers, row):
    """An unread index glyph may resemble a rule. Verify the enclosing cell.

    Require a label in the next row, a visible central mark at the top and
    two measured separators. This supplies geometry only, never an address.
    """
    pitch = float(np.median(np.diff(centers)))
    missing = []
    for left, right in zip(centers, centers[1:]):
        if not 1.45 * pitch < right - left < 2.7 * pitch:
            continue
        possible = [x for x, _, _ in row if min(x - left, right - x) > 0.55 * pitch]
        if len(possible) != 1:
            continue
        x = possible[0]
        edges = _strip_bands(strip)
        rulers = []
        for lo, hi in ((left, x), (x, right)):
            choices = [
                e for e in edges if abs(_mid(e) - (lo + hi) / 2) < 0.18 * (hi - lo) and e[1] - e[0] < 0.11 * (hi - lo)
            ]
            if len(choices) == 1:
                rulers.append(choices[0])
        if len(rulers) != 2:
            continue
        l, r = rulers[0][1], rulers[1][0]
        if not l < x < r or abs(x - (l + r) / 2) > 0.12 * (r - l):
            continue
        crop = strip[:, l:r]
        level = np.median(crop, axis=(0, 1))
        ink = np.any(np.abs(crop - level) > 16, axis=2)
        _, xx = np.nonzero(ink)
        if len(xx) < max(5, 0.005 * ink.size) or len(xx) > ink.size * 0.4:
            continue
        if abs(np.median(xx) + l - x) > 0.17 * (r - l) or np.ptp(xx) < 2:
            continue
        # A uniform straight separator passing through a caption is not an index glyph.
        if np.mean(ink[:, int(xx.min()) : int(xx.max() + 1)]) > 0.88:
            continue
        missing.append(x)
    return sorted([*centers, *missing])


def _indexed(image, objects):
    """Sparse interior separators can still be measured on both index margins."""
    labels = [(*_center(o["box"]), o["box"][3] - o["box"][1]) for o in objects if o.get("text")]
    lines = []
    for x, y, h in sorted(labels, key=lambda p: p[1]):
        if not lines or y - lines[-1][0][1] > 0.4 * min(h, lines[-1][0][2]):
            lines.append([])
        lines[-1].append((x, y, h))
    candidates = []
    for top, row in zip(lines, lines[1:]):
        if len(top) < 3 or len(row) < 3:
            continue
        centers = sorted(set(p[0] for p in top))
        if len(centers) < 3 or min(np.diff(centers)) < max(p[2] for p in top):
            continue
        if sum(any(abs(x - c) < h * 0.5 for x, y, h in row) for c in centers) < 0.58 * len(centers):
            continue
        for x, y, h in row:
            if not (x < centers[0] - h or x > centers[-1] + h):
                continue
            if min(abs(x - c) for c in centers) > 1.55 * np.median(np.diff(centers)):
                continue
            vertical = {round(b) for a, b, _ in labels if abs(x - a) < 0.42 * h and b >= y}
            if len(vertical) < 3:
                continue
            candidates.append((top, centers, x, y, row))
    if len(candidates) > 12:
        return None
    result = None
    for top, centers, x, first, row in candidates:
        y = int(np.median([p[1] for p in top]))
        a = max(3, int(min(p[2] for p in top) * 0.30))
        if y < a:
            continue
        strip = image[y - a : y + a]
        columns = sorted([x, *_recover_column(strip, centers, row)])
        xs = _index_rules(strip, columns)
        index = columns.index(x)
        if len(xs) < 4 or index not in (0, len(xs) - 2):
            continue
        ys = _index_rows(image, labels, xs, index, y, first)
        if len(ys) < 5 or len(xs) * len(ys) > 512:
            continue
        if any(v[0] - u[1] < 5 for bands in (xs, ys) for u, v in zip(bands, bands[1:])):
            continue
        if result is not None and result != (xs, ys, index):
            return None
        result = xs, ys, index
    return result


def _separate_panel(local, indexed, *, merged=False):
    """Exclude a neighboring panel only beyond an empty, narrow gutter.

    Both outside boundaries and multiple internal rulings must be visible
    in the fragment, and both a margin and a header on each indexed axis.
    """
    edges, wider = indexed["x_edges"], local["x_edges"]
    if (
        (local["reason"] != "unclassified" and not (merged and local["reason"] == "ambiguous_headers"))
        or not local["partial"]
        or not indexed["body_box"]
        or min(len(indexed[k]) for k in ("header_cols", "header_rows")) < 2
    ):
        return wider
    ends = [[i for i, x in enumerate(wider) if abs(x - edge) <= 3] for edge in (edges[0], edges[-1])]
    if any(len(row) != 1 for row in ends):
        return wider
    left, right = ends[0][0], ends[1][0]
    if right - left < 3:
        return wider
    pitch = float(np.median(np.diff(edges)))
    lo, hi = 0, len(wider)
    for col in (left - 1, right):
        if not 0 <= col < len(wider) - 1 or wider[col + 1] - wider[col] >= 0.22 * pitch:
            continue
        if any(c["text"] or c["ambiguous"] or c["ink"] for c in local["cells"] if c["col"] == col):
            continue
        if col == right:
            hi = right + 1
        else:
            lo = left
    return wider[lo:hi]


def _refines(local, indexed, *, merged=False):
    """Every ruling on the same panel must agree, except an unlabeled terminal sliver."""
    for axis in ("x_edges", "y_edges"):
        old, new = local[axis], indexed[axis]
        offset = 0
        if axis == "x_edges":
            old = _separate_panel(local, indexed, merged=merged)
            if merged and local["reason"] == "ambiguous_headers" and len(old) == len(local[axis]):
                return False
            offset = local[axis].index(old[0])
        pitch = np.median(np.diff(new))
        tolerance = max(3, 0.08 * pitch)
        matches = []
        for i, pos in enumerate(old):
            near = [k for k, v in enumerate(new) if abs(pos - v) <= tolerance]
            if len(near) == 1:
                matches.append(near[0])
                continue
            if axis != "x_edges" or i not in (0, len(old) - 1):
                return False
            # A clipped last column may end at the viewport, without an
            # exterior separator on the index. Never drop a labeled column.
            col = offset + (0 if not i else i - 1)
            adjacent = new[1] - new[0] if not i else new[-1] - new[-2]
            bound = max(pitch, min(1.25 * pitch, adjacent)) if len(old) < len(local[axis]) else pitch
            if not 0 < (new[0] - pos if not i else pos - new[-1]) < 0.5 * bound:
                return False
            if any(c["text"] or c["ambiguous"] for c in local["cells"] if c["col"] == col):
                return False
        if len(matches) < 3 or len(set(matches)) != len(matches):
            return False
    return True


def _same_crop(local, outer, indexed):
    """A second ruling pass may clip only the exposed row index and trailing rows."""
    if (
        local["reason"] != "observed" or outer["reason"] != "observed"
        or local["header_cols"] or len(outer["header_cols"]) != 1
        or len(local["header_rows"]) != 1 or len(outer["header_rows"]) != 1
        or local["cols"] + 1 != outer["cols"]
        or outer["header_cols"][0] not in (0, outer["cols"] - 1)
        or any(cell["ambiguous"] for cell in outer["cells"])
    ):
        return False
    col = int(outer["header_cols"][0] == 0)
    row = outer["header_rows"][0] - local["header_rows"][0]
    if not 0 <= row <= outer["rows"] - local["rows"]:
        return False
    if any(abs(a - b) > 3 for a, b in zip(local["y_edges"], outer["y_edges"][row:])):
        return False
    for i, (a, b) in enumerate(zip(local["x_edges"], outer["x_edges"][col:])):
        if abs(a - b) <= 3:
            continue
        # The clipped far edge may end earlier within the same unlabeled
        # sliver. Both slivers must still pass _refines independently.
        if i == 0 and not col and b < a < indexed["x_edges"][0]:
            continue
        if i == local["cols"] and col and indexed["x_edges"][-1] < a < b:
            continue
        return False
    for cell in local["cells"]:
        other = outer["cells"][(row + cell["row"]) * outer["cols"] + col + cell["col"]]
        if cell["ambiguous"] or any(cell[k] != other[k] for k in ("header", "ink", "text", "text_ids")):
            return False
    return True


def _merged_band(local, indexed, *, cover=None):
    """Prove a single merged body band from independent readings on both axes.

    A tall edge interval alone may be a real header. Each proposed row must
    have separate ink and OCR in a label column and in a body column. Those
    readings must account for the same IDs in the local undivided cells.
    """
    ys = indexed["y_edges"]
    tolerance = max(3, 0.08 * np.median(np.diff(ys)))
    positions = []
    for y in local["y_edges"]:
        near = [i for i, edge in enumerate(ys) if abs(y - edge) <= tolerance]
        if len(near) != 1:
            return None
        positions.append(near[0])
    gaps = [i for i, step in enumerate(np.diff(positions)) if step != 1]
    if len(gaps) != 1 or (local["header_rows"] and local["header_rows"] != gaps):
        return None
    row = gaps[0]
    first, end = positions[row : row + 2]
    _, top, _, bottom = indexed["body_box"]
    if end <= first + 1 or not top <= ys[first] < ys[end] <= bottom:
        return None
    if (
        local["reason"] == "observed" and len(local["header_cols"]) != 1
        and (cover is None or not _same_crop(local, cover, indexed))
    ):
        return None
    prior = [cell for cell in local["cells"] if cell["row"] == row]
    labels, values = set(), set()
    left, _, right, _ = indexed["body_box"]
    for j in range(indexed["cols"]):
        parts = [indexed["cells"][i * indexed["cols"] + j] for i in range(first, end)]
        if not all(c["ink"] and c["text"] and len(c["text_ids"]) == 1 for c in parts):
            continue
        ids = {c["text_ids"][0] for c in parts}
        if len(ids) != len(parts):
            return None
        same = [c for c in prior if c["ink"] and not c["ambiguous"] and set(c["text_ids"]) == ids]
        if len(same) != 1:
            continue
        if j in indexed["header_cols"]:
            labels.add(same[0]["col"])
        elif left <= parts[0]["box"][0] and parts[0]["box"][2] <= right:
            values.add(same[0]["col"])
    if not labels or not values or labels & values or not set(local["header_cols"]) <= labels:
        return None
    return first, end


def measure_grid(image):
    """Measure separators concurrently with reading objects from this same frame."""
    _validate(image, 0)
    h, w = image.shape[:2]
    scale = min(1.0, 880 / max(h, w))
    view = image
    if scale < 1:
        view = cv.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA)
    return image, view, list(_lattices(view))


def analyze_table(image, state, *, measurement=None, _conflicts=None):
    """Read same-frame BGR pixels and SemanticStream objects, without OCR inference.

    Cells are zero-based in row-major order. Coordinates are screen pixels,
    except relative centers normalized within the grid. Separator centerlines
    are shared by adjacent rectangles. Header indices and label lists run
    outside-in. The singular labels report only the innermost text, possibly
    empty. body_box encloses the labeled body, including occupied cells.

    partial means some rulings continue from other visible parts of the table.
    An entry requires a visually blank cell and unambiguous label anchors.
    An empty transcription alone cannot establish vacancy. Always recheck the
    current frame, identity and interaction authority before using a center.
    """
    _validate(image, 0)
    h, w = image.shape[:2]
    source = {key: state.get(key) for key in ("stream", "epoch", "seq", "ms", "expires_ms")}
    empty = dict(
        box=None,
        body_box=None,
        partial=False,
        reason="no_grid",
        ambiguous=False,
        source=source,
        rows=0,
        cols=0,
        x_edges=[],
        y_edges=[],
        header_rows=[],
        header_cols=[],
        cells=[],
    )
    if state.get("width", w) != w or state.get("height", h) != h:
        return dict(empty, reason="size_mismatch")
    objects = list(_objects(state.get("objects", []), w, h))
    original, view, lattices = measure_grid(image) if measurement is None else measurement
    if original is not image:
        return dict(empty, reason="different_frame")
    ratios = w / view.shape[1], h / view.shape[0]
    tables = [_describe(view, objects, xs, ys, edges, ratios, partial) for xs, ys, edges, partial in lattices]
    fragments = all(t["partial"] and t["reason"] == "unclassified" for t in tables)
    mixed = len(tables) > 1 and all(t["partial"] for t in tables) and any(t["reason"] == "observed" for t in tables)
    if fragments or mixed or (len(tables) == 1 and tables[0]["partial"]):
        indexed = _indexed(image, objects)
        if indexed:
            xs, ys, index = indexed

            def low(bands, k):
                return [(round(a / k), round(b / k)) for a, b in bands]

            xs, ys = low(xs, ratios[0]), low(ys, ratios[1])
            more_rows = all(len(ys) > len(table["y_edges"]) for table in tables)
            if more_rows and all(v[0] - u[1] >= 5 for bands in (xs, ys) for u, v in zip(bands, bands[1:])):
                edges = cv.bitwise_not(
                    cv.inRange(cv.morphologyEx(view, cv.MORPH_GRADIENT, None), (0, 0, 0), (12, 12, 12))
                )
                candidate = _describe(view, objects, xs, ys, edges, ratios, True, index)
                if len(tables) > 1 and (
                    not candidate["body_box"] or min(len(candidate[k]) for k in ("header_cols", "header_rows")) < 2
                ):
                    return dict(empty, ambiguous=True, reason="competing_grids")
                if mixed:
                    bands = [_merged_band(table, candidate) for table in tables]
                    if len(tables) == 2 and bands.count(None) == 1:
                        # Only a fully proven peer may corroborate a clipped
                        # duplicate. The crop must itself prove the same split.
                        i = bands.index(None)
                        bands[i] = _merged_band(tables[i], candidate, cover=tables[1 - i])
                    if None in bands or len(set(bands)) != 1 or any(c["ambiguous"] for c in candidate["cells"]):
                        # Ephemeral same-call geometry only. The public grid remains rejected.
                        if _conflicts is not None and len(tables)==2 and bands.count(None)==1:
                            _conflicts.append((image,state,measurement,dict(candidate, source=source),tuple(tables)))
                        return dict(empty, ambiguous=True, reason="competing_grids")
                if any(not _refines(table, candidate, merged=mixed) for table in tables):
                    return dict(empty, ambiguous=True, reason="competing_grids")
                tables = [candidate]
        # An unresolved overlapping header conflict must not fall through to
        # area ranking and turn a composite reading into a new label.
        if mixed and len(tables) > 1 and any(
            t["reason"] == "observed"
            and any(c["header"] and len(c["text_ids"]) > 1 for c in t["cells"])
            and any(other["ambiguous"] and _intersection(t["box"], other["box"]) for other in tables)
            for t in tables
        ):
            return dict(empty, ambiguous=True, reason="competing_grids")
    if not tables:
        return empty

    def score(table):
        return _area(table["box"]) * (1 if table["reason"] == "observed" else 0.4)

    tables.sort(key=score, reverse=True)
    if len(tables) > 1 and score(tables[1]) > 0.78 * score(tables[0]):
        return dict(empty, ambiguous=True, reason="competing_grids")
    return dict(tables[0], source=source)
