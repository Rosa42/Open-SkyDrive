"""Interpret one observed visual clause, with no action or entity vocabulary.

Returned coordinates are observations in this frame. The caller must resolve
their identities and validate proposed clock values against the visible axis.
An unread glyph never licenses an operation from its bounding box alone.
"""

from __future__ import annotations

import re
import unicodedata

import cv2 as cv
import numpy as np

from freefall.perception.symbol_memory import spanning_stroke
from freefall.perception.visual_clauses import observe_clauses

if __package__:
    from . import slot_fragments
else:
    import slot_fragments


_TIME = re.compile(r"([01]?[0-9]|2[0-3])\s*([:.])\s*([0-5][0-9])")
_ORDER = re.compile(r"(?:(?:exactly )?([1-9][0-9]*) (?:[a-z]+(?:\(s\))? )?)?(before|after)")
_UPDATE = re.compile(r"(?:change|move|switch|update|reassign)")
_CLOSE = re.compile(r"(?:closed|blocked|unavailable)")


def _text(piece):
    return " ".join(unicodedata.normalize("NFKC", piece.get("text", "")).casefold().split())


def _near(a, b):
    """Allow two adjacent runs or parts of a compound label."""
    x, y, r, d = a["box"]
    l, t, u, v = b["box"]
    scale = max(d - y, v - t)
    return max(l - r, x - u, t - d, y - v) <= 2.5 * scale


def _same_cell(a, b):
    return a.get("group") is not None and a["group"] == b.get("group")


def _group_bounds(image, piece):
    if image is None or piece.get("group") is None or not piece.get("group_box"):
        return None
    x, y, r, b = piece["box"]
    l, t, u, v = piece["group_box"]
    if 0 <= l <= x < r <= u <= image.shape[1] and 0 <= t <= y < b <= v <= image.shape[0]:
        return l, t, u, v
    return None


def _clock(image, piece, number, stroke, *, bounded=False):
    """Verify a separate circular dial with thin, center-connected hands."""
    if image is None or not _near(piece, number):
        return False
    x, y, r, b = piece["box"]
    l, t, u, v = number["box"]
    h = v - t
    if not (r <= l or b <= t) or max(r - x, b - y) > 2.5 * h:
        return False
    small, large = sorted((r - x, b - y))
    if bounded and not (0.5 * h <= small <= large <= 1.25 * h and small >= 0.8 * large):
        return False
    margin = h // 3
    left, top = max(0, x - margin), max(0, y - margin)
    patch = cv.cvtColor(image[top : b + margin, left : r + margin], cv.COLOR_BGR2GRAY)
    circles = cv.HoughCircles(
        patch,
        cv.HOUGH_GRADIENT,
        1,
        h * 0.5,
        param1=75,
        param2=13,
        minRadius=round((small if bounded else h) * 0.35),
        maxRadius=round(large * 0.55 if bounded else h * 0.9),
    )
    if circles is None:
        return False
    yy, xx = np.indices(patch.shape)
    for cx, cy, radius in circles[0]:
        if not (x <= cx + left < r and y <= cy + top < b):
            continue
        if bounded and max(abs(cx + left - (x + r) / 2), abs(cy + top - (y + b) / 2)) > 0.12 * small:
            continue
        distance = np.hypot(yy - cy, xx - cx) / radius
        disk = distance < 0.74
        ink = disk & (np.abs(patch.astype(float) - np.median(patch[disk])) > 35)
        if not 0.025 < ink.sum() / disk.sum() < 0.3:
            continue
        n, components = cv.connectedComponents(ink.astype(np.uint8))
        for i in range(1, n):
            component = components == i
            arm = distance[component]
            if arm.min() >= 0.18 or arm.max() <= 0.4:
                continue
            if stroke:
                # A cancellation line cutting through a ring can create the
                # only apparent "hand". Require ink independent of that line.
                a, c, d, e = stroke["line"]
                offset = yy[component] + top - c - (xx[component] + left - a) * (e - c) / (d - a)
                if np.max(np.abs(offset)) < radius * 0.25:
                    continue
            return True
    return False


def _crosses(stroke, box):
    if not stroke or stroke.get("coverage", 0) < 0.75 or not stroke.get("line"):
        return False
    x, y, r, b = box
    a, c, d, e = stroke["line"]
    mid = (x + r) / 2
    if not a < mid < d or min(r, d) - max(x, a) < 0.7 * (r - x):
        return False
    return 0.15 <= (c + (e - c) * (mid - a) / (d - a) - y) / (b - y) <= 0.85


def _prefix(piece, number):
    """Clip only a small OCR padding overlap before verifying a separate dial."""
    x, y, r, b = piece["box"]
    l, t, _, _ = number["box"]
    if r <= l or b <= t:
        return piece
    if r - l <= (r - x) / 4:
        return dict(piece, box=(x, y, l, b))
    if b - t <= (b - y) / 4:
        return dict(piece, box=(x, y, r, t))
    return None


def _panel_edge(image, number, stroke):
    """Confirm that a padded line is the edge of the number's own panel."""
    group = _group_bounds(image, number)
    if group is None or not stroke.get("line"):
        return False
    x, y, r, b = number["box"]
    l, t, u, v = group
    if t == 0 or v == image.shape[0]:
        return False
    a, c, d, e = stroke["line"]
    if stroke.get("coverage", 0) < 0.75 or min(r, d) - max(x, a) < 0.7 * (r - x):
        return False
    h = v - t
    line = round((c + e) / 2)
    top = line < (t + v) / 2
    if abs(c - e) > 0.02 * h or abs(line - (t if top else v)) > 0.1 * h:
        return False
    if abs(line - (y if top else b)) > 0.09 * (b - y) or not t <= line < v:
        return False
    # Both outer margins must show the same background change. Check
    # that the detected line itself sits on that transition, too.
    inset, step = round(h * 0.12), max(1, round(h * 0.035))
    if inset <= step or not 0 <= line - step < line + step < image.shape[0]:
        return False
    trim = (u - l) // 6
    strip = image[:, l + trim : u - trim]
    outside = strip[[t - 1, v]].astype(float)
    inside = strip[[t + inset, v - 1 - inset]].astype(float)
    direction = 1 if top else -1
    local = strip[[line - direction * step, line + direction * step]].astype(float)
    levels = np.median([outside, inside], axis=(1, 2))
    strength = np.abs(levels[1] - levels[0]).max()
    if strength < 12:
        return False
    samples = np.concatenate((outside, inside, local))
    expected = levels[[0, 0, 1, 1, 0, 1]]
    residual = np.abs(samples - expected[:, None]).max(axis=2)
    return (residual <= max(8, 0.3 * strength)).mean(axis=1).min() >= 0.85


def _joined_ink(image, number):
    """A cancellation may join digits even if no single edge traces it."""
    x, y, r, b = number["box"]
    inset = round((b - y) * 0.1)
    patch = image[y + inset : b - inset, x:r]
    contrast = np.abs(patch.astype(float) - np.median(patch, axis=(0, 1))).max(axis=2)
    ink = contrast > max(12, 0.15 * contrast.max())
    _, _, stats, _ = cv.connectedComponentsWithStats(ink.astype(np.uint8))
    return np.any(stats[1:, cv.CC_STAT_WIDTH] >= 0.7 * (r - x))


def _time(number, match, pieces, image, *, closure=False):
    hour, separator, minutes = match.groups()
    value = f"{int(hour):02d}:{minutes}"
    stroke = number.get("stroke")
    x, y, r, b = number["box"]
    group = _group_bounds(image, number) if closure and separator == ":" else None
    if group is not None and _joined_ink(image, number):
        return None
    if not stroke and image is not None:
        # Slight vertical padding can expose a line clipped by the OCR box.
        pad = (b - y) // 5
        stroke = spanning_stroke(image, (x, max(0, y - pad), r, min(image.shape[0], b + pad)))
        if group is not None and stroke and not _crosses(stroke, number["box"]):
            if not _panel_edge(image, number, stroke) or spanning_stroke(image, number["box"]) is not None:
                return None
            stroke = None
    if stroke and not _crosses(stroke, number["box"]):
        return None
    prefix = [
        f
        for f in pieces
        if f["kind"] in ("symbol", "unread") and _same_cell(f, number) and _near(f, number) and _prefix(f, number)
    ]
    if separator == "." and not stroke:
        return None
    verified = False
    for item in prefix:
        # A separate, framed dial can be smaller than the OCR line height.
        # Use its own radius only for an independently marked closure.
        bounded = (
            group is not None
            and not stroke
            and item["kind"] == "symbol"
            and len(prefix) == 1
            and group == _group_bounds(image, item)
        )
        if _clock(image, _prefix(item, number), number, stroke, bounded=bounded):
            verified = True
            pieces.remove(item)
        elif (
            image is None
            and item["kind"] == "symbol"
            and separator == ":"
            and len(prefix) == 1
            and not any(w["kind"] == "text" and _same_cell(w, item) for w in pieces if w is not number)
        ):
            pieces.remove(item)
    if separator == "." and not verified:
        return None
    # A diagonal can extend outside an OCR crop, leaving a second piece
    # of the very same stroke. Keep all other unread fragments unresolved.
    if stroke:
        a, c, d, e = stroke["line"]
        for item in prefix:
            if item["kind"] != "unread" or not item.get("stroke") or item not in pieces:
                continue
            l, t, u, v = item["stroke"]["line"]
            if max(abs(py - c - (px - a) * (e - c) / (d - a)) for px, py in ((l, t), (u, v))) < (b - y) * 0.25:
                pieces.remove(item)
    return value, bool(stroke)


def _visible_split(word, symbol, image):
    """Permit minor OCR padding only across a visible gap within one group."""
    group = _group_bounds(image, word)
    if group is None or group != _group_bounds(image, symbol) or not _same_cell(word, symbol):
        return False
    x, y, r, b = word["box"]
    l, t, u, v = symbol["box"]
    scale = min(b - y, v - t, u - l)
    if not x < l < r < u:
        return False
    if not 0 < r - l <= scale / 4 or min(v, b) - max(t, y) < max(b - y, v - t) * 0.7:
        return False
    radius = scale // 2
    if radius < 4 or l - x < radius:
        return False
    patch = image[max(t, y) : min(v, b), l - radius : l + radius]
    contrast = cv.morphologyEx(patch, cv.MORPH_GRADIENT, None).max(axis=(0, 2))
    side = radius * 2 // 3
    peak = min(contrast[:side].max(), contrast[-side:].max())
    if peak < 52:
        return False
    quiet = contrast[side:-side] <= min(32, 0.2 * peak)
    width = max(2, round(scale * 0.05))
    return np.convolve(quiet, np.ones(width, dtype=int), mode="valid").max() == width


def _request(subject, parts, image):
    out = dict(kind="request", subject=subject)
    tags = [p for p in parts if p["kind"] == "tag"]
    if len(tags) > 1 or any(t.get("stroke") for t in tags):
        return None
    if tags:
        out["tag"] = tags[0]["box"]
        parts.remove(tags[0])
        nested = [p for p in parts if _same_cell(p, tags[0])]
        if (
            subject is not None
            and len(nested) == 1
            and any(p["kind"] == "number" and p.get("group") is not None and not _same_cell(p, tags[0]) for p in parts)
            and slot_fragments.illustrated(image, tags[0], nested[0])
        ):
            parts.remove(nested[0])
    for p in list(parts):
        match = _TIME.fullmatch(_text(p))
        if not match:
            continue
        parsed = _time(p, match, parts, image, closure=subject is None)
        if not parsed:
            return None
        value, forbidden = parsed
        if value in out.get("excluded_times", ()) or value == out.get("time"):
            return None
        if forbidden:
            out.setdefault("excluded_times", []).append(value)
        elif "time" in out:
            return None
        else:
            out["time"] = value
        parts.remove(p)
    if parts:
        words, other = parts[:-1], parts[-1]
        if other["kind"] != "symbol" or not words or any(p.get("stroke") or not _text(p) for p in words):
            return None
        phrase = " ".join(map(_text, words))
        if re.search(r"\b(?:not|no|never|unless|until|except|without|or|nor|and)\b", phrase):
            return None
        order = _ORDER.fullmatch(phrase)
        if not order or other.get("stroke"):
            return None
        separate = any(_near(w, other) and w["box"][2] <= other["box"][0] for w in words)
        if not separate and not _visible_split(words[-1], other, image):
            return None
        amount, op = order.groups()
        out["relation"] = dict(op=op, other=other["box"], steps=int(amount) if amount else None)
    return out if len(out) > 2 else None


def _ink(image, box):
    if image is None:
        return None
    x, y, r, b = box
    patch = image[y:b, x:r]
    ring = image[max(0, y - 3) : b + 3, max(0, x - 3) : r + 3]
    rim = np.concatenate((ring[0], ring[-1], ring[:, 0], ring[:, -1]))
    contrast = np.abs(patch.astype(float) - np.median(rim, axis=0)).max(axis=2)
    mask = contrast > max(20, contrast.max() * 0.36)
    return cv.resize(mask.astype(np.uint8), (24, 24), interpolation=cv.INTER_NEAREST)


def _glyph(item, image, shape):
    literal = _text(item)
    if literal:
        return literal in ({"→", "->", "to"} if shape == "arrow" else {"×", "✕", "✖", "x"})
    if item["kind"] != "unread":
        return False
    ink = _ink(image, item["box"])
    if ink is None:
        return False
    if shape == "arrow":
        return (
            ink[8:16].mean(axis=1).max() > 0.8
            and ink[:7, :8].mean() < 0.1
            and ink[-7:, :8].mean() < 0.1
            and min(ink[:7, 10:].mean(), ink[-7:, 10:].mean()) > 0.13
            and ink[:, -3:].mean() < 0.52
        )
    return (
        min(np.diag(ink).mean(), np.diag(ink[::-1]).mean()) > 0.68
        and max(ink[:4, 9:15].mean(), ink[-4:, 9:15].mean(), ink[9:15, :4].mean(), ink[9:15, -4:].mean()) < 0.28
    )


def _banner(parts, image):
    if parts and parts[0]["kind"] == "unread":
        # Only a compact, connected leading pictogram can serve as decoration.
        icon = parts.pop(0)
        x, y, r, b = icon["box"]
        ink = _ink(image, icon["box"])
        if ink is None or not 0.6 <= (r - x) / (b - y) <= 1.4 or cv.connectedComponents(ink)[0] != 2:
            return None
    if not parts or any(p.get("stroke") for p in parts) or not all(_near(a, b) for a, b in zip(parts, parts[1:])):
        return None
    if _UPDATE.fullmatch(_text(parts[0])):
        if len(parts) != 4 or parts[1]["kind"] != "symbol" or parts[3]["kind"] != "tag":
            return None
        if not _glyph(parts[2], image, "arrow"):
            return None
        return dict(kind="change", subject=parts[1]["box"], tag=parts[3]["box"])
    if _CLOSE.fullmatch(_text(parts[0])):
        parts.pop(0)
    elif _CLOSE.fullmatch(_text(parts[-1])) or _glyph(parts[-1], image, "cross"):
        parts.pop()
    else:
        return None
    result = _request(None, parts, image)
    if not result or set(result) != {"kind", "subject", "tag", "time"}:
        return None
    return dict(result, kind="closed")


def _split_clock(clause, image):
    """Only split an OCR run when a second, unlabeled pass independently separates its ink."""
    parts = clause.get("fragments", ())
    if (
        image is None
        or clause.get("kind") != "bubble"
        or not clause.get("pointer")
        or not clause.get("subject")
        or clause.get("ambiguous")
        or clause.get("missing")
        or len(parts) != 1
        or parts[0]["kind"] != "text"
    ):
        return clause
    raw = parts[0]
    literal = re.fullmatch(r"(\S)\s+([0-9]{2}[:.][0-9]{2})", raw.get("text", "").strip())
    if not literal or not slot_fragments.pictogram(literal[1]) or not _TIME.fullmatch(literal[2]):
        return clause
    cell = _group_bounds(image, raw)
    if not cell or not _crosses(raw.get("stroke"), raw["box"]) or raw["stroke"].get("scope") != "fragment":
        return clause
    visual = observe_clauses(image, ())
    if visual.get("status") != "observed" or len(visual["clauses"]) != 1:
        return clause
    other = visual["clauses"][0]
    if (
        any(other.get(k) != clause.get(k) for k in ("kind", "box", "pointer", "subject"))
        or other.get("ambiguous")
        or set(other.get("missing", ())) != {"ocr"}
        or [p["kind"] for p in other["fragments"]] != ["symbol", "unread"]
    ):
        return clause
    dial, digits = other["fragments"]
    if (
        dial.get("stroke")
        or not _same_cell(dial, digits)
        or any(_group_bounds(image, p) != cell for p in (dial, digits))
        or not slot_fragments.inside(digits["box"], raw["box"])
        or not _crosses(digits.get("stroke"), digits["box"])
        or digits["stroke"].get("scope") != "fragment"
    ):
        return clause
    ax, ay, ar, ab = raw["box"]
    x, y, r, b = dial["box"]
    if r > digits["box"][0] or digits["box"][0] - r > 0.5 * (b - y):
        return clause
    if max(0, min(ar, r) - max(ax, x)) * max(0, min(ab, b) - max(ay, y)) < 0.85 * (r - x) * (b - y):
        return clause
    # Check the measured line against the isolated digits again. The two
    # detections can follow opposite edges of the same nonzero-width stroke.
    line = spanning_stroke(image, digits["box"])
    if not _crosses(line, digits["box"]) or not _crosses(raw.get("stroke"), digits["box"]):
        return clause
    x, y, r, b = digits["box"]
    a, c, d, e = raw["stroke"]["line"]
    l, t, u, v = line["line"]
    if max(abs(c + (p - a) * (e - c) / (d - a) - t - (p - l) * (v - t) / (u - l)) for p in (x, r)) > 0.2 * (b - y):
        return clause
    number = dict(digits, kind="number", text=literal[2], stroke=raw["stroke"])
    if not _clock(image, dial, number, raw["stroke"]):
        return clause
    return dict(clause, fragments=[dial, number])


def parse(clause, image=None):
    """Return only complete evidence. Supplying the source frame enables glyph checks."""
    return _parse(_split_clock(clause, image), image)


def _parse(clause, image):
    missing = set(clause.get("missing", ())) - {"ocr"}
    if clause.get("ambiguous") or missing - {"subject"}:
        return None
    parts = list(clause.get("fragments", ()))
    if not parts or any(not p.get("box") for p in parts):
        return None
    subject = clause.get("subject")
    if clause.get("kind") == "bubble" and subject is None and missing == {"subject"}:
        # A protrusion at a panel edge can resemble a speech pointer. Only
        # a complete inline revision with its own subject is self-contained.
        revision = _banner(parts, image)
        return revision if revision and revision["kind"] == "change" else None
    if missing:
        return None
    if clause.get("kind") == "bubble" and subject:
        return _request(subject, parts, image)
    if clause.get("kind") == "banner" and subject is None:
        return _banner(parts, image)
    return None


def _visible_colon(image, number):
    """Two aligned marks between two pairs of separated, full-height digit runs."""
    x, y, r, b = number["box"]
    patch = image[y:b, x:r]
    contrast = np.abs((patch - np.median(patch, axis=(0, 1))).mean(axis=2))
    strength = np.quantile(contrast, 0.99)
    if strength < 20:
        return False
    # Leave the lower-contrast cancellation stroke out of the glyph runs.
    ink = (contrast > 0.7 * strength).astype(np.uint8)
    columns = np.flatnonzero(ink.any(axis=0))
    runs = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    if len(runs) != 5 or columns[0] == 0 or columns[-1] == r - x - 1 or ink[[0, -1]].any():
        return False
    height = cv.boundingRect(ink)[3]
    if any(cv.boundingRect(ink[:, run])[3] < 0.7 * height for j, run in enumerate(runs) if j != 2):
        return False
    n, _, stats, _ = cv.connectedComponentsWithStats(ink[:, runs[2]])
    if n != 3:
        return False
    (a, t, w, h, area), (c, u, v, d, other) = sorted(stats[1:], key=lambda s: s[1])
    return (
        0.08 * height <= min(w, v)
        and max(w, v, h, d) <= 0.35 * height
        and min(h, d) >= 2
        and min(area, other) >= 0.15 * max(area, other)
        and u - (t + h) >= 0.12 * height
        and min(a + w, c + v) - max(a, c) >= 0.5 * max(w, v)
    )


def _verified_clock(image, clause, result, number):
    """An OCR decimal alone is never a second witness to a clipped clock."""
    raw = _text(number)
    if (
        clause.get("kind") != "bubble"
        or not clause.get("subject")
        or clause.get("ambiguous")
        or clause.get("missing")
        or number["kind"] != "number"
        or not re.fullmatch(r"[0-9]{2}\.[0-9]{2}", raw)
        or result["excluded_times"] != [raw.replace(".", ":")]
    ):
        return None
    adjacent = [p for p in clause["fragments"] if p is not number and _same_cell(p, number)]
    if len(adjacent) != 1 or adjacent[0]["kind"] != "symbol":
        return None
    group = _group_bounds(image, number)
    dial = _prefix(adjacent[0], number)
    stroke = number.get("stroke")
    if (
        not group
        or group != _group_bounds(image, adjacent[0])
        or not dial
        or not _crosses(stroke, number["box"])
        or not _visible_colon(image, number)
    ):
        return None
    # Verify the crossing in the source pixels as well as in the fragment
    # metadata. A line over the dial cannot substitute for independent hands.
    observed = spanning_stroke(image, group if stroke.get("scope") == "group" else number["box"])
    if not _crosses(observed, number["box"]) or not _clock(image, dial, number, observed):
        return None
    return result["excluded_times"][0]


def _clock_source(image, clause, result):
    """Keep a small comparison patch only for a single crossed time in a request."""
    if result["kind"] != "request" or len(result.get("excluded_times", ())) != 1:
        return None
    parts = clause["fragments"]
    numbers = [p for p in parts if p.get("stroke") and _TIME.fullmatch(_text(p))]
    if len(numbers) != 1 or not numbers[0].get("group_box"):
        return None
    number = numbers[0]
    x, y, r, b = number["group_box"]
    if not (0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]):
        return None
    clipped = any(
        p["kind"] == "unread" and _same_cell(number, p) and _near(number, p) and p["box"][2] <= number["box"][0]
        for p in parts
    )
    patch = cv.resize(image[y:b, x:r], (96, 32), interpolation=cv.INTER_AREA)
    proof = dict(raw=_text(number), clipped=clipped, patch=cv.cvtColor(patch, cv.COLOR_BGR2GRAY))
    if not clipped and (value := _verified_clock(image, clause, result, number)):
        proof["verified_clock"] = value
    return proof


def read(image, rows, *, issues=None, proofs=None, revision=None, bubble=None):
    """Interpret already-available OCR observations paired with their source frame."""
    lines = rows["objects"] if isinstance(rows, dict) else rows
    unique = {
        (tuple(p["box"]), _text(p)): p
        for p in lines
        if p.get("text") and p.get("box") and p.get("status") not in ("missing", "lost", "disappeared")
    }
    observed = observe_clauses(image, unique.values())
    results = []
    for clause in observed["clauses"]:
        if (
            bubble is not None
            and observed.get("status") == "observed"
            and len(observed["clauses"]) == 1
            and clause.get("kind") == "bubble"
            and clause.get("pointer")
            and not clause.get("ambiguous")
            and not set(clause.get("missing", ())) - {"subject"}
            and clause.get("fragments")
            and all(
                (not _text(p) and p["kind"] in ("symbol", "tag"))
                or _TIME.fullmatch(_text(p))
                or (_text(p) in ("before", "after") and not p.get("stroke"))
                for p in clause["fragments"]
            )
        ):
            bubble.append(clause)
        clause = _split_clock(clause, image)
        result = _parse(clause, image)
        if (
            revision is not None
            and len(observed["clauses"]) == 1
            and not clause.get("ambiguous")
            and any(_UPDATE.fullmatch(_text(p)) for p in clause["fragments"])
        ):
            revision.extend(clause["fragments"])
        if result:
            results.append(result)
            if proofs is not None:
                proofs.append(_clock_source(image, clause, result))
        elif (
            issues is not None
            and clause.get("kind") == "banner"
            and any(_UPDATE.fullmatch(_text(p)) or _CLOSE.fullmatch(_text(p)) for p in clause["fragments"])
        ):
            issues.append("unresolved_revision")
    return results
