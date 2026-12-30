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


def _clock(image, piece, number, stroke):
    """Verify a separate circular dial with thin, center-connected hands."""
    if image is None or not _near(piece, number):
        return False
    x, y, r, b = piece["box"]
    l, t, u, v = number["box"]
    h = v - t
    if not (r <= l or b <= t) or max(r - x, b - y) > 2.5 * h:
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
        minRadius=round(h * 0.35),
        maxRadius=round(h * 0.9),
    )
    if circles is None:
        return False
    yy, xx = np.indices(patch.shape)
    for cx, cy, radius in circles[0]:
        if not (x <= cx + left < r and y <= cy + top < b):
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


def _time(number, match, pieces, image):
    hour, separator, minutes = match.groups()
    value = f"{int(hour):02d}:{minutes}"
    stroke = number.get("stroke")
    x, y, r, b = number["box"]
    if not stroke and image is not None:
        # Slight vertical padding can expose a line clipped by the OCR box.
        pad = (b - y) // 5
        stroke = spanning_stroke(image, (x, max(0, y - pad), r, min(image.shape[0], b + pad)))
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
        if _clock(image, _prefix(item, number), number, stroke):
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


def _request(subject, parts, image):
    out = dict(kind="request", subject=subject)
    tags = [p for p in parts if p["kind"] == "tag"]
    if len(tags) > 1 or any(t.get("stroke") for t in tags):
        return None
    if tags:
        out["tag"] = tags[0]["box"]
        parts.remove(tags[0])
    for p in list(parts):
        match = _TIME.fullmatch(_text(p))
        if not match:
            continue
        parsed = _time(p, match, parts, image)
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
        if not order or not any(_near(w, other) and w["box"][2] <= other["box"][0] for w in words):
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


def parse(clause, image=None):
    """Return only complete evidence. Supplying the source frame enables glyph checks."""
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
    return dict(raw=_text(number), clipped=clipped, patch=cv.cvtColor(patch, cv.COLOR_BGR2GRAY))


def read(image, rows, *, issues=None, proofs=None):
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
        result = parse(clause, image)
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
