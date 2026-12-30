"""Visual evidence only for a group of individually captioned icon controls.

The caller verifies the request, control ownership, independent model choice,
actual dispatch and the continuity of intervening observations. No glyph or
caption is an instruction. Only a previously lit peer can witness a new light.
"""

from math import isfinite

import cv2 as cv
import numpy as np

from freefall.perception.controls import (
    _area,
    _caption_score,
    _intersection,
    _iou,
    _siblings,
)

if __package__:
    from .placement import _box, _PANEL_TTL_MS
else:
    from placement import _box, _PANEL_TTL_MS


def _require(condition):
    if not condition:
        raise ValueError("ambiguous icon group")


def _name(text):
    return " ".join(text.casefold().split())


def _live(obj):
    return obj.get("status") in ("tracked", "observed") and not obj.get("disabled") and obj.get("enabled", True)


def _number(x):
    return type(x) in (int, float) and isfinite(x)


def _caption(control, objects, members, state):
    """One current external reading. Redundant older copies must be co-located."""
    label, box = _name(control["text"]), control["box"]
    ids = control["text_ids"]
    _require(label and ids and len(set(ids)) == len(ids) and control["caption_source"] == "adjacent")
    _require(_number(control["score"]) and 0.75 <= control["score"] <= 1)
    rows = [objects[i] for i in ids]
    for row in rows:
        stamp = row["evidence"]["text"]
        _require(_live(row) and _name(row["text"]) == label)
        _require(type(stamp["seq"]) is int and row.get("since", 0) <= stamp["seq"] < state["seq"])
        _require(_number(stamp["ms"]) and 0 <= stamp["ms"] <= state["ms"])
    fresh = max(rows, key=lambda o: o["evidence"]["text"]["seq"])
    anchor = fresh["box"]
    proof = fresh["evidence"]["text"]
    _require(state["ms"] - proof["ms"] <= _PANEL_TTL_MS)
    _require(_caption_score(box, anchor, True)[1] == "adjacent")
    _require(not any(_caption_score(c["box"], anchor, True)[0] for c in members if c is not control))
    for row in rows:
        if row is fresh:
            continue
        older = row["evidence"]["text"]
        _require(older["seq"] < proof["seq"] and older["ms"] < proof["ms"] and _iou(anchor, row["box"]) >= 0.75)
    for item in objects.values():
        if item.get("text") and item["id"] not in ids:
            _require(not _intersection(anchor, item["box"]))
            _require(_intersection(box, item["box"]) < 0.25 * _area(item["box"]))
    return proof["seq"], proof["ms"]


def _outline(image, box):
    """Require four coherent, narrow edge pulses, of either polarity."""
    x, y, r, b = box
    side = min(r - x, b - y)
    outside = max(2, min(9, round(side * 0.09)))
    inside = max(4, min(26, round(side * 0.13)))
    h, w = image.shape[:2]
    _require(side >= 20 and outside <= x < r <= w - outside and outside <= y < b <= h - outside)
    offsets = np.arange(-outside, inside + 1)
    along = np.linspace(0.3, 0.7, 9)
    xx = np.rint(x + (r - 1 - x) * along).astype(int)
    yy = np.rint(y + (b - 1 - y) * along).astype(int)
    lines = np.stack(
        [
            image[yy[:, None], x + offsets],
            image[yy[:, None], r - 1 - offsets],
            image[y + offsets, xx[:, None]],
            image[b - 1 - offsets, xx[:, None]],
        ]
    )
    profiles = np.median(lines, axis=1)
    ends = profiles[:, [0, -1], :]
    contrast = np.maximum(
        profiles - ends.max(axis=1, keepdims=True),
        ends.min(axis=1, keepdims=True) - profiles,
    ).max(axis=2)
    peak = contrast.argmax(axis=1)
    strength = contrast.max(axis=1)
    _require(
        np.ptp(peak) <= max(2, round(side * 0.04)) and strength.min() >= 8 and strength.min() >= 0.57 * strength.max()
    )
    spike = profiles[np.arange(4), peak] - ends.mean(axis=1)
    pulse = np.median(spike, axis=0)
    _require(np.linalg.norm(spike - pulse, axis=1).max() <= 0.5 * np.linalg.norm(pulse))
    return dict(
        strength=round(float(np.median(strength)), 2),
        minimum=round(float(strength.min()), 2),
        pulse=pulse.tolist(),
    )


def _icon(image, box, *, requires_contour):
    """Measure the inner shape independently of the selectable outline."""
    x, y, r, b = box
    d = round(min(r - x, b - y) * 0.15)
    patch = image[y + d : b - d, x + d : r - d].astype(np.float32)
    contrast = np.abs(patch - np.median(patch, axis=(0, 1))).max(axis=2)
    mask = (contrast >= max(32.0, 0.45 * np.percentile(contrast, 98))).astype(np.uint8)
    if requires_contour:
        # Only one contiguous foreground component can substitute for a
        # missing outer track. A tracker may have merged adjacent pictograms.
        _require(cv.connectedComponents(mask, connectivity=8)[0] == 2)
    i, j, w, h = cv.boundingRect(mask)
    _require(0.02 <= mask.mean() <= 0.60 and w >= 0.16 * (r - x) and h >= 0.16 * (b - y))
    _require(i > 0 and j > 0 and i + w < mask.shape[1] and j + h < mask.shape[0])
    _require(abs(2 * i + w - mask.shape[1]) <= 0.3 * (r - x) and abs(2 * j + h - mask.shape[0]) <= 0.3 * (b - y))
    # Compact normalized occupancy, no raw image retained.
    grid = cv.resize(
        mask[j : j + h, i : i + w].astype(np.float32),
        (12, 12),
        interpolation=cv.INTER_AREA,
    )
    glyph = [x + d + i, y + d + j, x + d + i + w, y + d + j + h]
    ink = np.median(patch[mask != 0], axis=0) - np.median(patch[mask == 0], axis=0)
    return glyph, np.rint(grid * 255).astype(np.uint8).tobytes().hex(), ink.tolist()


def _binding(control, objects, stamp, glyph):
    box = control["box"]
    x, y, r, b = box
    inside = [
        o
        for o in objects.values()
        if x * 2 <= o["box"][0] + o["box"][2] < r * 2 and y * 2 <= o["box"][1] + o["box"][3] < b * 2
    ]
    _require(not any(o.get("text") for o in inside))
    target = control.get("id")
    if target is None:
        # A transient fragment, translated label or second region inside the
        # outline is not a substitute for an independently tracked pictogram.
        _require(len(inside) == 1)
        obj = inside[0]
        l, t, u, v = obj["box"]
        _require(obj["status"] == "tracked" and x < l < u < r and y < t < v < b)
        _require(type(obj.get("since")) is int and 0 <= obj["since"] <= stamp[0] - 1)
        velocity = obj["velocity"]
        _require(len(velocity) == 2 and all(_number(n) and abs(n) <= 1 for n in velocity))
        _require(_iou(obj["box"], glyph) >= 0.55 and _intersection(obj["box"], glyph) >= 0.90 * _area(glyph))
        _require(2 * l <= x + r < 2 * u and 2 * t <= y + b < 2 * v)
    else:
        obj = objects[target]
        _require(obj in inside and _iou(obj["box"], box) >= 0.54)
        _require(sum(_iou(o["box"], box) >= 0.54 for o in inside) == 1)
        l, t, u, v = obj["box"]
        _require(2 * l <= x + r < 2 * u and 2 * t <= y + b < 2 * v)
    _require(_live(obj) and not obj.get("text") and not obj.get("text_rows"))
    _require("text" not in obj.get("evidence", {}) and obj["id"] not in control["text_ids"])
    return obj["id"]


def _similar_contrast(a, b, field):
    p = np.asarray(a[field], dtype=float)
    q = np.asarray(b[field], dtype=float)
    scale = max(np.linalg.norm(p), np.linalg.norm(q))
    return scale > 0 and np.linalg.norm(p - q) <= 0.28 * scale


def _classify(items):
    strengths = [m["strength"] for m in items]
    hi = max(strengths)
    _require(hi >= 60)
    for m in items:
        if m["strength"] >= 0.75 * hi and m["minimum"] >= 48:
            m["lit"] = True
        else:
            _require(m["strength"] <= 0.48 * hi and hi - m["strength"] >= 30)
            m["lit"] = False
    lights = [m for m in items if m["lit"]]
    _require(lights and all(_similar_contrast(a, b, "pulse") for a in lights for b in lights))


def _inspect(image, state, layout, label):
    _require(isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8)
    _require(
        state["stream"] and state["epoch"] is not None and not state.get("reset") and state.get("phase") != "baseline"
    )
    _require(type(state["seq"]) is int and state["seq"] > 0 and _number(state["ms"]))
    objects = {o["id"]: o for o in state["objects"]}
    _require(
        len(objects) == len(state["objects"]) <= 256
        and all(type(k) is int and _box(o["box"]) for k, o in objects.items())
    )
    controls = layout["controls"]
    name = _name(label)
    matches = [c for c in controls if _name(c.get("text") or "") == name]
    _require(name and len(matches) == 1)
    chosen = matches[0]
    index = chosen["group"]
    _require(type(index) is int and 0 <= index < len(layout["groups"]))
    indices = layout["groups"][index]
    _require(
        2 <= len(indices) <= 32 and sorted(indices) == [i for i, c in enumerate(controls) if c.get("group") == index]
    )
    members = [controls[i] for i in indices]
    _require(len({_name(c["text"]) for c in members}) == len(members))
    records = []
    seen = set()
    stamps = set()
    for i, c in zip(indices, members):
        _require(_box(c["box"]) and not c.get("disabled") and c.get("enabled", True))
        _require(sorted(c["siblings"]) == sorted(j for j in indices if j != i))
        _require(any(other is not c and _siblings(c["box"], other["box"]) for other in members))
        _require(all(other is c or not _intersection(c["box"], other["box"]) for other in members))
        stamp = _caption(c, objects, members, state)
        stamps.add(stamp)
        border = _outline(image, c["box"])
        glyph, icon, ink = _icon(image, c["box"], requires_contour=c["id"] is None)
        uid = _binding(c, objects, stamp, glyph)
        _require(uid not in seen)
        seen.add(uid)
        records.append(
            dict(
                label=_name(c["text"]),
                id=uid,
                box=list(c["box"]),
                glyph=glyph,
                icon=icon,
                ink=ink,
                **border,
            )
        )
    _require(len(stamps) == 1)
    _classify(records)
    for c, m in zip(members, records):
        _require(c.get("selected") is None or c["selected"] is m["lit"])
    records.sort(key=lambda m: m["label"])
    current = next(m for m in records if m["label"] == name)
    read_seq, read_ms = stamps.pop()
    return dict(
        id=current["id"],
        box=list(current["box"]),
        label=name,
        selected=current["lit"],
        group=[[m["label"], list(m["box"])] for m in records],
        members=records,
        stream=state["stream"],
        epoch=state["epoch"],
        seq=state["seq"],
        ms=state["ms"],
        read_seq=read_seq,
        read_ms=read_ms,
    )


def inspect(image, state, layout, label):
    """Describe an icon and the independently witnessed group. Does not grant an operation."""
    try:
        return _inspect(image, state, layout, label)
    except (
        ValueError,
        KeyError,
        IndexError,
        AttributeError,
        TypeError,
        OverflowError,
        cv.error,
    ):
        return None


def _same_icon(a, b):
    if not _similar_contrast(a, b, "ink") or _iou(a["box"], b["box"]) < 0.8 or _iou(a["glyph"], b["glyph"]) < 0.85:
        return False
    x = np.frombuffer(bytes.fromhex(a["icon"]), np.uint8).astype(float)
    y = np.frombuffer(bytes.fromhex(b["icon"]), np.uint8).astype(float)
    return x.size == y.size == 144 and np.abs(x - y).sum() <= 0.18 * np.maximum(x, y).sum()


def changed(before, now):
    """Only accept a new selection with the former illuminated peers intact."""
    try:
        _require(before["selected"] is False and now["selected"] is True)
        _require(all(before[key] == now[key] for key in ("stream", "epoch", "label")))
        _require(before["seq"] < now["read_seq"] < now["seq"] and before["ms"] < now["read_ms"] <= now["ms"])
        _require(now["ms"] - now["read_ms"] <= _PANEL_TTL_MS)
        label = now["label"]
        prior, current = before["members"], now["members"]
        for observation in (before, now):
            members = observation["members"]
            _require(observation["group"] == [[m["label"], m["box"]] for m in members])
            _require(len({m["label"] for m in members}) == len(members))
            _require(len({m["id"] for m in members}) == len(members))
            _require(any(m["label"] == label and m["box"] == observation["box"] for m in members))
        target = next(m for m in current if m["label"] == label)
        witnesses = 0
        for old, new in zip(prior, current, strict=True):
            _require(old["label"] == new["label"] and _same_icon(old, new))
            if old["label"] == label:
                _require(old["lit"] is False and new["lit"] is True)
                _require(old["id"] == before["id"] and new["id"] == now["id"])
            else:
                _require(old["lit"] is new["lit"] and _similar_contrast(old, new, "pulse"))
                if old["lit"]:
                    _require(_similar_contrast(target, new, "pulse"))
                witnesses += int(old["lit"])
        return witnesses > 0
    except (ValueError, KeyError, IndexError, AttributeError, TypeError, OverflowError):
        return False
