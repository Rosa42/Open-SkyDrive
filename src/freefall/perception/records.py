"""Frame-local structural hypotheses for repeated labeled regions.

Reading order is geometric. No semantic roles, cross-frame memory or answer
selection are inferred here. A point is a candidate on this frame only.
"""

from __future__ import annotations

from collections import Counter
from math import isfinite
from unicodedata import category

from .controls import _area, _center, _components, _intersection, _iou, _objects, _siblings, _size
from .controls import _surface_boxes, _target, _union
from .visual_change import _validate
from .visual_records import combined_icon, embedded_detail


def _steady(state, obj):
    """Continuity of the individual region, independent of changes elsewhere."""
    seq = state.get("seq")
    ms = state.get("ms")
    status = obj.get("status")
    since = obj.get("since")
    if (
        state.get("reset")
        or state.get("phase") == "baseline"
        or type(seq) is not int
        or type(ms) not in (int, float)
        or not isfinite(ms)
        or status not in ("tracked", "observed")
        or type(since) is not int
        or since >= seq
    ):
        return False
    if not obj.get("text"):
        return True
    stamp = obj.get("evidence", {}).get("text", {})
    return (
        type(stamp.get("seq")) is int
        and since <= stamp["seq"] <= seq
        and type(stamp.get("ms")) in (int, float)
        and isfinite(stamp["ms"])
        and stamp["ms"] <= ms
    )


def _same_site(a, b):
    """OCR crops may include different amounts of padding around one label."""
    overlap = _iou(a, b)
    if overlap >= 0.54:
        return True
    if overlap < 0.35 or _intersection(a, b) < 0.9 * min(_area(a), _area(b)):
        return False
    return all(abs(x - y) < 0.2 * min(w, h) for x, y, w, h in zip(_center(a), _center(b), _size(a), _size(b)))


def _repeated_projection(state, parent, objects):
    """Only suppress a container copy with one independently bound direct OCR line."""
    projection = parent.get("text_projection")
    parts = parent.get("text_rows")
    if not projection or not parts or len(parts) != 1 or parent.get("status") != "tracked":
        return False
    row = parts[0]
    evidence = parent.get("evidence") or {}
    stamp = evidence.get("moving_text")
    expiry = state.get("expires_ms")
    if (
        not isinstance(stamp, dict)
        or set(stamp) != {"seq", "ms"}
        or set(evidence) != {"moving_text", "text"}
        or evidence["text"] != stamp
        or not state.get("stream")
        or type(state.get("epoch")) is not int
        or not _steady(state, parent)
        or stamp["seq"] < 0
        or not 0 <= stamp["ms"] <= state["ms"] <= stamp["ms"] + 1200
        or type(expiry) not in (float, int)
        or not isfinite(expiry)
        or state["ms"] > expiry
        or not isinstance(row, dict)
        or not row.get("text")
        or row["text"] != parent.get("text")
        or type(row.get("confidence")) not in (int, float)
        or not 0.8 <= row["confidence"] <= 1
    ):
        return False
    box, surface = row.get("box"), parent["box"]
    if (
        not isinstance(box, (tuple, list))
        or len(box) != 4
        or not all(type(v) is int for v in box)
        or not 0 <= box[0] < box[2]
        or not 0 <= box[1] < box[3]
        or _area(surface) <= 2 * _area(box)
        or _intersection(surface, box) < 0.92 * _area(box)
    ):
        return False
    # Never pick a preferred reading among multiple children or parents, even
    # if their strings coincide. The direct object must stand on its own.
    peers = [p for p in objects if p is not parent and p.get("text") and _intersection(p["box"], surface)]
    if len(peers) != 1:
        return False
    direct = peers[0]
    if (
        direct["id"] == parent["id"]
        or direct["text"] != row["text"]
        or direct.get("text_rows")
        or direct.get("evidence") != {"text": stamp}
        or not _steady(state, direct)
    ):
        return False
    rect = direct["box"]
    if projection != dict(
        stream=state["stream"],
        epoch=state["epoch"],
        frame=state["seq"],
        owner=parent["id"],
        sample=stamp,
        child=list(rect) if direct["status"] == "observed" else direct["id"],
    ):
        return False
    if direct["status"] == "observed":
        return tuple(rect) == tuple(box)
    # SemanticStream can bind the raw detection to a tighter tracked crop at
    # IoU >= 0.54. Require containment and matching centers as well.
    return (
        _iou(rect, box) >= 0.54
        and _intersection(rect, box) >= 0.9 * min(_area(rect), _area(box))
        and all(
            abs(a - b) <= 0.15 * min(w, h)
            for a, b, w, h in zip(_center(rect), _center(box), _size(rect), _size(box))
        )
    )


def _lines(state, objects):
    """Coalesce duplicate OCR detections without selecting between conflicting readings."""
    rows = []
    for obj in objects:
        text = " ".join((obj.get("text") or "").split())[:160]
        if not text:
            continue
        box = obj["box"]
        stamp = obj.get("evidence", {}).get("text", {})
        ref = dict(id=obj["id"], seq=stamp.get("seq"), ms=stamp.get("ms"))
        old = next((r for r in rows if _same_site(box, r["box"])), None)
        if old is not None:
            old["ambiguous"] |= text.casefold() != old["text"].casefold()
            old["text_ids"].append(obj["id"])
            old["sources"].append(ref)
            old["stable"] |= _steady(state, obj)
        else:
            rows.append(
                dict(
                    text=text,
                    box=list(box),
                    text_ids=[obj["id"]],
                    sources=[ref],
                    stable=_steady(state, obj),
                    ambiguous=False,
                )
            )
    return rows


def _line_neighbors(a, b):
    x, y, r, t = a["box"]
    l, v, u, bottom = b["box"]
    height = min(t - y, bottom - v)
    return abs(y + t - v - bottom) <= 0.56 * height and -0.10 * height <= max(x - u, l - r) <= 0.78 * height


def _merge(lines):
    """Assemble adjacent OCR words only within one physical boundary."""
    out = []
    for indices in _components(lines, _line_neighbors):
        parts = sorted((lines[i] for i in indices), key=lambda r: r["box"][0])
        out.append(
            dict(
                text=" ".join(p["text"] for p in parts),
                box=_union([p["box"] for p in parts]),
                text_ids=[v for p in parts for v in p["text_ids"]],
                sources=[s for p in parts for s in p["sources"]],
                stable=all(p["stable"] for p in parts),
                ambiguous=any(p["ambiguous"] for p in parts),
            )
        )
    return out


def _families(boxes, lines):
    """Prefer aligned, non-nested siblings whose surfaces contain comparable fields."""
    for group in _components(boxes, _siblings):
        if len(group) < 2:
            continue
        ordered = sorted((boxes[i] for i in group), key=lambda b: (b[1], b[0]))
        if any(_iou(a, b) > 0.20 for i, a in enumerate(ordered) for b in ordered[i + 1 :]):
            continue
        members = []
        occupied = set()
        for box in ordered:
            ids = [i for i, line in enumerate(lines) if _intersection(line["box"], box) >= 0.83 * _area(line["box"])]
            occupied.update(ids)
            members.append((box, _merge([lines[i] for i in ids])))
        covered = sum(bool(fields) for _, fields in members)
        if covered < 2:
            continue
        score = covered / len(group) * sum(_area(b) for b in ordered) ** 0.5
        yield score, members, occupied


def _position(line, box):
    x, y = _center(line["box"])
    w, h = _size(box)
    return (x - box[0]) / w, (y - box[1]) / h


def _illustrated_options(image, state, members, query):
    """Resolve a single extra OCR mark only within a repeated icon/caption layout."""
    extra = [i for i, (_, fields) in enumerate(members) if len(fields) != 1]
    if len(members) < 3 or len(extra) != 1 or not query:
        return None
    index = extra[0]
    fields = members[index][1]
    marks = [f for f in fields if len(f["text"]) == 1 and category(f["text"]) == "Po"]
    if len(fields) != 2 or len(marks) != 1:
        return None
    mark = marks[0]
    # The mark, captions and query must be corroborated in the same recent OCR packet.
    stamps = set()
    sources = {o["id"]: o for o in state["objects"] if type(o.get("id")) is int}
    for f in [query, *(field for _, group in members for field in group)]:
        if not f["stable"] or f["ambiguous"] or (f is not mark and not any(c.isalnum() for c in f["text"])):
            return None
        if any(type(s["seq"]) is not int or type(s["ms"]) not in (float, int) for s in f["sources"]):
            return None
        stamp = max((s["seq"], s["ms"]) for s in f["sources"])
        current = [sources[s["id"]] for s in f["sources"] if (s["seq"], s["ms"]) == stamp]
        if not all(_steady(state, obj) for obj in current):
            return None
        # An older neighboring OCR fragment cannot complete a current caption.
        fresh = _merge(_lines(state, current))
        if len(fresh) != 1 or fresh[0]["text"] != f["text"]:
            return None
        stamps.add(stamp)
    if len(stamps) != 1:
        return None
    seq, ms = stamps.pop()
    if not 0 <= seq <= state["seq"] or not 0 <= state["ms"] - ms <= 1200:
        return None
    expiry = state.get("expires_ms")
    if type(expiry) not in (float, int) or not isfinite(expiry) or state["ms"] > expiry:
        return None
    rows = [(box, [f for f in group if f is not mark]) for box, group in members]
    positions = [_position(group[0], box) for box, group in rows]
    if any(max(axis) - min(axis) > 0.16 for axis in zip(*positions)):
        return None
    cells = [(box, group[0]["box"]) for box, group in rows]
    if not embedded_detail(image, cells, index, mark["box"]):
        return None
    rows[index][1][0]["embedded_mark"] = mark
    return rows


def _illustrated_pairs(image, state, members):
    """Recheck one stale reading of an icon and its caption as a single region.

    All surviving labels must be direct observations from the same newer
    sample. This is only a structural hypothesis. The association consumer
    still has to see a second complete group before learning any facts.
    """
    if (
        len(members) < 3 or sum(len(row) == 3 for _, row in members) != 1
        or any(len(row) not in (2, 3) for _, row in members)
        or not state.get("stream") or state.get("epoch") is None
        or state.get("reset") or state.get("phase") == "baseline"
    ):
        return None
    sources = {o["id"]: o for o in state["objects"] if type(o.get("id")) is int}
    grouped, ids = [], set()
    for box, fields in members:
        for f in fields:
            if not f["stable"] or f["ambiguous"] or len(f["sources"]) != 1:
                return None
            ref = f["sources"][0]
            obj = sources.get(ref["id"])
            if (
                not obj or ref["id"] in ids or not _steady(state, obj) or obj.get("text_rows")
                or set(obj["evidence"]) != {"text"} or any(obj.get("velocity") or ())
                or list(obj["box"]) != f["box"]
            ):
                return None
            ids.add(ref["id"])
        if len(fields) == 3:
            crowded = len(grouped)
        grouped.append((box, list(fields)))
    _, extra = grouped[crowded]
    stamps = {(f["sources"][0]["seq"], f["sources"][0]["ms"]) for _, row in members if len(row) == 2 for f in row}
    if len(stamps) != 1:
        return None
    seq, ms = stamps.pop()
    expiry = state.get("expires_ms")
    if not (
        type(expiry) in (float, int) and isfinite(expiry) and state["ms"] <= expiry
        and 0 <= state["ms"] - ms <= 1200
    ):
        return None
    older = [f for f in extra if (f["sources"][0]["seq"], f["sources"][0]["ms"]) != (seq, ms)]
    if len(older) != 1:
        return None
    mark = older[0]
    ref = mark["sources"][0]
    if (
        not 0 <= ref["seq"] < seq or not 0 <= ref["ms"] < ms or sources[ref["id"]]["status"] != "tracked"
        or len(mark["text"]) != 1 or not mark["text"].isalpha()
    ):
        return None
    extra.remove(mark)
    if any(len(f["text"]) < 2 or not any(c.isalpha() for c in f["text"]) for _, row in grouped for f in row):
        return None
    relation = _ordered_fields(grouped)
    if not relation or len(relation[1]) != len(members):
        return None
    axis, rows = relation
    cells = [(box, [f["box"] for f in fields]) for box, fields, _ in rows]
    if not combined_icon(image, cells, crowded, mark["box"]):
        return None
    return axis, rows


def _ordered_fields(members):
    """Find a consistent axis and repeated slots without assuming a particular field count."""
    counts = Counter(len(fields) for _, fields in members if len(fields) >= 2)
    if not counts:
        return None
    n, support = counts.most_common(1)[0]
    if support < 2 or sum(c == support for c in counts.values()) > 1:
        return None
    rows = [(box, fields) for box, fields in members if len(fields) == n]
    xs = []
    ys = []
    for box, fields in rows:
        x, y = zip(*(_position(f, box) for f in fields))
        xs.append(max(x) - min(x))
        ys.append(max(y) - min(y))
    sx, sy = sum(xs), sum(ys)
    if max(sx, sy) < 0.18 * len(rows) or min(sx, sy) > 0.65 * max(sx, sy):
        return None
    axis = int(sy > sx)
    ordered = []
    for box, fields in rows:
        fields = sorted(fields, key=lambda f: _position(f, box)[axis])
        positions = [_position(f, box)[axis] for f in fields]
        if any(b - a < 0.09 for a, b in zip(positions, positions[1:])):
            return None
        ordered.append((box, fields, positions))
    for col in zip(*(p for _, _, p in ordered)):
        if max(col) - min(col) > 0.16:
            return None
    return ("vertical" if axis else "horizontal"), ordered


def _query(members, external):
    """Look for a separate line facing and centered on the option group."""
    boxes = [b for b, _ in members]
    group = _union(boxes)
    mid = _center(group)
    span = _size(group)
    pitch = [sum(_size(b)[i] for b in boxes) / len(boxes) for i in range(2)]
    ranked = []
    for line in _merge(external):
        rect = line["box"]
        if _intersection(group, rect):
            continue
        for axis in (0, 1):
            across = 1 - axis
            gap = max(group[axis] - rect[axis + 2], rect[axis] - group[axis + 2]) / pitch[axis]
            off = abs(_center(rect)[across] - mid[across]) / span[across]
            if 0 <= gap <= 1.1 and off < 0.26:
                ranked.append((gap + off * 2, line))
    ranked.sort(key=lambda p: p[0])
    if not ranked:
        return None, False
    if ranked[0][1]["ambiguous"] or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.24):
        return None, True
    return ranked[0][1], False


def analyze_records(image, state):
    """Read same-frame evidence from a SemanticStream state and matching BGR pixels.

    A row's key and value are shorthand for its first two fields. Missing OCR
    remains missing. A display can be structurally valid but incomplete.
    """
    _validate(image, 0)
    h, w = image.shape[:2]
    source = {k: state.get(k) for k in ("stream", "epoch", "seq", "ms", "expires_ms")}
    result = dict(
        kind="unknown",
        source=source,
        stable=False,
        complete=False,
        ambiguous=False,
        reason="no_group",
        axis=None,
        records=[],
        query=None,
        query_field=None,
        options=[],
    )
    if state.get("width", w) != w or state.get("height", h) != h:
        return dict(result, reason="size_mismatch")
    objects = list(_objects(state.get("objects", []), w, h))
    # Keep the original tracked parent available to _target and _steady.
    lines = _lines(state, (o for o in objects if not _repeated_projection(state, o, objects)))
    if len(lines) < 2:
        return dict(result, reason="insufficient_text")
    candidates = sorted(_families(_surface_boxes(image), lines), key=lambda p: -p[0])
    if not candidates:
        return result
    score, members, used = candidates[0]
    if len(candidates) > 1 and candidates[1][0] > 0.84 * score:
        return dict(result, reason="competing_groups", ambiguous=True)
    if any(lines[i]["ambiguous"] for i in used):
        return dict(result, reason="conflicting_text", ambiguous=True)
    multi = sum(len(fields) > 1 for _, fields in members)
    if multi > 1:
        relation = _ordered_fields(members)
        if not relation:
            return dict(result, reason="inconsistent_fields", ambiguous=True)
        if len(relation[1]) != len(members):
            relation = _illustrated_pairs(image, state, members) or relation
        axis, rows = relation
        records = []
        for box, fields, _ in rows:
            records.append(
                dict(
                    key=fields[0]["text"],
                    value=fields[1]["text"],
                    fields=fields,
                    box=list(box),
                    id=_target(box, objects, []),
                    stable=all(f["stable"] for f in fields),
                )
            )
        if len({row["key"].casefold() for row in records}) != len(records):
            return dict(result, reason="duplicate_key", ambiguous=True)
        complete = len(records) == len(members)
        return dict(
            result,
            kind="records",
            records=records,
            axis=axis,
            complete=complete,
            stable=all(r["stable"] for r in records),
            reason="observed" if complete else "partial",
        )
    query, ambiguous = _query(members, [line for i, line in enumerate(lines) if i not in used])
    if multi:
        # One odd field cannot establish a repeated key/value relation.
        members = _illustrated_options(image, state, members, query)
        if not members:
            return dict(result, reason="inconsistent_fields", ambiguous=True)
    if query is None:
        return dict(result, reason="competing_queries" if ambiguous else "no_query", ambiguous=ambiguous)
    options = []
    for box, fields in members:
        field = fields[0] if fields else {}
        target = _target(box, objects, field.get("text_ids", []))
        obj = next((o for o in objects if o["id"] == target), None)
        stable = bool(obj and field.get("stable") and _steady(state, obj))
        point = [round(v) for v in _center(box)] if stable and query["stable"] else None
        options.append(
            dict(
                id=target,
                box=list(box),
                point=point,
                text=field.get("text", ""),
                stable=stable,
                text_ids=field.get("text_ids", []),
                sources=field.get("sources", []),
                **({"embedded_mark": field["embedded_mark"]} if "embedded_mark" in field else {}),
            )
        )
    named = [o for o in options if o["text"]]
    if len({o["text"].casefold() for o in named}) != len(named):
        return dict(result, reason="duplicate_option", ambiguous=True)
    complete = len(named) == len(options)
    return dict(
        result,
        kind="options",
        query=query["text"],
        query_field=query,
        options=options,
        stable=query["stable"] and all(o["stable"] for o in named),
        complete=complete,
        reason="observed" if complete else "partial",
    )
