"""Verify a spoken return of control against previously visible, time-aligned captions."""

from __future__ import annotations

import re

if __package__:
    from . import edit_intent
    from .edit_successor import _bound
    from .placement import _box
else:
    import edit_intent
    from edit_successor import _bound
    from placement import _box


_NOTICE = re.compile(
    r"(?P<who>[a-z ]+?)\s*[,—–.-]\s*(?P<keep>(?:preserve|keep|retain) (?:my|the|our) (?:work|changes|edits))"
    r"[.!]?",
    re.I,
)
_STOP = re.compile(r"\b(?:stop|wait|hold|pause|later|after|while|when|until|unless|maybe|say|said|asking)\b", re.I)


def _message(text):
    m = _NOTICE.fullmatch(text.strip())
    if m and edit_intent.ownership(m["who"]) == "return":
        return m["who"].casefold(), m["keep"].casefold()
    return None


def _spoken(text):
    # A separate trailing sentence is not permission to execute that sentence.
    head, _, rest = text.partition(".")
    if rest.strip() and (
        not edit_intent._latest(rest)
        or _STOP.search(rest)
        or re.search(r"[?;]|\.\s*\S", rest)
        or edit_intent.ownership(rest)
        or edit_intent._REPAIR.search(rest)
    ):
        return None
    # ASR may drop the pause between two intact clauses. This reading is
    # never used alone. The same pair must be present in the signed panel.
    direct = _message(head)
    if direct:
        return direct
    candidate = re.sub(r"(?<=[a-z]) +(?=(?:preserve|keep|retain) )", ", ", head, count=1, flags=re.I)
    return _message(candidate)


def _scope(state, speech):
    return state.get("stream"), state.get("epoch"), getattr(speech, "discontinuities", 0)


def _source_head(state, packet, layout, line, peers, parent, fresh, stamp):
    """Corroborate a missing original tail by its still-visible, directly read first line.

    MovingText supplies the original single-row rectangle. A track ID, a
    projection alone or a similar caption elsewhere cannot prove this origin.
    Neither old line is added to the current packet or its direct bindings.
    """
    from freefall.perception.controls import _adjacent_lines, _area, _center, _intersection, _iou

    projection = parent["text_projection"]
    child = projection.get("child") if isinstance(projection, dict) else None
    ids = line.get("text_ids", ())
    if not _box(child) or not _box(parent["text_rows"][0].get("box")) or len(ids) != 2 or ids[-1] != fresh["id"]:
        return None
    region = line["region"]
    panel = layout["regions"][region]
    texts = [o for o in state["objects"] if o.get("text")]
    if any(type(o.get("id")) is not int or not _box(o.get("box")) for o in texts):
        return None
    if len({o["id"] for o in texts}) != len(texts) or any(
        o is not parent and isinstance(p := o.get("text_projection"), dict) and p.get("child") == child
        for o in texts
    ):
        return None
    inside = [o for o in texts if _intersection(o["box"], panel)]
    # Only the header, current two rows, parent and its old direct prefix.
    known = [i for p in peers for i in p["text_ids"]]
    extra = [o for o in inside if o["id"] not in known]
    if len(known) != 4 or len(inside) != 5 or len(extra) != 1:
        return None
    old = extra[0]
    head = next((o for o in inside if o["id"] == ids[0]), None)
    if (
        not head or head["text"] != old["text"] or old.get("evidence") != {"text": stamp}
        or old.get("since") != stamp["seq"] or not stamp["seq"] < head.get("since", -1) <= packet[2]
        or _iou(old["box"], head["box"]) < 0.90
        or not _adjacent_lines(dict(region=region, box=old["box"]), dict(region=region, box=child))
        or _center(old["box"])[1] >= _center(child)[1]
        or any(_intersection(c["box"], panel) for c in layout.get("controls", ()))
    ):
        return None
    for obj in inside:
        if obj is parent:
            continue
        if (
            obj.get("status") != "observed" or obj.get("text_rows") or obj.get("text_projection")
            or _intersection(obj["box"], panel) != _area(obj["box"])
        ):
            return None
        if obj is not old and not any(
            row["text"] == obj["text"] and row["box"] == obj["box"] for row in packet[4]
        ):
            return None
    # Both full readings must independently reproduce the same explanation.
    signature = (
        "source_head", stamp["seq"], stamp["ms"], parent["id"], tuple(parent["box"]),
        tuple(parent["text_rows"][0]["box"]), tuple(child), old["id"], head["id"], fresh["id"],
        tuple(sorted((o["id"], o["text"], tuple(o["box"])) for o in inside if o is not parent)),
    )
    return child, signature


def _replacement_rows(state, packet, layout, peers, panel, headers, after):
    """Explain only a stale OCR rectangle and a tighter track for the same new request."""
    from freefall.perception.controls import _area, _intersection, _iou

    # edit_return uses the handback grammar in this module.
    if __package__:
        from .edit_return import current_lines
    else:
        from edit_return import current_lines

    titles = [p for p in peers if p["text"] in headers]
    pair = [p for p in peers if p["text"] not in headers]
    if len(titles) != 1 or len(pair) != 2 or pair[0]["text"] != pair[1]["text"]:
        return ()
    def same_request(item):
        # Broader matching can veto an ambiguity, never prove a duplicate.
        return (item.get("text") or "").casefold() == pair[0]["text"].casefold()

    if any(len(p.get("text_ids", ())) != 1 for p in peers):
        return ()
    ids = [p["text_ids"][0] for p in peers]
    if (
        any(type(i) is not int for i in ids) or len(set(ids)) != 3
        or sum(map(same_request, layout["paragraphs"])) != 2 or sum(map(same_request, packet[4])) != 1
        or any(
            same_request(c) or _intersection(c["box"], panel) or c.get("id") in ids
            or any(uid in ids for uid in c.get("text_ids", ())) for c in layout.get("controls", ())
        )
    ):
        return ()
    objects, extras = {}, []
    for obj in state["objects"]:
        uid = obj.get("id")
        if type(uid) is not int or uid in objects:
            return ()
        objects[uid] = obj
        if uid not in ids and obj.get("text"):
            if same_request(obj) or not _box(obj.get("box")):
                return ()
            if _intersection(obj["box"], panel):
                extras.append(obj)
    prior = None
    for line in peers:
        obj = objects.get(line["text_ids"][0])
        if (
            not obj or obj.get("text") != line["text"] or not _box(obj.get("box"))
            or line.get("box") != obj["box"] or _intersection(obj["box"], panel) != _area(obj["box"])
            or obj.get("text_projection") or obj.get("text_rows")
        ):
            return ()
        evidence = obj.get("evidence")
        stamp = evidence.get("text") if isinstance(evidence, dict) else None
        if (
            not isinstance(stamp, dict) or set(evidence) != {"text"} or set(stamp) != {"seq", "ms"}
            or type(stamp["seq"]) is not int or type(stamp["ms"]) not in (int, float)
            or type(obj.get("since")) is not int or not 0 <= obj["since"] <= stamp["seq"]
        ):
            return ()
        if line is not titles[0] and obj.get("status") == "observed":
            prior = stamp
    if not prior or not after < prior["ms"] < packet[3]:
        return ()
    if extras:
        # edit_view may already have hidden an older copy of the header.
        # Verify it at the same site in the same old batch, never by name alone.
        old = extras[0]
        title = titles[0]
        if (
            len(extras) != 1 or old["text"] != title["text"] or old.get("status") != "observed"
            or old.get("evidence") != {"text": prior} or old.get("since") != prior["seq"]
            or old.get("text_projection") or old.get("text_rows")
            or _intersection(old["box"], panel) != _area(old["box"]) or _iou(old["box"], title["box"]) < 0.82
            or not any(row["text"] == title["text"] and row["box"] == title["box"] for row in packet[4])
        ):
            return ()
    # Only the request pair enters the existing raw-crop check. Never remove a header.
    current = current_lines(pair, state, packet)
    return titles + current if len(current) == 1 else ()


def _replaced_notice(state, packet, layout, confirmed):
    """An ordinary new request may appear while the handback final is still pending."""
    if not confirmed:
        return False
    (_, panel, headers), _, after = confirmed
    regions = [i for i, box in enumerate(layout["regions"]) if tuple(box) == panel]
    if len(regions) != 1:
        return False
    peers = [p for p in layout["paragraphs"] if p.get("region") == regions[0]]
    if len(peers) == 3:
        peers = _replacement_rows(state, packet, layout, peers, panel, headers, after)
    next_lines = [p["text"] for p in peers if p["text"] not in headers]
    if len(peers) != 2 or len(next_lines) != 1:
        return False
    text = next_lines[0]
    return bool(
        edit_intent._latest(text) and not _STOP.search(text) and not edit_intent._REPAIR.search(text)
        and _bound(state, packet, peers, [panel])
    )


def _repeated_line(state, packet, layout, line, peers, since):
    """Identify one redundant moving parent of an independently read notice line.

    An old projection can explain a duplicate only. All surviving lines must
    still pass the unmodified direct packet check at each of the two reads.
    """
    from freefall.perception.controls import _area, _center, _intersection, _iou

    objects = {o["id"]: o for o in state["objects"] if o.get("text") and "id" in o}
    projected = [
        p for p in peers if p is not line and len(p.get("text_ids", ())) == 1
        and objects.get(p["text_ids"][0], {}).get("text_projection")
    ]
    if len(peers) != 3 or len(projected) != 1 or state.get("phase") == "baseline":
        return None
    echo = projected[0]
    parent = objects[echo["text_ids"][0]]
    text = parent["text"]
    rows = parent.get("text_rows") or ()
    stamp = (parent.get("evidence") or {}).get("moving_text")
    seq, ms = packet[2:4]
    if (
        parent.get("status") != "tracked" or echo["text"] != text or len(rows) != 1
        or rows[0].get("text") != text or not isinstance(stamp, dict) or set(stamp) != {"seq", "ms"}
        or parent["evidence"] != {"text": stamp, "moving_text": stamp}
        or type(stamp["seq"]) is not int or type(stamp["ms"]) not in (float, int)
        or not 0 <= parent.get("since", -1) <= stamp["seq"] < seq or not since < stamp["ms"] < ms
    ):
        return None
    copies = [o for o in objects.values() if o is not parent and o["text"] == text]
    if len(copies) not in (1, 2) or any(
        o.get("status") != "observed" or o.get("text_rows") or o.get("text_projection") for o in copies
    ):
        return None
    current = [o for o in copies if o["id"] in line.get("text_ids", ())]
    if len(current) != 1:
        return None
    for item in peers:
        if item is echo:
            continue
        live = [objects.get(i) for i in item.get("text_ids", ())]
        if (
            not live
            or any(not o or o.get("evidence") != {"text": {"seq": seq, "ms": ms}} for o in live)
            or " ".join(o["text"] for o in live) != item["text"]
        ):
            return None
    fresh = current[0]
    if len(copies) == 2:
        source = next(o for o in copies if o is not fresh)
        if source.get("evidence") != {"text": stamp} or source.get("since") != stamp["seq"]:
            return None
        old = source["box"]
        signature = parent["id"], source["id"], fresh["id"], tuple(old), tuple(fresh["box"])
    else:
        corroborated = _source_head(state, packet, layout, line, peers, parent, fresh, stamp)
        if not corroborated:
            return None
        old, signature = corroborated
    if (
        not stamp["seq"] < fresh.get("since", -1) <= seq
        or parent["text_projection"] != dict(
            stream=state["stream"], epoch=state["epoch"], frame=state["seq"],
            owner=parent["id"], sample=stamp, child=list(old),
        )
    ):
        return None
    projected_box = rows[0].get("box")
    if not projected_box or len(projected_box) != 4:
        return None
    new = fresh["box"]
    surface = parent["box"]
    panel = layout["regions"][line["region"]]
    x, y = _center(projected_box)
    if (
        surface != echo["box"] or not (surface[0] <= x < surface[2] and surface[1] <= y < surface[3])
        or any(_intersection(b, panel) != _area(b) for b in (old, new, projected_box, surface))
        or min(_iou(old, new), _iou(old, projected_box), _iou(new, projected_box)) < 0.90
        or any(_intersection(c["box"], new) for c in layout.get("controls", ()))
        or any(
            o["text"] != text and _intersection(o["box"], new) > 0.5 * min(_area(o["box"]), _area(new))
            for o in objects.values()
        )
    ):
        return None
    return echo, signature


def _superseded_prefix(state, packet, layout, line, since):
    """An old OCR-only prefix may overlap the start of its complete replacement.

    Keep only whole rows read directly in this packet. The ordinary message,
    panel, two-sample and spoken checks still have to pass.
    """
    from freefall.perception.controls import _area, _intersection

    ids = line.get("text_ids", ())
    if len(ids) != 3 or len(set(ids)) != 3 or line.get("region") is None or state.get("phase") == "baseline":
        return None
    objects = {o["id"]: o for o in state["objects"] if o.get("text") and "id" in o}
    if any(i not in objects or not _box(objects[i].get("box")) for i in ids):
        return None
    head, old, full = rows = [objects[i] for i in ids]
    seq, ms = packet[2:4]
    fresh = dict(text=dict(seq=seq, ms=ms))
    prior = (old.get("evidence") or {}).get("text")
    if (
        any(o.get("status") != "observed" or o.get("text_projection") or o.get("text_rows") for o in rows)
        or head.get("evidence") != fresh or full.get("evidence") != fresh
        or not isinstance(prior, dict) or set(prior) != {"seq", "ms"} or old["evidence"] != {"text": prior}
        or type(prior["seq"]) is not int or type(prior["ms"]) not in (int, float)
        or not (since < prior["ms"] < ms <= prior["ms"] + 1200)
        or not (0 <= old.get("since", -1) <= prior["seq"] < full.get("since", -1) <= seq)
        or " ".join(o["text"] for o in rows) != line["text"]
        or not full["text"].startswith(old["text"] + " ") or len(old["text"].split()) < 2
    ):
        return None
    direct = head["text"] + " " + full["text"]
    if not _message(direct):
        return None
    if any(
        not any(row["text"] == o["text"] and row["box"] == o["box"] for row in packet[4])
        for o in (head, full)
    ):
        return None
    a, b = old["box"], full["box"]
    panel = layout["regions"][line["region"]]
    if (
        any(_intersection(r["box"], panel) != _area(r["box"]) for r in rows)
        or not 0 < _area(a) < _area(b) or a[2] >= b[2]
        or _intersection(a, b) < 0.95 * _area(a)
        or max(abs(a[i] - b[i]) for i in (0, 1, 3)) > 0.10 * (b[3] - b[1])
        or any(_intersection(c["box"], b) for c in layout.get("controls", ()))
        or any(
            not _box(o.get("box")) or _intersection(o["box"], b) > 0.5 * min(_area(o["box"]), _area(b))
            for uid, o in objects.items() if uid not in ids
        )
    ):
        return None
    cleaned = dict(line, text=direct, text_ids=[head["id"], full["id"]])
    return cleaned, ("prefix", tuple(ids), tuple(a), tuple(b), prior["seq"], prior["ms"])


class Handoff:
    """At most one return per pause. No operation survives the transition."""

    def __init__(self, state, speech, *, log=None):
        self.scope = _scope(state, speech)
        self.since = state["ms"]
        self.prev = self.confirmed = None
        self.last_sample = -1
        self.projection = self.previous_projection = None
        self._log = log
        self._last_reason = None
        self._read_reason = "await_read"

    def _wait(self, state, reason):
        """Only fixed gate names and frame numbers leave this observer."""
        if self._log is not None and self._last_reason != reason:
            self._log(event="edit_handoff_wait", seq=state["seq"], reason=reason)
        self._last_reason = reason
        return False

    def ready(self, state, speech, sentence, packet, layout_fn):
        if not self.scope[0] or state.get("reset") or self.scope != _scope(state, speech):
            self.prev = self.confirmed = self.previous_projection = None
            return self._wait(state, "scope_changed")
        if packet and packet[:2] == self.scope[:2]:
            _, _, seq, stamp, _ = packet
            if (
                self.since < stamp
                and 0 <= state["ms"] - stamp <= 1200
                and seq < state["seq"]
                and self.last_sample < seq
                # annotate() publishes to the next state, never this packet's delivery tick.
                and any((o.get("evidence") or {}).get("text") == dict(seq=seq, ms=stamp) for o in state["objects"])
            ):
                self.last_sample = seq
                self.projection = None
                layout = layout_fn()
                match = self._observe(state, packet, layout)
                # A completed notice can disappear before the spoken final.
                # A contradictory read must not leave an older pair usable.
                if (
                    self.previous_projection and self.previous_projection[0] == "source_head"
                    and (
                        not match or self.previous_projection != self.projection or self.prev[0] != match
                        or not 0 < stamp - self.prev[2] <= 1200
                    )
                    and not (
                        self._read_reason == "notice_missing"
                        and _replaced_notice(state, packet, layout, self.confirmed)
                    )
                ):
                    self.prev = self.confirmed = self.previous_projection = None
                if match:
                    if not self.prev:
                        self._read_reason = "need_second_read"
                    elif self.prev[0] != match:
                        self._read_reason = "panel_changed"
                    elif self.previous_projection != self.projection:
                        self._read_reason = "projection_changed"
                    elif not 0 < stamp - self.prev[2] <= 1200:
                        self._read_reason = "read_spacing"
                    else:
                        self.confirmed = match, self.prev[2], stamp
                    self.prev = match, seq, stamp
                    self.previous_projection = self.projection
            elif seq > self.last_sample and (stamp <= self.since or not 0 <= state["ms"] - stamp <= 1200):
                self._read_reason = "read_timing"
        else:
            self._read_reason = "await_read"
        current = getattr(speech, "current", None)
        if not self.confirmed:
            return self._wait(state, self._read_reason)
        if current is None or current != sentence or current.onset_ms is None:
            return self._wait(state, "await_final")
        (message, _, _), start, finish = self.confirmed
        if not (
            self.since < current.onset_ms <= start < finish <= current.end_ms
            and 0 <= state["ms"] - current.end_ms <= 1200
            and state["ms"] - start <= 6000
        ):
            return self._wait(state, "voice_timing")
        if _spoken(current.text) != message:
            return self._wait(state, "voice_mismatch")
        return True

    def _observe(self, state, packet, layout):
        self._read_reason = "panel_conflict"
        options = [(p, v) for p in layout["paragraphs"] if (v := _message(p["text"]))]
        recovered = [
            (p, result) for p in layout["paragraphs"]
            if (result := _superseded_prefix(state, packet, layout, p, self.since))
        ]
        if recovered:
            if options or len(recovered) != 1:
                return None
            original, (direct, self.projection) = recovered[0]
            peers = [p for p in layout["paragraphs"] if p.get("region") == original["region"]]
            if len(peers) != 2:
                return None
            layout = dict(layout, paragraphs=[direct if p is original else p for p in layout["paragraphs"]])
            options = [(direct, _message(direct["text"]))]
        if not options:
            self._read_reason = "notice_missing"
            return None
        if len(options) != 1 or options[0][0].get("region") is None:
            return None
        line, message = options[0]
        region = line["region"]
        panel = layout["regions"][region]
        peers = [p for p in layout["paragraphs"] if p.get("region") == region]
        if len(peers) == 3:
            repeated = _repeated_line(state, packet, layout, line, peers, self.since)
            if repeated:
                echo, self.projection = repeated
                peers = [p for p in peers if p is not echo]
        labels = [p["text"] for p in peers if p is not line]
        if len(labels) > 1 or any(
            not re.fullmatch(r"[a-zA-Z]{2,22}", t) or _STOP.search(t) or not edit_intent._latest(t) for t in labels
        ):
            return None
        if _bound(state, packet, peers, [panel]):
            return message, tuple(panel), tuple(labels)
        self._read_reason = "panel_unbound"
        return None
