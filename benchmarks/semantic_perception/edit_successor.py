"""Observe the successor of a dispatched confirmation. Never authorize another edit."""

from __future__ import annotations

import re

from freefall.perception.controls import _intersection, _iou

if __package__:
    from . import edit_intent
    from .placement import _PANEL_TTL_MS
else:
    import edit_intent
    from placement import _PANEL_TTL_MS


_END = re.compile(r"(?:completed|finished|all done|all set|ready to (?:finish|submit|present|show))[.!]?", re.I)
_STOP = re.compile(r"\b(?:stop|abort|wait|pause|cancel|hold off|hands off|never|not|don['’]t)\b", re.I)


def _terminal(text):
    return edit_intent.completed(text) and _END.fullmatch(text.strip()) is not None


def _words(text):
    return re.findall(r"\w+", text.casefold())


def _bound(state, packet, items, bounds):
    """All text inside the panel and on the button must be from this one complete reading."""
    _, _, seq, ms, rows = packet
    ids = [uid for item in items for uid in item.get("text_ids", ())]
    if not all(item.get("text_ids") for item in items) or len(ids) != len(set(ids)):
        return False
    objects = {o["id"]: o for o in state["objects"] if o.get("text") and "id" in o}
    seen = set()
    for uid in ids:
        obj = objects.get(uid)
        if (
            not obj
            or obj.get("status") not in ("tracked", "observed")
            or obj.get("since", 0) > seq
            or obj.get("evidence", {}).get("text") != dict(seq=seq, ms=ms)
        ):
            return False
        matches = [i for i, r in enumerate(rows) if r["text"] == obj["text"] and _iou(r["box"], obj["box"]) >= 0.54]
        if len(matches) != 1 or matches[0] in seen:
            return False
        seen.add(matches[0])
    if any(_words(item["text"]) != _words(" ".join(objects[i]["text"] for i in item["text_ids"])) for item in items):
        return False
    return not any(i not in seen and any(_intersection(b, r["box"]) for b in bounds) for i, r in enumerate(rows))


class Successor:
    """A one-use observation window tied to one visible instruction and confirmation site."""

    @classmethod
    def begin(cls, state, layout, offer, speech, sentence, final):
        matches = [
            p
            for p in layout["paragraphs"]
            if edit_intent.request(dict(paragraphs=[p]), sentence.text) == offer["request"]
        ]
        if len(matches) != 1 or matches[0].get("region") is None or not state.get("stream") or "epoch" not in state:
            return None
        region = matches[0]["region"]
        siblings = [p["text"] for p in layout["paragraphs"] if p.get("region") == region and p is not matches[0]]
        if any(_terminal(text) or _STOP.search(text) for text in siblings):
            return None
        watch = cls(state, offer, speech, sentence, tuple(layout["regions"][region]), sorted(siblings))
        watch.revoked = not final or any(_words(c["text"]) == _words(final) for c in layout["controls"])
        return watch

    def __init__(self, state, offer, speech, sentence, panel, siblings):
        self.source = state["stream"], state["epoch"], getattr(speech, "discontinuities", 0)
        self.seq, self.ms = state["seq"], state["ms"]
        self.uid, self.request, self.end_ms = offer["uid"], offer["request"], sentence.end_ms
        self.target = offer["target"]
        self.button, self.panel, self.siblings = tuple(offer["box"]), panel, siblings
        self.revision = getattr(speech, "revision", 0)
        self.revoked = False
        self.last = self.verified = None

    def accepts(self, offer):
        return (
            self.uid == offer["uid"]
            and self.target == offer["target"]
            and self.request == offer["request"]
            and self.button == tuple(offer["box"])
        )

    def invalid(self, state, speech, messages):
        # New requests can still be observed and authorized on their own.
        # Only a completion endpoint can leave this terminal window intact.
        if speech.ready and getattr(speech, "revision", 0) != self.revision:
            voice = getattr(speech, "current", None)
            if (
                not voice
                or voice.end_ms <= self.ms
                or not _terminal(voice.text)
                or any(u.end_ms > self.ms and not _terminal(u.text) for u in speech.sentences)
            ):
                self.revoked = True
        return (
            self.source != (state.get("stream"), state.get("epoch"), getattr(speech, "discontinuities", 0))
            or not self.seq < state["seq"]
            or not self.ms < state["ms"] <= self.end_ms + 25000
            or any(_STOP.search(s) or edit_intent.ownership(s) for s in messages)
        )

    def _read(self, state, packet, layout, plan, unique):
        if not packet or packet[:2] != self.source[:2]:
            return None
        _, _, seq, ms, rows = packet
        if not (self.seq < seq < state["seq"] and self.ms < ms and 0 <= state["ms"] - ms <= _PANEL_TTL_MS):
            return None
        regions = [(i, b) for i, b in enumerate(layout.get("regions", ())) if _iou(b, self.panel) >= 0.70]
        if len(regions) != 1:
            return None
        region, box = regions[0]
        lines = [p for p in layout["paragraphs"] if p.get("region") == region]
        changed = [p for p in lines if p["text"] not in self.siblings]
        if len(changed) != 1 or sorted(p["text"] for p in lines if p is not changed[0]) != self.siblings:
            return None
        text = changed[0]["text"]
        if not edit_intent._latest(text) or any(
            edit_intent.request(dict(paragraphs=[p]), self.request) for p in layout["paragraphs"]
        ):
            return None
        terminal = _terminal(text)
        label = plan.get("finish") if terminal else plan["confirm"]
        button = label and unique(layout["controls"], label)
        if not button or _iou(self.button, button["box"]) < 0.70:
            return None
        if terminal:
            if sum(_terminal(p["text"]) for p in layout["paragraphs"]) != 1:
                return None
            captions = [s["text"] for s in (*rows, *layout["controls"], *state["objects"]) if s.get("text")]
            if self.revoked or any(_words(s) == _words(plan["confirm"]) for s in captions):
                return None
        if not _bound(state, packet, [*lines, button], [box, button["box"]]):
            return None
        return ("terminal" if terminal else "changed", text, button["id"], tuple(button["box"]))

    def observe(self, state, layout, plan, packet, prior, unique):
        value = self._read(state, packet, layout, plan, unique)
        if value is None and edit_intent.same_readings(prior, packet):
            packet = prior
            value = self._read(state, packet, layout, plan, unique)
        if value is None:
            self.last = self.verified = None
            return None
        seq, ms = packet[2:4]
        sample = (value, seq, ms)
        if self.last != sample:
            ok = (
                self.last
                and value == self.last[0]
                and self.last[1] < seq
                and self.last[2] < ms
                and state["ms"] - self.last[2] <= _PANEL_TTL_MS
            )
            self.verified = self.last[2] if ok else None
            self.last = sample
        return value if self.verified is not None and state["ms"] - self.verified <= _PANEL_TTL_MS else None

    def finish(self, value, speech, plan):
        """Public terminal instruction only. A later silent endpoint cannot renew it."""
        revision = getattr(speech, "revision", 0)
        if self.revoked or not speech.ready or value[0] != "terminal":
            return None
        _, text, target, box = value
        final = plan["finish"]
        return dict(
            uid=self.uid,
            request=final,
            option=final,
            action="finish",
            label=final,
            reason=f"The previous instruction was replaced by '{text}'. Only the instructed final control remains.",
            target=target,
            box=list(box),
            binding=dict(kind="terminal", confirmation=self.seq, revision=revision, status=text),
        )
