"""Verify a spoken return of control against previously visible, time-aligned captions."""

from __future__ import annotations

import re

if __package__:
    from . import edit_intent
    from .edit_successor import _bound
else:
    import edit_intent
    from edit_successor import _bound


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


class Handoff:
    """At most one return per pause. No operation survives the transition."""

    def __init__(self, state, speech):
        self.scope = _scope(state, speech)
        self.since = state["ms"]
        self.prev = self.confirmed = None
        self.last_sample = -1

    def ready(self, state, speech, sentence, packet, layout_fn):
        if not self.scope[0] or state.get("reset") or self.scope != _scope(state, speech):
            self.prev = self.confirmed = None
            return False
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
                match = self._observe(state, packet, layout_fn())
                if match:
                    if self.prev and self.prev[0] == match and 0 < stamp - self.prev[2] <= 1200:
                        self.confirmed = match, self.prev[2], stamp
                    self.prev = match, seq, stamp
        current = getattr(speech, "current", None)
        if current is None or current != sentence or not self.confirmed or current.onset_ms is None:
            return False
        (message, _, _), start, finish = self.confirmed
        return bool(
            self.since < current.onset_ms <= start < finish <= current.end_ms
            and 0 <= state["ms"] - current.end_ms <= 1200
            and state["ms"] - start <= 6000
            and _spoken(current.text) == message
        )

    def _observe(self, state, packet, layout):
        options = [(p, v) for p in layout["paragraphs"] if (v := _message(p["text"]))]
        if len(options) != 1 or options[0][0].get("region") is None:
            return None
        line, message = options[0]
        region = line["region"]
        panel = layout["regions"][region]
        peers = [p for p in layout["paragraphs"] if p.get("region") == region]
        labels = [p["text"] for p in peers if p is not line]
        if len(labels) > 1 or any(
            not re.fullmatch(r"[a-zA-Z]{2,22}", t) or _STOP.search(t) or not edit_intent._latest(t) for t in labels
        ):
            return None
        if _bound(state, packet, peers, [panel]):
            return message, tuple(panel), tuple(labels)
        return None
