"""One immediate response to a live, observed contact with an individually labeled control."""

from __future__ import annotations

import re

from freefall.perception.crossings import CrossingStream


def requirement(text):
    lines = re.split(r"[.!?\n]", text)
    rules = [
        line.strip()
        for line in lines
        if re.search(r"\b(?:reach\w*|arriv\w*|touch\w*|cross\w*|contact\w*)\b", line, re.I)
        and re.search(r"\b(?:press|tap|click)\b", line, re.I)
        and re.search(r"\b(?:letter|label|key|number|digit)s?\b", line, re.I)
        and not re.search(r"\b(?:not|avoid|never|until|before|unless|don't)\b", line, re.I)
    ]
    return rules[0] if len(rules) == 1 else None


def decide(decider, clause):
    menu = {
        "respond": "Press the matching visible label once when contact is observed",
        "wait": "Wait without responding if the target is not uniquely identified",
    }
    result = decider.choose(
        "Conditional instruction: "
        + clause
        + " Only a verified arrival at a uniquely labeled visible target qualifies.",
        menu,
    )
    return dict(
        menu=menu,
        selection=result.choice,
        review=result.needs_review,
        confidence=result.confidence,
        route=result.route,
        sonic_ms=round(result.latency_ms, 2),
    )


class Contacts:
    def __init__(self, decision, log):
        self.enabled = decision["selection"] == "respond" and not decision["review"]
        self.stream = CrossingStream(max_gap_ms=250)
        self.log = log
        self.sent = set()

    def propose(self, image, state, clock):
        if not self.enabled:
            return None
        data = self.stream.feed(image, state)
        if not data["events"] or data["reset"] or not state["ms"] <= clock() <= state["expires_ms"]:
            return None
        arrivals = []
        for event in data["events"]:
            if (
                event["kind"] != "arrived"
                or event["confidence"] < 0.45
                or event["overlap"] <= 0
                or not re.fullmatch("[a-zA-Z0-9]", event["text"])
            ):
                continue
            sites = [s for s in data["targets"] if s["text"].casefold() == event["text"].casefold()]
            if len(sites) != 1 or sites[0]["source"] != "outline" or sites[0]["id"] != event["target_id"]:
                continue
            if (state["epoch"], event["track_id"]) not in self.sent:
                arrivals.append(event)
        self.log(event="contacts", seq=state["seq"], targets=len(data["targets"]), arrivals=len(arrivals))
        if len(arrivals) != 1:
            return None
        hit = arrivals[0]
        return dict(identity=(state["epoch"], hit["track_id"]), value=hit["text"].lower(), box=hit["target_box"])
