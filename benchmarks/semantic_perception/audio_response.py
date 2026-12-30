"""Gate a conditional response on a live sound comparison and an explicit screen phase."""

from __future__ import annotations

import re

_REFERENCE = re.compile(r"\b(?:listen|hear)\b.{0,38}\b(?:sample|reference|example)\b", re.I)
_MATCH = re.compile(r"\bpress\s+([a-z0-9]+)\b.+\b(?:full|complete|exact)\s+match\b", re.I)
_LEARNING = re.compile(
    r"(?:(?:listen(?: to)?|hear|learn|remember|playing) (?:a |the |new )?)?(?:sample|reference|example)(?: playing)?|listen",
    re.I,
)
_SEARCH = re.compile(r"(?:play|respond|match|search|detect|listening|perform|live)(?: now| active| in progress)?", re.I)
_INHIBIT = re.compile(
    r"\b(?:no (?:response|input|action)|do not (?:press|respond|act)|listen first|remember (?:the|these|this|a))\b",
    re.I,
)
_MONITOR = re.compile(
    r"\b(?:listen|watch|check|wait|search) for\b|\b(?:on|upon|when there is) (?:a |an |the )?(?:full |exact )?match\b",
    re.I,
)


def extract(text, bindings):
    if not _REFERENCE.search(text):
        return None
    lines = [s.strip() for s in re.split(r"[.!?\n;]", text) if _MATCH.search(s)]
    if len(lines) != 1 or re.search(r"\b(?:don't|don’t|never|not|unless|before|avoid)\b", lines[0], re.I):
        return None
    key = _MATCH.search(lines[0])[1]
    if re.search(r"\b(?:told|say|says|someone|asks|speaks|command|order)\b", lines[0], re.I):
        return None
    # A proposed speech example cannot override an explicit sound condition.
    valid = [e for e in bindings if key.casefold() == e["key"].casefold()]
    if len(valid) != 1:
        return None
    rule = dict(key=key, clause=lines[0])
    changes = re.findall(
        r"(?:^|[.!?;\n])\s*(?:once (?:play|monitoring|search|playback|activity) resumes,?\s+)?"
        r"(?:respond only to|follow only|monitor only|match only) the new ([a-z]+)\s*(?=[.!?]|$)", text, re.I
    )
    if len(changes) == 1 and re.search(r"\bnew (?:sample|reference|example)\b", text, re.I):
        rule["replacement"] = changes[0].casefold()
    return rule


def decide(decider, rule):
    menu = {
        "respond": "Respond once at the verified end of the matching sound.",
        "wait": "Wait for another observation when the reference or match is uncertain.",
    }
    result = decider.choose(
        rule["clause"]
        + " Conditional response only after a live comparison confirms a complete match during the response period.",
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


def phase_from_screen(state, replacement=None):
    kinds = set()
    for o in state["objects"]:
        if o.get("status") in {"ambiguous", "missing", "reappeared"}:
            continue
        phrase = " ".join(re.findall(r"[a-z]+", (o.get("text") or "").lower()))
        if _LEARNING.fullmatch(phrase) or _INHIBIT.search(phrase):
            kinds.add("learn")
        elif replacement and re.fullmatch(r"(?:follow|monitor|match) only the new " + re.escape(replacement), phrase):
            kinds.add("search")
        elif _SEARCH.fullmatch(phrase) or _MONITOR.search(phrase):
            kinds.add("search")
    return next(iter(kinds)) if len(kinds) == 1 else None


class Responses:
    def __init__(self, rule, decision, stream, log):
        self.rule = rule
        self.enabled = decision["selection"] == "respond" and not decision["review"]
        self.stream = stream
        self.log = log
        self.phase = "reset"
        self.last_end = -1
        self.had_reference = False
        self.replacement = None

    def observe(self, state, clock):
        if not self.enabled:
            return None
        t = clock()
        phase = phase_from_screen(state, self.replacement)
        if state["reset"] or state["phase"] == "baseline":
            self.stream.phase("reset", t)
            self.phase = "reset"
            self.had_reference = False
            self.replacement = None
            return None
        if not phase or t > state["expires_ms"]:
            return None
        if self.phase != phase:
            if phase == "search" and not self.had_reference:
                return None
            if phase == "learn":
                self.replacement = None
                if self.phase == "search" and any(
                    o.get("status") not in {"ambiguous", "missing", "reappeared"}
                    and re.search(
                        r"^\s*(?:listen to|hear|learn|remember) (?:a |the )?new (?:sample|example|reference)\b",
                        o.get("text") or "",
                        re.I,
                    )
                    for o in state["objects"]
                ):
                    self.replacement = self.rule.get("replacement")
            if not self.stream.phase(phase, t, clock=clock, expires_ms=state["expires_ms"]):
                self.phase = "reset"
                self.had_reference = False
                self.replacement = None
                self.log(event="sound_phase_rejected", seq=state["seq"], mode=phase)
                return None
            self.phase = phase
            self.had_reference = True
            self.log(event="sound_phase", seq=state["seq"], mode=phase)
        if phase != "search":
            return None
        result = self.stream.poll(t)
        if result and result["matched"] and result["start_ms"] > self.last_end and 0 <= t - result["end_ms"] <= 120:
            return result
        return None
