"""Gate a conditional response on a live sound comparison and an explicit screen phase."""

from __future__ import annotations

import re
from collections import deque
from math import isfinite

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


def _phase_rows(state, replacement):
    for o in state["objects"]:
        phrase = " ".join(re.findall(r"[a-z]+", (o.get("text") or "").lower()))
        if _LEARNING.fullmatch(phrase) or _INHIBIT.search(phrase):
            yield "learn", o
        elif replacement and re.fullmatch(r"(?:follow|monitor|match) only the new " + re.escape(replacement), phrase):
            yield "search", o
        elif _SEARCH.fullmatch(phrase) or _MONITOR.search(phrase):
            yield "search", o


def _phase(rows):
    kinds = {kind for kind, o in rows if o.get("status") not in {"ambiguous", "missing", "reappeared"}}
    return next(iter(kinds)) if len(kinds) == 1 else None


def phase_from_screen(state, replacement=None):
    return _phase(_phase_rows(state, replacement))


class _SearchCapture:
    """Corroborate the first visible transition with this stream's own frame clock."""

    def __init__(self):
        self.source = self.last = None
        self.frames = deque(maxlen=96)

    @staticmethod
    def _direct(obj, source):
        # General instructions may describe a future response. Only a
        # stand-alone current phase label is a clock witness.
        status = " ".join(obj["text"].split()).strip(" .!")
        if not _SEARCH.fullmatch(status) or obj.get("status") not in {"observed", "tracked", "appeared"}:
            return None
        box = obj.get("box")
        if (
            not isinstance(box, (list, tuple)) or len(box) != 4
            or not all(type(x) is int for x in box)
            or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
        ):
            return None
        evidence = obj.get("evidence")
        if not isinstance(evidence, dict) or "moving_text" in evidence or "text_projection" in obj:
            return None
        receipt = evidence.get("text")
        if not isinstance(receipt, dict) or receipt.get("accepted", True) is not True:
            return None
        if (receipt.get("stream", source[0]), receipt.get("epoch", source[1])) != source:
            return None
        return receipt

    def observe(self, state, t, rows, phase, learning):
        source = state.get("stream"), state.get("epoch")
        seq, ms = state.get("seq"), state.get("ms")
        valid = (
            bool(source[0])
            and type(source[1]) is int
            and source[1] >= 0
            and type(seq) is int
            and seq >= 0
            and type(ms) in (int, float)
            and isfinite(ms)
            and 0 <= ms <= t
        )
        if not learning:
            self.frames.clear()
            self.source = source if valid and phase == "learn" else None
            self.last = seq, ms
            return None
        if not valid or self.source != source or seq != self.last[0] + 1 or not 0 < ms - self.last[1] <= 250:
            self.source = None
            return None
        self.last = seq, ms
        if phase == "learn":
            self.frames.clear()
        elif t <= state["expires_ms"]:
            self.frames.append((seq, ms))
        if not any(kind == "search" for kind, _ in rows):
            return None
        # Never retry the same transition with a later, more convenient stamp.
        self.source = None
        if phase != "search" or len(rows) != 1 or t > state["expires_ms"]:
            return None
        obj = rows[0][1]
        receipt = self._direct(obj, source)
        if not receipt:
            return None
        sample, capture = receipt.get("seq"), receipt.get("ms")
        since = obj.get("since")
        if (
            type(since) is not int
            or type(sample) is not int
            or not 0 <= since <= sample
            or type(capture) not in (int, float)
            or not 0 <= t - capture <= 1200
            or (sample, capture) not in self.frames
        ):
            return None
        return capture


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
        self._capture = _SearchCapture()

    def observe(self, state, clock):
        if not self.enabled:
            return None
        t = clock()
        rows = list(_phase_rows(state, self.replacement))
        phase = _phase(rows)
        if state["reset"] or state["phase"] == "baseline":
            self.stream.phase("reset", t)
            self.phase = "reset"
            self.had_reference = False
            self.replacement = None
            self._capture = _SearchCapture()
            return None
        capture = self._capture.observe(state, t, rows, phase, self.phase == "learn")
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
            bound = {} if capture is None else {"search_by_ms": capture}
            if not self.stream.phase(phase, t, clock=clock, expires_ms=state["expires_ms"], **bound):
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
