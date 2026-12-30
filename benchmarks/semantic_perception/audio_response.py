"""Gate a conditional response on a live sound comparison and an explicit screen phase."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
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


def _same_site(a, b, overlap=0.7):
    for i in (0, 1):
        shared = min(a[i + 2], b[i + 2]) - max(a[i], b[i])
        if shared < overlap * max(a[i + 2] - a[i], b[i + 2] - b[i]):
            return False
    return True


def _phrase(obj):
    return " ".join(obj["text"].casefold().split()).rstrip(".!")


def _roles(words, learning):
    qualifier = (
        r"\b(?:never|avoid|stop|pause|wait|unless|if|when|until|after|before|once|then|later|"
        r"next|will|would|soon|while|tomorrow|without)\b"
    )
    if any(re.search(qualifier, line) for line in words):
        return False
    if learning:
        memory = r"(?:remember|memorize|learn) [\w -]+"
        inhibited = r"\b(?:no (?:response|input|action)|do not (?:press|respond|act))\b"
        return any(
            re.fullmatch(memory, line) and not re.search(inhibited, line)
            and re.search(inhibited, words[1 - i])
            for i, line in enumerate(words)
        )
    # A conditional match instruction is only context. It cannot stand in
    # for an immediate, independent request to monitor the current stream.
    if any(re.search(r"\b(?:no|not|first|only|and|or)\b", line) for line in words):
        return False
    request = r"(?:listen|watch|check|search) for (?:a|an|the|this|these|that|those)(?: [\w-]+){1,4}"
    condition = r"[\w-]+(?: [\w-]+){0,5} (?:on|upon) (?:a|an|the) (?:(?:full|exact|complete) )?match"
    return any(
        re.fullmatch(request, line) and not re.search(r"\b(?:on|upon|during|with|by)\b", line)
        and re.fullmatch(condition, words[1 - i])
        for i, line in enumerate(words)
    )


def _other_text(objects, rows, boxes):
    (l, y, r, _), (x, _, u, v) = boxes
    for obj in objects:
        if not obj.get("text") or any(obj is row for _, row in rows):
            continue
        box = obj.get("box")
        if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(type(n) is int for n in box):
            return True
        left, upper, right, bottom = box
        if left < max(r, u) and right > min(l, x) and upper < v and bottom > y:
            return True
    return False


@dataclass(frozen=True)
class _Pair:
    stamp: tuple
    seen: float
    words: tuple
    boxes: tuple

    def follows(self, other):
        return (
            other is not None
            and self.stamp[0] > other.stamp[0]
            and 0 < self.stamp[1] - other.stamp[1] <= 1200
            and all(_same_site(a, b) for a, b in zip(self.boxes, other.boxes))
        )

    def contains(self, obj):
        return any(
            _phrase(obj) == word and _same_site(obj["box"], box) for word, box in zip(self.words, self.boxes)
        )


class _SearchCapture:
    """Corroborate the first visible transition with this stream's own frame clock."""

    def __init__(self):
        self.source = self.last = None
        self.frames = deque(maxlen=96)
        self.previous = None
        self.confirmed = False
        self.last_learn = -1

    def _direct(self, obj, source):
        if obj.get("status") not in {"observed", "tracked", "appeared"}:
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
        sample, capture = receipt.get("seq"), receipt.get("ms")
        since = obj.get("since")
        if (
            type(since) is not int
            or type(sample) is not int
            or not 0 <= since <= sample
            or type(capture) not in (int, float)
            or (sample, capture) not in self.frames
        ):
            return None
        return sample, capture

    def _pair(self, state, t, rows, source, learning):
        if len(rows) != 2 and not (learning and len(rows) == 3):
            return None
        receipts = [(self._direct(o, source), o) for _, o in rows]
        if any(stamp is None or type(o.get("id")) is not int for stamp, o in receipts):
            return None
        receipts.sort(key=lambda r: r[0], reverse=True)
        (stamp, a), (second, b) = receipts[:2]
        if stamp != second or a.get("id") == b.get("id") or not 0 <= t - stamp[1] <= 1200:
            return None
        if len(receipts) == 3:
            # An older identical reading at the same site is not a third
            # instruction or a second independent confirmation.
            older, duplicate = receipts[-1]
            if older >= stamp or sum(
                _phrase(o) == _phrase(duplicate) and _same_site(o["box"], duplicate["box"], 0.8) for o in (a, b)
            ) != 1:
                return None
        ordered = sorted((a, b), key=lambda o: o["box"][1])
        words = tuple(map(_phrase, ordered))
        if not _roles(words, learning):
            return None
        boxes = tuple(tuple(o["box"]) for o in ordered)
        (l, y, r, d), (x, top, u, v) = boxes
        if not 0 <= top - d <= 1.5 * max(d - y, v - top) or min(r, u) - max(l, x) < 0.8 * min(r - l, u - x):
            return None
        if _other_text(state["objects"], rows, boxes):
            return None
        return _Pair(stamp, t, words, boxes)

    def _learning(self, state, t, rows, source):
        pair = self._pair(state, t, rows, source, True) if t <= state["expires_ms"] else None
        old = self.previous
        if not pair:
            self.confirmed = False
            # Retain a previous read only for comparison with a later
            # complete batch. No contradictory text may bridge that gap.
            if old and (
                _other_text(state["objects"], rows, old.boxes)
                or any(not self._direct(obj, source) or not old.contains(obj) for _, obj in rows)
            ):
                self.previous = None
        elif old is None or pair.stamp != old.stamp:
            self.confirmed = pair.follows(old) and pair.words == old.words
            self.previous = pair
        elif pair.words != old.words or not all(_same_site(a, b) for a, b in zip(pair.boxes, old.boxes)):
            self.previous = None
            self.confirmed = False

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
            self.previous = None
            self.confirmed = False
            self.last_learn = seq
            self.source = source if valid and phase == "learn" else None
            self.last = seq, ms
            return None
        if not valid or self.source != source or seq != self.last[0] + 1 or not 0 < ms - self.last[1] <= 250:
            self.source = None
            return None
        self.last = seq, ms
        if t <= state["expires_ms"]:
            self.frames.append((seq, ms))
        if phase == "learn":
            self.last_learn = seq
            self._learning(state, t, rows, source)
        elif not rows and self.previous and _other_text(state["objects"], rows, self.previous.boxes):
            self.previous = None
            self.confirmed = False
        if not any(kind == "search" for kind, _ in rows):
            return None
        # Never retry the same transition with a later, more convenient stamp.
        self.source = None
        if phase != "search" or t > state["expires_ms"]:
            return None
        if len(rows) == 1 and _SEARCH.fullmatch(_phrase(rows[0][1])):
            stamp = self._direct(rows[0][1], source)
        elif self.confirmed and self.previous and 0 < t - self.previous.seen <= 1200:
            pair = self._pair(state, t, rows, source, False)
            stamp = pair.stamp if pair and pair.follows(self.previous) else None
        else:
            return None
        if stamp and stamp[0] > self.last_learn and 0 <= t - stamp[1] <= 1200:
            return stamp[1]
        return None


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
