"""Session-local facts with provenance and ordered natural-language amendments."""

from __future__ import annotations

from collections import deque
import re

if __package__:
    from .local_planner import Request, _complete, loads
else:
    from local_planner import Request, _complete, loads

_EDIT = """Extract a change to stored associations from the latest spoken statement.
The visible subject tags were observed during speech. Use them only to disambiguate
first person or omitted subjects. Never supply an unobserved name.
Operation: swap two current values, restore an original value, assign a newly stated
value, or unknown. For assign copy the requested short value verbatim, without
articles or punctuation. Otherwise leave value empty. No inference from position.
Report unknown for negatives, unrelated speech, conflicting or unclear requests."""
_FIELDS = dict(
    operation={"enum": ["swap", "restore", "assign", "unknown"]},
    subjects=dict(type="array", maxItems=2, items=dict(type="string", maxLength=48)),
    value=dict(type="string", maxLength=64),
)
_SCHEMA = dict(type="object", properties=_FIELDS, required=list(_FIELDS), additionalProperties=False)


def terms(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def extract(text):
    lines = re.split(r"[.!?\n]", text)

    def find(*patterns):
        for line in lines:
            if not re.search(r"\b(?:never|avoid|not|without|unless)\b", line, re.I) and all(
                re.search(p, line, re.I) for p in patterns
            ):
                return line.strip()
        return ""

    read = find(r"\b(?:memorize|remember|learn|record)\b", r"\b(?:pairs?|associations?|mapping|correspondence)\b")
    answer = find(r"\b(?:choose|select|click|tap|pick)\b")
    match = find(r"\b(?:choose|select|click|tap|pick)\b", r"\bmatch(?:ing|es)?\b")
    if not read or not answer:
        return None
    commands = [
        s.strip()
        for s in lines
        if re.search(r"\b(?:choose|select|tap|pick|click)\b", s, re.I)
        and not re.search(r"\b(?:start|never|avoid|not|without|unless)\b", s, re.I)
    ]
    return dict(read=read, answer=commands[-1], match=match) if commands else None


def interpret(text, subjects):
    """Inference receives only this utterance and already grounded subject tags."""
    payload = dict(speech=text, subjects=list(subjects))
    try:
        result = loads(_complete(Request("planner", payload, _SCHEMA, _EDIT), 12))
    except (ValueError, TimeoutError):
        return None
    return result


def patch(text, subjects, op):
    if not isinstance(op, dict) or op.keys() != _FIELDS.keys():
        return None
    if not isinstance(op["subjects"], list) or not all(isinstance(s, str) for s in op["subjects"]):
        return None
    named = [terms(name) for name in op["subjects"]]
    if len(set(named)) != len(named) or set(named) != set(subjects):
        return None
    if not isinstance(op["value"], str) or re.search(r"\b(?:not|never|don't|don’t|cancel|ignore)\b", text, re.I):
        return None
    kind = op["operation"]
    value = terms(op["value"])
    if kind == "assign" and len(named) == 1 and value and " " + value + " " in " " + terms(text) + " ":
        return kind, named, value
    if (
        kind == "swap"
        and len(named) == 2
        and not value
        and re.search(r"\b(?:swap|exchange|switch|trade)\w*\b", text, re.I)
    ):
        return kind, named, None
    if (
        kind == "restore"
        and len(named) == 1
        and not value
        and re.search(r"\b(?:original\w*|first|initial\w*|restore\w*|back)\b", text, re.I)
    ):
        return kind, named, None
    return None


class Memory:
    """Keep originals immutable and apply each finalized utterance at most once."""

    def __init__(self):
        self.original = {}
        self.current = {}
        self.version = 0
        self.revision = 0
        self.seen = deque(maxlen=240)
        self.inferred = set()
        self.answered = set()
        self.since = None

    def clear(self):
        self.original = {}
        self.current = {}
        self.version += 1
        self.revision = 0
        self.seen.clear()
        self.answered.clear()
        self.since = None

    def learn(self, rows, ms):
        data = {terms(r["key"]): terms(r["value"]) for r in rows}
        if len(data) != len(rows) or len(data) < 2 or not all(data) or not all(data.values()):
            return False
        if not set(data).isdisjoint(data.values()):
            return False
        if self.original == data:
            return False
        self.clear()
        self.original = data
        self.current = data.copy()
        self.since = ms
        return True

    def observe(self, state):
        for obj in state["objects"]:
            tag = terms(obj.get("text", ""))
            sample = obj.get("evidence", {}).get("text", {})
            if tag in self.original and "ms" in sample and 0 <= state["ms"] - sample["ms"] < 1800:
                self.seen.append((sample["ms"], tag))

    def subjects(self, sentence):
        if self.since is None or sentence.onset_ms is None or sentence.onset_ms < self.since:
            return ()
        tags = {key for stamp, key in self.seen if sentence.onset_ms - 450 <= stamp <= sentence.end_ms}
        names = {key for key in self.original if " " + key + " " in " " + terms(sentence.text) + " "}
        union = names or tags
        return tuple(sorted(union)) if 0 < len(union) <= 2 else ()

    def apply(self, version, utterance, subjects, result):
        if version != self.version or utterance.id in self.inferred or not utterance.final:
            return False
        if not subjects or not set(subjects).issubset(self.original):
            return False
        amendment = patch(utterance.text, subjects, result)
        self.inferred.add(utterance.id)
        self.revision += 1
        if not amendment:
            for key in subjects:
                self.current[key] = None
            return False
        kind, named, value = amendment
        if kind == "swap":
            a, b = named
            self.current[a], self.current[b] = self.current[b], self.current[a]
        elif kind == "restore":
            self.current[named[0]] = self.original[named[0]]
        else:
            self.current[named[0]] = value
        return True

    def query(self, record):
        if record["kind"] != "options" or not record["stable"] or record["ambiguous"] or not record["query"]:
            return None
        key = terms(record["query"])
        answer = self.current.get(key)
        if not answer or key in self.answered:
            return None
        candidates = [o for o in record["options"] if terms(o["text"]) == answer]
        if len(candidates) != 1:
            return None
        hit = candidates[0]
        if not hit["point"] or not hit["stable"]:
            return None
        return dict(
            key=key, value=answer, box=hit["box"], point=hit["point"], version=self.version, revision=self.revision
        )
