"""Session-local facts with provenance and ordered natural-language amendments."""

from __future__ import annotations

from collections import deque
import re

from freefall.perception.visual_records import field_icon, verify_icons

if __package__:
    from .local_planner import Request, _complete, loads
else:
    from local_planner import Request, _complete, loads

_EDIT = """Extract a change to stored associations from the latest spoken statement.
The visible subject tags were observed during speech. Use them only to disambiguate
first person or omitted subjects. Never supply an unobserved name.
Operation: swap two current values, restore an original value, assign a newly stated
value, or unknown. For assign copy the requested short value verbatim, without
articles, quantities, units or punctuation. Otherwise leave value empty. No inference from position.
Report unknown for negatives, unrelated speech, conflicting or unclear requests."""
_FIELDS = dict(
    operation={"enum": ["swap", "restore", "assign", "unknown"]},
    subjects=dict(type="array", maxItems=2, items=dict(type="string", maxLength=48)),
    value=dict(type="string", maxLength=64),
)
_SCHEMA = dict(type="object", properties=_FIELDS, required=list(_FIELDS), additionalProperties=False)


def terms(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def _one_edit(a, b):
    """Candidate retrieval for alphabetic labels only. Never sufficient proof."""
    if not a.isalpha() or not b.isalpha() or min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = sorted((a, b), key=len)
    i = next((i for i, x in enumerate(short) if long[i] != x), len(short))
    return short[i:] == long[i + 1 :]


def _examples(image, rows):
    values = [terms(row["value"]) for row in rows]
    if image is None or len(values) != len(set(values)):
        return {}
    icons = {}
    for row, value in zip(rows, values):
        fields = row.get("fields", ())
        if len(fields) != 2 or not row.get("stable") or any(f.get("ambiguous") for f in fields):
            return {}
        icon = field_icon(image, row["box"], [f["box"] for f in fields], 1)
        if icon is None:
            return {}
        icons[value] = icon
    return icons


def _visual_option(image, objects, record, icons, answer):
    if image is None or answer not in icons or not record.get("complete"):
        return None
    options = record["options"]
    labels = [terms(o["text"]) for o in options]
    if len(set(labels)) != len(labels) or not all(labels):
        return None
    near = [i for i, label in enumerate(labels) if _one_edit(answer, label)]
    if len(near) != 1 or labels[near[0]] in icons:
        return None
    target = near[0]
    if any(_one_edit(other, labels[target]) for other in icons if other != answer):
        return None
    by_id = {o["id"]: o for o in objects if o.get("text")}
    visible = []
    for opt in options:
        ids = opt.get("text_ids", ())
        if not opt.get("stable") or not opt.get("point") or not ids or any(i not in by_id for i in ids):
            return None
        boxes = [by_id[i]["box"] for i in ids]
        x, y, r, b = zip(*boxes)
        visible.append(field_icon(image, opt["box"], [[min(x), min(y), max(r), max(b)]], 0))
    proof = verify_icons(list(icons.values()), visible, list(icons).index(answer), target)
    if not proof:
        return None
    return options[target], dict(observed_value=labels[target], criterion="visual_and_text", visual=proof)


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
        self.icons = {}
        self.version = 0
        self.revision = 0
        self.seen = deque(maxlen=240)
        self.inferred = set()
        self.answered = set()
        self.since = None

    def clear(self):
        self.original = {}
        self.current = {}
        self.icons = {}
        self.version += 1
        self.revision = 0
        self.seen.clear()
        self.answered.clear()
        self.since = None

    def learn(self, rows, ms, *, image=None):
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
        self.icons = _examples(image, rows)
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

    def query(self, record, *, image=None, objects=()):
        if record["kind"] != "options" or not record["stable"] or record["ambiguous"] or not record["query"]:
            return None
        key = terms(record["query"])
        answer = self.current.get(key)
        if not answer or key in self.answered:
            return None
        candidates = [o for o in record["options"] if terms(o["text"]) == answer]
        evidence = {}
        if len(candidates) == 1:
            hit = candidates[0]
        elif not candidates:
            result = _visual_option(image, objects, record, self.icons, answer)
            if result is None:
                return None
            hit, evidence = result
        else:
            return None
        if not hit["point"] or not hit["stable"]:
            return None
        return dict(
            key=key,
            value=answer,
            box=hit["box"],
            point=hit["point"],
            version=self.version,
            revision=self.revision,
            **evidence,
        )
