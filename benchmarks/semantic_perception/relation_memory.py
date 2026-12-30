"""Session-local facts with provenance and ordered natural-language amendments."""

from __future__ import annotations

from collections import deque
import re

from freefall.perception import speaker_icons
from freefall.perception.visual_records import field_icon, verify_icons

if __package__:
    from .local_planner import Request, _complete, loads
else:
    from local_planner import Request, _complete, loads

_EDIT = """Extract a change to stored associations from the latest spoken statement.
The visible subject tags were observed during speech. Use them only to disambiguate
first person or omitted subjects. Never supply an unobserved name.
Choose among the supplied operations. Swap applies only to two subjects.
Restore returns one subject to its initial value. Assign sets a newly stated
value. For assign copy the name of the requested item verbatim, without
articles, quantities, units, portion phrases or punctuation. Otherwise leave value empty. No inference from position.
Report unknown for negatives, unrelated speech, conflicting or unclear requests."""
_FIELDS = dict(
    operation={"enum": ["swap", "restore", "assign", "unknown"]},
    subjects=dict(type="array", maxItems=2, items=dict(type="string", maxLength=48)),
    value=dict(type="string", maxLength=64),
)
_SCHEMA = dict(type="object", properties=_FIELDS, required=list(_FIELDS), additionalProperties=False)
_ORIGINAL = re.compile(r"\b(?:original\w*|initial\w*|restore\w*|revert\w*|first)\b", re.I)
_RETURN = re.compile(
    r"\b(?:(?:go|change|switch|put|set|take|bring)\b.{0,30}\bback|return|restore|revert|reset)\b", re.I
)


def _operations(text, subjects):
    if len(subjects) == 2:
        return ["swap", "unknown"]
    if len(subjects) != 1:
        return ["unknown"]
    if _RETURN.search(text) and _ORIGINAL.search(text):
        return ["restore", "unknown"]
    if _ORIGINAL.search(text) or _RETURN.search(text):
        return ["restore", "assign", "unknown"]
    return ["assign", "unknown"]


def terms(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def _one_edit(a, b):
    """Candidate retrieval for alphabetic labels only. Never sufficient proof."""
    if a.isalpha() and b.count(" ") == 1:
        left, right = b.split(" ")
        return min(len(left), len(right)) >= 2 and left + right == a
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
    if not subjects or len(subjects) > 2:
        return None
    schema = dict(
        _SCHEMA,
        properties=dict(
            _FIELDS,
            operation={"enum": _operations(text, subjects)},
            subjects=dict(type="array", minItems=len(subjects), maxItems=len(subjects), items={"enum": list(subjects)}),
        ),
    )
    try:
        result = loads(_complete(Request("planner", payload, schema, _EDIT), 12))
        if isinstance(result, dict) and result.get("operation") == "assign":
            phrase = terms(result.get("value", ""))
            if phrase.count(" of ") == 1 and phrase in terms(text):
                question = dict(
                    type="object",
                    properties={"reading": {"enum": ["amount", "other", "unknown"]}},
                    required=["reading"],
                    additionalProperties=False,
                )
                meaning = loads(
                    _complete(
                        Request(
                            "planner",
                            dict(speech=text, phrase=phrase),
                            question,
                            "Classify the noun phrase in this utterance. Data only. Choose amount ONLY when the first noun "
                            "is a portion or unit of measure and the following words name the item requested. "
                            "Relationships, descriptions and ownership are other. If in doubt choose unknown.",
                        ),
                        10,
                    )
                )
                if meaning == {"reading": "amount"}:
                    result["quantity_phrase"] = phrase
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
    if kind not in _operations(text, subjects):
        return None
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


def _nested_name(record, answer):
    """A unique, complete complement of a quantified phrase, subject to a Pro decision."""
    if not record.get("complete") or answer.count(" of ") != 1:
        return None
    amount, name = answer.split(" of ")
    if not amount.isalpha() or not name or not all(t.isalpha() for t in name.split()):
        return None
    candidates = []
    for item in record["options"]:
        label = terms(item["text"])
        if not label or not item.get("stable"):
            return None
        if label == name:
            candidates.append(item)
        elif " " + name + " " in " " + label + " " or " " + label + " " in " " + answer + " ":
            return None
    if len(candidates) == 1:
        return candidates[0], dict(criterion="phrase_complement", observed_value=candidates[0]["text"])
    return None


class Memory:
    """Keep originals immutable and apply each finalized utterance at most once."""

    def __init__(self):
        self.original = {}
        self.current = {}
        self.icons = {}
        self.speakers = None
        self.seen_icons = deque(maxlen=40)
        self.phrases = set()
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
        self.speakers = None
        self.seen_icons.clear()
        self.phrases.clear()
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
        if image is not None and all(len(row.get("fields", ())) == 2 for row in rows):
            self.speakers = speaker_icons.learn(image, rows)
        self.since = ms
        return True

    def observe(self, state):
        for obj in state["objects"]:
            tag = terms(obj.get("text", ""))
            sample = obj.get("evidence", {}).get("text", {})
            if tag in self.original and "ms" in sample and 0 <= state["ms"] - sample["ms"] < 1800:
                self.seen.append((sample["ms"], tag))

    def sample_speaker(self, image, ms):
        if not self.speakers or (self.seen_icons and ms - self.seen_icons[-1][0] < 200):
            return None
        hit = speaker_icons.identify(image, self.speakers)
        key = terms(hit["key"]) if hit else None
        self.seen_icons.append((ms, key))
        return hit

    def subjects(self, sentence):
        if self.since is None or sentence.onset_ms is None or sentence.onset_ms < self.since:
            return ()
        tags = {key for stamp, key in self.seen if sentence.onset_ms - 450 <= stamp <= sentence.end_ms}
        names = {key for key in self.original if " " + key + " " in " " + terms(sentence.text) + " "}
        union = names or tags
        if not union and re.search(r"\b(?:i|mine|me|my)\b", sentence.text, re.I):
            # A single visible icon cannot attribute a voice. Require distinct
            # observations during the same speech interval in the listening view.
            hits = [
                (stamp, key) for stamp, key in self.seen_icons if key and sentence.onset_ms <= stamp <= sentence.end_ms
            ]
            if len(hits) >= 2 and len({key for _, key in hits}) == 1 and hits[-1][0] - hits[0][0] >= 200:
                key = hits[0][1]
                if key in self.original:
                    union = {key}
        return tuple(sorted(union)) if 0 < len(union) <= 2 else ()

    def interrupt(self, event):
        """Withdraw affected facts after an unfinished utterance. Never interpret its words."""
        uid, start, end = (event.get(k) for k in ("utterance_id", "t0_ms", "end_ms"))
        if (
            not self.current
            or type(uid) is not int
            or uid in self.inferred
            or type(start) not in (int, float)
            or type(end) not in (int, float)
            or not self.since <= start <= end
        ):
            return ()
        keys = {k for stamp, k in self.seen if start - 450 <= stamp <= end and k in self.original}
        keys.update(k for stamp, k in self.seen_icons if start <= stamp <= end and k in self.original)
        affected = tuple(sorted(keys or self.current))
        for k in affected:
            self.current[k] = None
        self.inferred.add(uid)
        self.revision += 1
        # Revoke pending work that started from the previous state.
        self.version += 1
        return affected

    def apply(self, version, utterance, subjects, result):
        if version != self.version or utterance.id in self.inferred or not utterance.final:
            return False
        if not subjects or not set(subjects).issubset(self.original):
            return False
        phrase = None
        if isinstance(result, dict) and "quantity_phrase" in result:
            result = result.copy()
            phrase = result.pop("quantity_phrase")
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
            if phrase == value:
                self.phrases.add(value)
        return True

    def query(self, record, *, image=None, objects=()):
        if record["kind"] != "options" or not record["stable"] or record["ambiguous"] or not record["query"]:
            return None
        # Layout stability describes only the named options. Even an exact
        # match is ambiguous if an unread alternative can name the same thing.
        if record.get("complete") is not True:
            return None
        options = record["options"]
        labels = [terms(o.get("text") or "") for o in options]
        if not labels or not all(labels) or len(set(labels)) != len(labels):
            return None
        if any(not o.get("stable") or not o.get("point") for o in options):
            return None
        key = terms(record["query"])
        answer = self.current.get(key)
        if not answer or key in self.answered:
            return None
        evidence = {}
        if answer in labels:
            hit = options[labels.index(answer)]
        else:
            result = _nested_name(record, answer) if answer in self.phrases else None
            result = result or _visual_option(image, objects, record, self.icons, answer)
            if result is None:
                return None
            hit, evidence = result
        return dict(
            key=key,
            value=answer,
            box=hit["box"],
            point=hit["point"],
            complete=True,
            version=self.version,
            revision=self.revision,
            **evidence,
        )
