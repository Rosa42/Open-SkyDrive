"""Local, untrusted transcription-to-table proposals with source checks.

Only a confirmed utterance is accepted. The caller owns the visible labels
and the lifetime of the result. No conversation state or cell data is kept.
"""

from __future__ import annotations

import re

if __package__:
    from . import local_planner
else:
    import local_planner


_PROMPT = """A language parser proposes candidate table edits. Validate each group
against the confirmed utterance and instructions. For a supported group, copy
the entire group from candidate. Otherwise use []. Do not add any other values.
Reject a negated or ambiguous edit. Numeric words and digits are equivalent.
copy is batch transfer, assign is a row-specific numeric change, sum is a column total."""


def _schema(rows, columns, evidence):
    """The grammar exposes only supported sets, or an abstention for each."""
    copied, assignments, totals, _ = evidence

    def permitted(values):
        return {"enum": [values, []]} if values else {"const": []}

    props = dict(
        copy=permitted([s for i, s in enumerate(columns) if f"colref{i}" in copied]),
        assign=permitted(
            [
                dict(row_label=r, column_label=c, value=assignments[f"rowref{i}", f"colref{j}"])
                for i, r in enumerate(rows)
                for j, c in enumerate(columns)
                if (f"rowref{i}", f"colref{j}") in assignments
            ]
        ),
        sum=permitted([s for i, s in enumerate(columns) if f"colref{i}" in totals]),
    )
    return dict(type="object", properties=props, required=list(props), additionalProperties=False)


_SMALL = {
    s: i
    for i, s in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    )
}
_TENS = {s: 10 * i for i, s in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"thousand": 1000, "million": 1000000, "billion": 1000000000, "trillion": 1000000000000}
_ATOM = r"(?:" + "|".join([*_SMALL, *_TENS, *_SCALES, "hundred"]) + r")"
_NUMBER = re.compile(r"(?<![\w.])(?:[0-9]+(?:,[0-9]{3})*|" + _ATOM + r"(?:[ -]+(?:and[ -]+)?" + _ATOM + r")*)(?!\w)")


def _part(words):
    """Parse one group below a thousand, rejecting incomplete phrases."""
    base = 0
    if len(words) >= 2 and words[1] == "hundred" and 1 <= _SMALL.get(words[0], 0) <= 9:
        base = _SMALL[words[0]] * 100
        words = words[2:]
        if not words:
            return base
        if words[0] == "and":
            words = words[1:]
    if len(words) == 1:
        rest = _SMALL.get(words[0], _TENS.get(words[0]))
    elif len(words) == 2 and words[0] in _TENS and 1 <= _SMALL.get(words[1], 0) <= 9:
        rest = _TENS[words[0]] + _SMALL[words[1]]
    else:
        return None
    return None if rest is None or (not rest and base) else base + rest


def _number(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 96:
        return None
    text = " ".join(text.lower().split())
    if re.fullmatch(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", text):
        digits = text.replace(",", "")
        return digits if len(digits) <= 16 else None
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+)*", text):
        return None
    words = text.replace("-", " ").split()
    if len(words) <= 16 and all(w in _SMALL and _SMALL[w] < 10 for w in words):
        return "".join(str(_SMALL[w]) for w in words)
    total, previous, start = 0, 10**15, 0
    for i, w in enumerate(words):
        if w not in _SCALES:
            continue
        part = _part(words[start:i])
        if not part or _SCALES[w] >= previous:
            return None
        previous = _SCALES[w]
        total += part * previous
        start = i + 1
    rest = words[start:]
    if not rest:
        return str(total)
    if total and rest[0] == "and":
        rest = rest[1:]
    final = _part(rest)
    if final is None or (total and not final):
        return None
    return str(total + final)


# Generic display abbreviations. Only expand when all parts of the visible
# label can be accounted for, never by a preferred column or task vocabulary.
_ALIASES = {
    "avg": "average",
    "qty": "quantity",
    "pct": "percent",
    "num": "number",
    "cnt": "count",
    "max": "maximum",
    "min": "minimum",
    "amt": "amount",
    "std": "standard",
    "dev": "deviation",
}
_UNITS = {
    "second": ("sec", "secs", "seconds"),
    "minute": ("min", "mins", "minutes"),
    "hour": ("hr", "hrs", "hours"),
    "millisecond": ("ms", "milliseconds"),
    "kilogram": ("kg", "kilograms"),
    "gram": ("grams",),
    "meter": ("meters", "metres", "metre"),
    "kilometer": ("km", "kilometers", "kilometres"),
    "liter": ("litres", "liters", "litre"),
    "percent": ("pct", "percentage"),
    "byte": ("bytes",),
}
_UNIT = {w: unit for unit, names in _UNITS.items() for w in (unit, *names)}
_WORD = re.compile(r"[a-z]+|[0-9]+")
_COLUMN = re.compile(r"\bcolref[0-9]+\b")
_ROW = re.compile(r"\browref[0-9]+\b")
_QUALIFIER = re.compile(r"\b(?:units?|in|using|use|number of|enter|record|express|measured|as)\b")


def _norm(text):
    return " ".join(text.lower().replace("’", "'").split())


def _canonical(word):
    if word in _UNIT or word in _ALIASES:
        return _UNIT.get(word, _ALIASES.get(word))
    if len(word) >= 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("xes", "ches", "shes", "sses")):
        return word[:-2]
    if len(word) >= 4 and word.endswith("s") and not word.endswith(("us", "is", "ss")):
        return word[:-1]
    return word


def _tokens(label, columns=False):
    words = _WORD.findall(_norm(label))
    if not columns:
        return tuple(words)
    return tuple(_canonical(w) for w in words)


def _registry(labels, columns):
    if not isinstance(labels, list) or len(labels) > 96:
        return None
    result = {}
    for i, label in enumerate(labels):
        if not isinstance(label, str) or not 0 < len(label) <= 96 or not label.isprintable():
            return None
        key = _tokens(label, columns)
        if not key or key in result:
            return None
        result[key] = ("colref" if columns else "rowref") + str(i)
    return result


def _mark(text, rows, cols):
    """Anchor exact names and unambiguous expansions to source spans."""
    text = _norm(text)
    if _COLUMN.search(text) or _ROW.search(text):
        return None
    tokens = list(_WORD.finditer(text))
    plain = tuple(m.group() for m in tokens)
    canonical = tuple(_canonical(w) for w in plain)
    offers = []
    for names, source in ((rows, plain), (cols, canonical)):
        for key, code in names.items():
            n = len(key)
            for i, word in enumerate(source):
                if word != key[0]:
                    continue
                if names is rows and n == 1 and _TOTAL.fullmatch(word) and (not i or plain[i - 1] != "row"):
                    # A visible summary row does not turn an aggregation verb
                    # into a reference to that row.
                    continue
                if source[i : i + n] == key:
                    end = i + n - 1
                elif names is cols and n >= 2 and key[-1] in _UNITS and source[i : i + n - 1] == key[:-1]:
                    # A spoken unit can follow the measure's full name or be
                    # supplied explicitly in the next short clarification.
                    end = i + n - 2
                    tail = text[tokens[end].end() :]
                    parts = re.split(r"[.!?;]", tail, maxsplit=2)
                    scope = parts[0]
                    if len(parts) > 1 and _QUALIFIER.search(parts[1]):
                        scope += " " + parts[1]
                    units = {_UNIT[w] for w in _WORD.findall(scope)[:24] if w in _UNIT}
                    if units != {key[-1]} or not _QUALIFIER.search(scope):
                        continue
                else:
                    continue
                start, stop = tokens[i].start(), tokens[end].end()
                if re.search(r"[!?;]", text[start:stop]):
                    continue
                offers.append((start, stop, code))
    accepted = []
    for left, right, code in sorted(offers, key=lambda x: -(x[1] - x[0])):
        overlaps = [(a, b) for a, b, _ in accepted if min(b, right) > max(a, left)]
        if any((a, b) == (left, right) or left < a or right > b for a, b in overlaps):
            return None
        if not overlaps:
            accepted.append((left, right, code))
    for left, right, code in sorted(accepted, reverse=True):
        text = text[:left] + " " + code + " " + text[right:]
    return _norm(text)


_TOTAL = re.compile(r"\b(?:totals?|totaling|totalling|summ?ing|sums?|tally|add(?:ing)? up|sum of)\b")
_GLOBAL_SUM = re.compile(r"\b(?:requested|specified|selected|copied|these|those|both|them|their|all the requested)\b")
_BULK = re.compile(
    r"\b(?:copy|record|enter|transfer|transcribe|fill|populate|include|put|write|place|input|add|list|bring|capture|type|need|show|use)\b"
)
_SET = re.compile(
    r"\b(?:set|make|correct|change|update|put|write|assign|enter|replace|adjust|switch|increase|reduce|use|type|should be|needs? to be|is now)\b"
)
_DENY = re.compile(
    r"\b(?:never|without|avoid|skip|ignore|exclude|leave|omit|except|untouched|unchanged|intact|alone|cannot|mustn't|don't|can't|do not|must not|not to|no changes?|no need|no updates?|no more)\b"
    r"|\b(?:keep|retain)\b.*\b(?:as[ -]is|as it is|the same|unaltered|fixed)\b"
)
_UNSAFE = re.compile(
    r"\b(?:unless|example|suppose|hypothetically|imagine|if|either|or|possibly|maybe|might|instead of changing|cancel|wait until)\b"
)
_CORRECTION = re.compile(r"\b(?:actually|correction|sorry|i meant?|i mean|rather|make that|change that to|no,?)\b")
_BAD_NUMBER = re.compile(
    r"[=+*/%]|(?<![a-z])[-−]|[0-9]\.[0-9]|\b(?:negative|minus|plus|point|times|half|quarter|double|twice|by|subtract|divide|multiply|highest|lowest|largest|smallest|maximum|minimum|more|less|higher|lower|above|below|additional|greater|than|percent|increase by|decrease by)\b"
)
_CLAUSE = re.compile(
    r"[!?;\n]+|(?<![0-9])\.+|\.(?![0-9])|"
    r"(?:,\s*|\s+but\s+)(?=not\s+(?:the\s+)?colref[0-9]+\b)|"
    r"(?:,\s*|\s+)(?:(?:and|then|but|now|however)\s+)+(?:please\s+)?(?=(?:copy|record|enter|transfer|fill|add|make|change|update|set|put|include|leave|keep|do|don't|never|sum|total|tally|ignore|skip|actually|instead)\b)|"
    r",\s*(?=(?:leave|keep|don't|do not|never|sum|total|make|set|change|update|copy|fill|ignore|skip)\b)"
)


def _clauses(text):
    parts = []
    prefix = ""
    for raw in _CLAUSE.split(text):
        line = raw.strip(" :,")
        if not line:
            continue
        if _CORRECTION.fullmatch(line):
            prefix = line + " "
            continue
        parts.append(prefix + line)
        prefix = ""
    if prefix:
        parts.append("cancel")
    return parts


# An ASR final can omit the stop before a column-specific prohibition.
# Require the entire marked utterance to be two independent imperatives.
_BULK_HOLD = re.compile(
    r"(?P<request>(?:(?:could|would|can|will) you )?(?:please )?"
    r"(?P<verb>copy|transfer|transcribe|record|enter|put|place|write) (?:the )?"
    r"colref\d+(?: and (?:the )?colref\d+)*"
    r"(?: for (?:each|every) [a-z]+)?"
    r"(?P<destination> (?:in|into|to|onto) (?:the|our|this|a|an) (?:[a-z]+ )?"
    r"(?:table|grid|sheet|worksheet|spreadsheet|form|ledger|report|summary|register))?) "
    r"(?P<hold>leave (?:the )?(?P<locked>colref\d+)(?: column)? "
    r"(?:alone|untouched|unchanged|intact)(?: for now| for the moment)?)[.!?]?"
)


def _spoken_clauses(text):
    pair = _BULK_HOLD.fullmatch(text)
    if pair:
        request = pair["request"]
        columns = _COLUMN.findall(request)
        if (
            (pair["destination"] or pair["verb"] not in ("put", "place"))
            and len(set(columns)) == len(columns)
            and pair["locked"] not in columns
            and not any(pattern.search(request) for pattern in (_UNSAFE, _CORRECTION, _DENY, _NUMBER, _TOTAL))
            and not re.search(r"\b(?:not|only|when|unless|before|after|until|instead|quoted?)\b", request)
        ):
            return [request, pair["hold"]]
    return _clauses(text)


def vetoes(utterance, columns):
    """Withdraw pending operations before considering any newly supported ones."""
    labels = list(columns)
    registry = _registry(labels, True)
    tagged = _mark(utterance, {}, registry) if registry else None
    if tagged is None:
        return None
    locked, no_total = set(), set()
    for line in _spoken_clauses(tagged):
        if _DENY.search(line) or re.search(r"\bnot\s+(?:the\s+)?colref[0-9]+", line):
            names = {labels[int(code[6:])] for code in _COLUMN.findall(line)}
            if _TOTAL.search(line):
                no_total.update(names or labels)
            elif names:
                locked.update(names)
            else:
                return None
    return locked, no_total | locked


def _literal(clause):
    if _BAD_NUMBER.search(clause) or re.search(r"\b(?:increase|reduce)\b", clause) and not re.search(r"\bto\b", clause):
        return None
    matches = list(_NUMBER.finditer(clause))
    verb = _SET.search(clause)
    if matches and verb and matches[-1].end() <= verb.start():
        return None
    if len(matches) == 1 and not re.search(r"\bnot\b", clause):
        return _number(matches[0].group())
    if len(matches) != 2:
        return None
    first, last = matches
    before = clause[: first.start()]
    between = clause[first.end() : last.start()]
    if re.search(r"\b(?:instead of|not|rather than)\b", between):
        return _number(first.group())
    if (
        _CORRECTION.search(between)
        or re.search(r"\b(?:from|replace|not)\b", before)
        and re.search(r"\b(?:to|with|but|instead)\b", between)
    ):
        return _number(last.group())
    return None


def _evidence(instructions, speech):
    """Independent source constraints on untrusted model candidates."""
    locked = set()
    no_total = set()
    named_totals = set()
    permitted = None
    suppress_totals = False
    guide_all = False
    spoken_all = False
    explicit_totals = set()
    if _UNSAFE.search(speech) or re.search(
        r"\b(?:ignore|disregard|override)\b.*\b(?:instructions?|rules?|prompt)\b", speech
    ):
        return None
    for line in _clauses(instructions):
        cols = set(_COLUMN.findall(line))
        if _DENY.search(line):
            if _TOTAL.search(line):
                no_total.update(cols)
                suppress_totals |= not cols
            elif cols and not re.search(r"\bother\s+colref[0-9]+", line):
                locked.update(cols)
            elif not cols and re.search(
                r"\b(?:edit|modify|fill|enter|change|type|transcribe|update|copy|speech|spoken)\b",
                # A prohibition on changing application settings remains in
                # force. It has no bearing on a distinct table entry.
                re.sub(
                    r"\b(?:change|edit|modify|update)\s+(?:the\s+)?(?:settings|preferences|configuration)\b", "", line
                ),
            ):
                return None
        elif _TOTAL.search(line) and not _UNSAFE.search(re.split(r"\b(?:using|via|with)\b", line, maxsplit=1)[0]):
            if _GLOBAL_SUM.search(line):
                guide_all = True
            named_totals.update(cols)
        elif cols and re.search(r"\bonly\b", line) and (_BULK.search(line) or _SET.search(line)):
            permitted = cols if permitted is None else permitted & cols

    copy = set()
    assignments = {}
    paused = set()
    previous = None
    for line in _spoken_clauses(speech):
        columns = set(_COLUMN.findall(line))
        rows = set(_ROW.findall(line))
        correction = bool(_CORRECTION.search(line))
        if _UNSAFE.search(line):
            if columns or "cancel" in line:
                return None
            previous = None
            continue
        if _DENY.search(line) or re.search(r"\bnot\s+(?:the\s+)?colref[0-9]+", line):
            if _TOTAL.search(line):
                no_total.update(columns)
                suppress_totals |= not columns
                previous = None
                continue
            if not columns and (previous or _SET.search(line) or _BULK.search(line) or _TOTAL.search(line)):
                return None
            if re.search(r"\b(?:for now|for the moment|yet|until later)\b", line):
                paused.update(columns)
            else:
                locked.update(columns)
            copy.difference_update(columns)
            explicit_totals.difference_update(columns)
            assignments = {k: v for k, v in assignments.items() if k[1] not in columns}
            previous = None
            continue
        if permitted is not None and columns - permitted:
            return None
        if _TOTAL.search(line):
            if columns:
                explicit_totals.update(columns - (locked | paused))
            elif _GLOBAL_SUM.search(line):
                spoken_all = True
            else:
                return None
            previous = None
            continue
        if correction and previous:
            rows = rows or {previous[0]}
            columns = columns or {previous[1]}
        if not columns or columns & locked:
            previous = None
            continue
        if rows and (_SET.search(line) or correction and previous):
            value = _literal(line)
            if len(rows) != 1 or len(columns) != 1 or value is None:
                return None
            key = (next(iter(rows)), next(iter(columns)))
            if key in assignments and assignments[key] != value and not correction:
                return None
            if correction and previous and key != previous:
                assignments.pop(previous, None)
            assignments[key] = value
            previous = key
        elif not rows and _BULK.search(line) and not _NUMBER.search(line):
            copy.update(columns)
            previous = None
        else:
            previous = None
    if spoken_all:
        if not copy:
            return None
        explicit_totals.update(copy)
    if explicit_totals and (suppress_totals or explicit_totals & no_total):
        return None
    # Static guidance alone cannot identify an editable summary cell.
    guided = set() if suppress_totals or explicit_totals else (copy if guide_all else named_totals & copy) - no_total
    return copy, assignments, explicit_totals, guided


def _checked(data, rows, columns, evidence):
    if (
        not isinstance(data, dict)
        or set(data) != {"copy", "assign", "sum"}
        or not all(isinstance(v, list) for v in data.values())
    ):
        return None
    copied, assignments, totals, guided = evidence
    by_column = {label: "colref" + str(i) for i, label in enumerate(columns)}
    by_row = {label: "rowref" + str(i) for i, label in enumerate(rows)}
    for kind, allowed in (("copy", copied), ("sum", totals)):
        names = data[kind]
        if (
            len(names) > len(columns)
            or not all(isinstance(v, str) and by_column.get(v) in allowed for v in names)
            or len(names) != len(set(names))
        ):
            return None
    changes = []
    seen = set()
    if len(data["assign"]) > 32:
        return None
    for row in data["assign"]:
        if (
            not isinstance(row, dict)
            or set(row) != {"row_label", "column_label", "value"}
            or not all(isinstance(s, str) for s in row.values())
        ):
            return None
        key = by_row.get(row["row_label"]), by_column.get(row["column_label"])
        value = _number(row["value"])
        if value is None or key in seen or assignments.get(key) != value:
            return None
        seen.add(key)
        changes.append({**row, "value": value})
    if not any(data.values()):
        return None
    # A declined group could contain a correction to an older request.
    if seen != set(assignments) or {by_column[name] for name in data["copy"]} != copied:
        return None
    if {by_column[name] for name in data["sum"]} != totals:
        return None
    result = dict(copy=data["copy"], assign=changes, sum=data["sum"])
    optional = [name for name in data["copy"] if by_column[name] in guided]
    if optional:
        result["sum_if_present"] = optional
    return result


_EXTREME = re.compile(r"\b(highest|most|greatest|largest|maximum|fewest|lowest|smallest|least|minimum)\s+(colref\d+)\b")
_ARITHMETIC = re.compile(r"\b(add|subtract|increase|raise|decrease|reduce|lower)\b")


def _ranked_request(static, speech, labels):
    """Parse a unique extreme and a single, explicit integer delta. Never choose a row here."""
    matches = list(_EXTREME.finditer(speech))
    ops = list(_ARITHMETIC.finditer(speech))
    if len(matches) != 1 or len(ops) != 1 or _ROW.search(speech):
        return None
    if (
        _DENY.search(re.sub(r"\bunchanged(?=\s+colref\d+\b)", "original", speech))
        or _UNSAFE.search(speech)
        or _CORRECTION.search(speech)
        or re.search(
            r"\b(not|cancel|ignore|instead|except|all|every|percent|second|last|first|either|both|after|before|above|below|under|over|than)\b|[%+*/=]",
            speech,
        )
    ):
        return None
    extremum, op = matches[0], ops[0]
    direction, source = extremum.groups()
    verb = op[1]
    tail = speech[op.end() :].strip(" ,.!?")
    label = r"(?:(?:its|their|the|that row's) )?(colref\d+)"
    if verb in ("add", "subtract"):
        joiner = " to " if verb == "add" else " from "
        target = re.fullmatch(r"(.+?)" + joiner + label, tail)
        if not target:
            return None
        literal, dest = target.groups()
    else:
        target = re.fullmatch(label + r" by (.+)", tail)
        if not target:
            return None
        dest, literal = target.groups()
    amount = _number(literal)
    if not amount or not 0 < int(amount) < 10**11 or source == dest or extremum.end() > op.start():
        return None
    prefix = speech[: extremum.start()]
    filters = re.findall(r"\b(?:original|unchanged|unmodified)\s+(colref\d+)\b", prefix)
    if filters != [dest] or _COLUMN.findall(speech) != [dest, source, dest]:
        return None
    # Only the stated unchanged-value filter is supported. Additional row
    # selectors, alternate scopes or more than one operation require review.
    clean = _COLUMN.sub(" ", speech[: op.start()])
    allowed = set(
        "please look at consider among the rows entries items records with that still have their its an original unchanged unmodified value values find select choose pick identify one row entry item record and then for".split()
    )
    allowed.add(direction)
    if set(_WORD.findall(clean)) - allowed or re.search(r"\d", clean):
        return None
    for clause in _clauses(static):
        cols = set(_COLUMN.findall(clause))
        if _DENY.search(clause) and dest in cols and not re.search(r"\bother\s+" + dest + r"\b", clause):
            return None
        if cols and dest not in cols and re.search(r"\bonly\b", clause):
            return None
        if (
            _DENY.search(clause)
            and not cols
            and re.search(r"\b(edit|type|write|modify|fill|update|speech|spoken)\b", clause)
        ):
            return None
    return dict(
        rank_by=labels[int(source[6:])],
        extreme="max" if direction in {"highest", "most", "greatest", "largest", "maximum"} else "min",
        column=labels[int(dest[6:])],
        delta=int(amount) * (1 if verb in {"add", "increase", "raise"} else -1),
        unchanged_only=True,
    )


def _approve_ranked(instructions, utterance, candidate):
    if not candidate:
        return None
    schema = dict(
        type="object", properties={"approve": {"type": "boolean"}}, required=["approve"], additionalProperties=False
    )
    context = dict(instructions=instructions, utterance=utterance, candidate=candidate)
    prompt = (
        "Check a proposed interpretation of a spoken table edit. Approve only if it matches all instructions, "
        "one superlative, one signed delta and a restriction to rows with an unchanged destination. "
        "max means greatest, min means smallest. Do not infer missing conditions. Only return approve."
    )
    try:
        reply = local_planner.loads(
            local_planner._complete(local_planner.Request("planner", context, schema, prompt), 25)
        )
    except (TypeError, ValueError, RuntimeError, OSError):
        return None
    if isinstance(reply, dict) and set(reply) == {"approve"} and reply["approve"] is True:
        return dict(ranked=candidate)
    return None


def extract(instructions, utterance, row_labels, column_labels):
    """Validate a local schema-constrained proposal against one final passage."""
    if not all(isinstance(s, str) and 0 < len(s.strip()) and len(s) <= 8192 for s in (instructions, utterance)):
        return None
    rows = _registry(row_labels, False)
    columns = _registry(column_labels, True)
    if rows is None or not columns:
        return None
    static = _mark(instructions, {}, columns)
    speech = _mark(utterance, rows, columns)
    if static is None or speech is None or not _COLUMN.search(speech):
        return None
    if _EXTREME.search(speech):
        return _approve_ranked(instructions, utterance, _ranked_request(static, speech, column_labels))
    evidence = _evidence(static, speech)
    if not evidence or not any(evidence):
        return None
    schema = _schema(row_labels, column_labels, evidence)
    candidate = {k: s.get("enum", [[]])[0] for k, s in schema["properties"].items()}
    context = dict(
        instructions=instructions,
        utterance=utterance,
        row_labels=row_labels,
        column_labels=column_labels,
        candidate=candidate,
    )
    req = local_planner.Request("planner", context, schema, _PROMPT)
    try:
        result = local_planner.loads(local_planner._complete(req, 25))
        return _checked(result, row_labels, column_labels, evidence)
    except (TypeError, ValueError, RuntimeError, OSError):
        return None
