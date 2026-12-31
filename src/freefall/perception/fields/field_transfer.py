"""Transfer or amend visible numeric fields with an independent readback.

Names and values are dynamic. Only the current source grid and confirmed
speech supply data. A coordinate never identifies a row across requests.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import partial

from freefall.perception.table_grid import analyze_table

from . import copy_observation, field_pause, spoken_fields, grid_recheck
from . import numeric_text as _numeric
from .field_recovery import expectation
from .panel_reception import Reception

_ENTRY = re.compile(
    r"\b(?:click|select|choose)\b.+\bcell\b.+\b(?:type|enter|input)\b.+\b(?:number|numeric|value)\b.+\b(?:press|hit)\s+enter\b",
    re.I,
)
_NEG = re.compile(r"\b(?:not|do not|don't|don’t|never|avoid|unless|until)\b", re.I)
_SUBMIT = re.compile(r"^(submit|send|finish)\s+after\s+(?:the\s+)?(\w+)$", re.I)
_TOTAL = re.compile(r"(?:grand )?(?:total|sum|subtotal)s?", re.I)
_DIGITS = re.compile(r"(?:0|[1-9]\d{0,10})(?:\.\d{1,5})?", re.ASCII)
_ARITHMETIC = re.compile(r"=SUM\(([A-Z]{1,2})([1-9]\d{0,3}):\1([1-9]\d{0,3})\)", re.ASCII)


def extract(text):
    # A later prohibition revokes a positive clause. Never silently drop it.
    if any(
        _NEG.search(s) and re.search(r"\b(?:submit|send|finish|type|enter|input|click)\b", s, re.I)
        for s in re.split(r"[.!?;\n]", text)
    ):
        return None
    lines = [s.strip() for s in re.split(r"[.!?;\n]", text) if not _NEG.search(s)]
    entry = [s for s in lines if _ENTRY.search(s)]
    if len(entry) != 1:
        return None
    ends = [m.groups() for s in lines if (m := _SUBMIT.fullmatch(s))]
    return dict(
        action=entry[0],
        finish=ends[0] if len(ends) == 1 else None,
        finish_instruction=next((s for s in lines if _SUBMIT.fullmatch(s)), "") if len(ends) == 1 else "",
        sums=any(re.search(r"\bsum\b", s, re.I) for s in lines),
    )


def safe_number(text):
    return isinstance(text, str) and bool(_DIGITS.fullmatch(text) or _ARITHMETIC.fullmatch(text))


def get_fields(grid):
    if grid["reason"] != "observed" or grid["ambiguous"] or not grid["header_cols"] or not grid["header_rows"]:
        return {}
    raw = [c for c in grid["cells"] if not c["header"] and c["row_label"] and c["column_label"]]
    counts = Counter((c["row_label"].casefold(), c["column_label"].casefold()) for c in raw)
    if not counts or any(n != 1 for n in counts.values()):
        return {}
    return {(c["row_label"], c["column_label"]): c for c in raw if not c["ambiguous"]}


def outside(objects, box):
    x, y, r, b = box
    result = []
    for obj in objects:
        if not obj.get("text") or obj.get("status") in {"ambiguous", "missing", "reappeared"}:
            continue
        l, t, u, v = obj["box"]
        if l >= r or u <= x or v <= y or t >= b:
            result.append(obj)
    return result


def current_text(state):
    """Only one OCR publication may describe a table and its source."""

    def seq(o):
        return o.get("evidence", {}).get("text", {}).get("seq", -1)

    latest = max((seq(o) for o in state["objects"] if o.get("text")), default=-1)
    return dict(state, objects=[o for o in state["objects"] if not o.get("text") or seq(o) == latest])


def _anchors(grid, rows, cols):
    """Text at measured header sites only provides evidence that the panel is still present."""
    wanted = [label.casefold() for label in rows + cols]
    if len(set(wanted)) != len(wanted):
        return ()
    cells = [c for c in grid["cells"] if c["header"] and not c["ambiguous"]]
    labels = [(c["text"].casefold(), tuple(c["box"])) for c in cells if c["text"].casefold() in wanted]
    return tuple(labels) if Counter(name for name, _ in labels) == Counter(wanted) else ()


def _same_panel(anchors, objects):
    if not anchors:
        return False
    for name, (x, y, r, b) in anchors:
        here = []
        for obj in objects:
            if not obj.get("text") or obj.get("status") in ("ambiguous", "missing", "reappeared"):
                continue
            l, t, u, v = obj["box"]
            if x < (l + u) / 2 < r and y < (t + v) / 2 < b:
                here.append(obj["text"].casefold())
        if here != [name]:
            return False
    return True


def _spoken_rows(voice, rows, cols, external):
    """Use a second spelling only if spoken literally and corroborated by an independent table."""
    from freefall.perception.aligned_values import locate

    supported = {}
    for hit in locate(external, rows, cols):
        alias = hit.get("observed_row")
        if alias and hit["confidence"] >= 0.8 and re.search(r"\b" + re.escape(alias) + r"\b", voice, re.I):
            supported.setdefault((hit["row_label"], alias), set()).add(hit["column_label"])
    substitutions = {name: alias for (name, alias), keys in supported.items() if len(keys) >= 2}
    chosen = [substitutions.get(r, r) for r in rows]
    return chosen if len({s.casefold() for s in chosen}) == len(rows) else rows


def _sum_formula(cells, tot):
    """Require separate outer sheet indices and inner labels at every site."""
    if not cells or not _TOTAL.fullmatch(tot.get("row_label", "")):
        return None
    indices = []
    letter = None
    for cell in [*cells, tot]:
        column = cell.get("column_labels") or []
        row = cell.get("row_labels") or []
        if (
            cell.get("ambiguous")
            or cell.get("header")
            or type(cell.get("col")) is not int
            or type(cell.get("row")) is not int
            or cell["col"] != tot.get("col")
            or cell.get("column_label") != tot.get("column_label")
            or not isinstance(column, (list, tuple))
            or len(column) < 2
            or not isinstance(row, (list, tuple))
            or len(row) < 2
            or not column[-1]
            or column[-1] != cell.get("column_label")
            or not row[-1]
            or row[-1] != cell.get("row_label")
            or not re.fullmatch("[A-Z]{1,2}", str(column[0]))
            or not re.fullmatch("[1-9][0-9]{0,3}", str(row[0]))
            or letter is not None
            and letter != column[0]
        ):
            return None
        letter = column[0]
        if cell is not tot:
            value = (cell.get("text") or "").strip()
            if _TOTAL.fullmatch(row[-1]) or cell.get("entry") or not _DIGITS.fullmatch(_numeric(value)):
                return None
            if "," in value and not re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", value):
                return None
        indices.append((cell["row"], int(row[0])))
    ordered = sorted(indices[:-1]) + [indices[-1]]
    if any(y != x + 1 or j != i + 1 for (x, i), (y, j) in zip(ordered, ordered[1:])):
        return None
    return f"=SUM({letter}{ordered[0][1]}:{letter}{ordered[-2][1]})"


def decision_input(plan, offer):
    """The same text is used for speculative encoding and for a fresh decision."""
    kind = offer["kind"]
    label = offer["column"] if kind != "finish" else offer["label"]
    descriptions = {
        "copy": (
            "The same row and column identify exactly one readable source and one empty destination.",
            "Copy the observed number into the matching row of " + label + " and confirm with Enter",
        ),
        "refresh": (
            "The current entry is our previously verified value. Its unique matching source has changed and the speaker requested the latest values.",
            "Update the previously verified entry in " + label + " with the new number and confirm with Enter",
        ),
        "assign": (
            "The spoken correction gives the exact new value, row and column. The destination is visible.",
            "Enter the requested value into the named field in " + label + " and confirm with Enter",
        ),
        "adjust": (
            "A unique row meets the comparison and still has its original value. " + offer.get("calculation", ""),
            "Apply the requested adjustment to the selected row of " + label + " and confirm with Enter",
        ),
        "sum": (
            "The named column is filled. Its visible total cell is blank and the cell references are verified.",
            "Enter the formula for the visible total of " + label + " and confirm with Enter",
        ),
    }
    if kind == "finish":
        subject = plan["finish"][1]
        prompt = (
            f"Instruction: {offer['utterance']}.\nCurrent status: {offer['status']}. "
            f"All {offer['count']} required entries have been verified on screen. "
            f"The {label} button is visible."
        )
        menu = {
            "apply": f"Click {label} to submit the verified form after the {subject} ended",
            "wait": f"Wait because the {subject} is still active or required entries are incomplete",
        }
    else:
        fact, action = descriptions[kind]
        fact += f" Current row: {offer['row']}. Proposed {label}: {offer['value']}."
        menu = {"apply": action, "wait": "Wait if the request, displayed numbers or destination remain unclear"}
        prompt = plan["action"] + "\n" + offer["utterance"] + "\n" + fact
    return prompt, menu


def choose(decider, plan, offer):
    prompt, menu = decision_input(plan, offer)
    result = decider.choose(prompt, menu)
    return dict(
        menu=menu,
        selection=result.choice,
        review=result.needs_review,
        confidence=result.confidence,
        route=result.route,
        sonic_ms=round(result.latency_ms, 2),
    )


def _roster(fingerprint):
    return tuple(frozenset(x.casefold() for x in axis) for axis in fingerprint)


def _addresses(targets):
    return frozenset((row.casefold(), column.casefold()) for row, column in targets)


class Transfer:
    _panel_checks = (get_fields, _same_panel, _anchors)

    _measure = staticmethod(analyze_table)
    _expectation = staticmethod(expectation)
    _speech_rows = staticmethod(_spoken_rows)

    def __init__(self, instructions, plan, log, *, complete):
        """Use a task-local complete(context, schema, prompt) returning a decoded proposal."""
        if not callable(complete):
            raise TypeError("complete must be callable")
        self._extract = partial(spoken_fields.extract, complete=complete)
        self.instructions = instructions
        self.plan = plan
        self.log = log
        self.since = 0
        self.version = 0
        self.handled = set()
        # Session-local, negative evidence only. It can never authorize
        # a refresh, identify a panel, or replace a current readback.
        self.prior_writes = set()
        self.interrupted = set()
        self.fingerprint = None
        self.audio_generation = None
        self.forecast_enabled = False
        self.on_retire = None
        self._clear()

    def _retire(self, reason, state, grid=None):
        """Expose the last state before invalidation, without retaining its contents."""
        if self.on_retire and (
            self.targets or self.sums or self.comparison or self.sent or self.pending or self.deferred or self.requests
        ):
            self.on_retire(reason, state, grid)
        self._clear()
        self.since = state["ms"]

    def _clear(self):
        self.forecast = None
        if self.fingerprint and not self.committed:
            # Negative evidence only. A later, short instruction must not
            # make a half-completed worksheet appear ready for submission.
            scope = _roster(self.fingerprint)
            if self.pending or self.deferred or self.overflow or self.unresolved or self.comparison or self.sums:
                self.interrupted.add((scope, None))
            elif self.targets:
                self.interrupted.add((scope, _addresses(self.targets)))
        self.version += 1
        self.preview = self.dispatched = self.recovery = None
        self._copy_start = self._copy_first = None
        self._projection = None
        self.panel = self.paused_panel = None
        self._reception = None
        self.revalidating = False
        self.pending = None
        self.deferred = {}
        self.anchors = ()
        self.overflow = False
        self.targets = {}
        self.sums = {}
        self.sent = set()
        self.written = {}
        self.unresolved = False
        self.committed = False
        self.verified = set()
        self.fingerprint = None
        self.previous = None
        self.last_grid = None
        self.requests = 0
        self.last_signature = None
        self.baseline = {}
        self.prior_values = {}
        self.uncertain_originals = set()
        self.comparison = None

    def _remember(self, fields):
        """Keep original nonempty readings confirmed twice before any local write."""
        current = {}
        for key, field in fields.items():
            if key in self.written or key in self.baseline or field["entry"]:
                continue
            value = _numeric(field["text"])
            if re.fullmatch(r"0|[1-9][0-9]{0,10}", value):
                current[key] = value
                if self.prior_values.get(key) == value:
                    if (key[0].casefold(), key[1].casefold(), value) in self.prior_writes:
                        self.uncertain_originals.add(key)
                    elif key not in self.uncertain_originals:
                        self.baseline[key] = value
        self.prior_values = current

    def _rank(self, fields, rows, values, counts):
        """No ranking over a partial view or a stale set of original values."""
        spec, voice, roster = self.comparison
        col, by = spec["column"], spec["rank_by"]
        if frozenset(r for r in rows if not _TOTAL.fullmatch(r)) != roster:
            return None
        candidates = {}
        for row in roster:
            key = row, col
            if key not in self.baseline or key not in fields:
                return None
            if key in self.targets:
                kind, _, value = self.targets[key]
                if kind not in ("assign", "adjust") or _numeric(fields[key]["text"]) != value:
                    return None
                continue
            if key in self.written:
                return None
            visible = _numeric(fields[key]["text"])
            if fields[key]["entry"] or not _DIGITS.fullmatch(visible):
                return None
            if self.baseline[key] != visible:
                continue
            source = row, by
            count = counts[source]
            score = values.get(source, "")
            if count != 1 or not re.fullmatch(r"0|[1-9][0-9]{0,10}", score) or source not in fields:
                return None
            reading = fields[source]
            if not reading["entry"] and _numeric(reading["text"]) != score:
                return None
            candidates[row] = int(score)
        if not candidates:
            return None
        pivot = (max if spec["extreme"] == "max" else min)(candidates.values())
        rows = [r for r, value in candidates.items() if value == pivot]
        if len(rows) != 1:
            return None
        key = rows[0], col
        original = int(self.baseline[key])
        result = str(original + spec["delta"])
        if not safe_number(result):
            return None
        fact = f"{rows[0]} has {spec['extreme']} {by} of {pivot}. {col}: {original} {spec['delta']:+d} = {result}."
        return key, ("adjust", voice, result), fact

    def _withdraw(self, sentence, reason):
        # Keep the dispatch ledger and subsequent utterances. Neither an
        # earlier assignment nor its cached approval survives uncertainty.
        self.version += 1
        self.previous = self.preview = self.dispatched = self.early_copy = None
        self.targets.clear()
        self.sums.clear()
        self.unresolved = True
        self.comparison = None
        self.log(event="field_withdrawn", uid=sentence.id, reason=reason, version=self.version)

    def _update(self, result, sentence, rows, cols):
        if result and result.get("ranked"):
            spec = result["ranked"]
            roster = frozenset(r for r in rows if not _TOTAL.fullmatch(r))
            if (
                self.comparison
                or self.unresolved
                or not roster
                or spec.get("column") not in cols
                or spec.get("rank_by") not in cols
                or spec["column"] == spec["rank_by"]
                or spec.get("extreme") not in ("max", "min")
                or spec.get("unchanged_only") is not True
                or type(spec.get("delta")) is not int
                or not 0 < abs(spec["delta"]) < 10**11
            ):
                return self._withdraw(sentence, "comparison")
            self.comparison = (spec, sentence, roster)
            self.log(event="field_comparison", uid=sentence.id, comparison=spec)
            return
        if not result or not any(result.get(key) for key in ("copy", "sum", "assign")):
            return self._withdraw(sentence, "unresolved")
        restrictions = spoken_fields.vetoes(sentence.text, cols)
        if restrictions is None:
            return self._withdraw(sentence, "scope")
        locked, no_total = restrictions
        if locked or no_total:
            self.version += 1
            self.previous = self.preview = self.dispatched = self.early_copy = None
            self.targets = {k: v for k, v in self.targets.items() if k[1] not in locked}
            self.sums = {k: v for k, v in self.sums.items() if k not in no_total}
            if self.comparison and self.comparison[0]["column"] in locked:
                self.comparison = None
        for name in result.get("copy", []):
            if name not in cols:
                return self._withdraw(sentence, "copy")
            for row in rows:
                if not _TOTAL.fullmatch(row):
                    self.targets[row, name] = ("copy", sentence, None)
        # A direct request narrows the general guidance. Once a summary
        # row has been observed, a partial re-read must not waive it.
        explicit = result.get("sum", [])
        if explicit:
            self.sums = {k: v for k, v in self.sums.items() if v["explicit"]}
        indirect = result.get("sum_if_present", []) if not any(v["explicit"] for v in self.sums.values()) else []
        for name in explicit or indirect:
            if name not in cols or not self.plan["sums"]:
                return self._withdraw(sentence, "sum")
            old = self.sums.get(name)
            roster = frozenset(r for r in rows if not _TOTAL.fullmatch(r))
            self.sums[name] = dict(
                voice=sentence,
                explicit=bool(explicit),
                roster=roster | (old["roster"] if old else frozenset()),
                observed=any(_TOTAL.fullmatch(r) for r in rows) or bool(old and old["observed"]),
            )
        for patch in result.get("assign", []):
            row, name, value = patch["row_label"], patch["column_label"], patch["value"]
            if row in rows and name in cols and not _TOTAL.fullmatch(row) and _DIGITS.fullmatch(value):
                self.targets[row, name] = ("assign", sentence, value)
            else:
                return self._withdraw(sentence, "assignment")
        self.requests += 1
        self.log(event="field_request", uid=sentence.id, change=result, version=self.version)

    def _collect(self, speech):
        for sentence in speech.sentences:
            if not sentence.final or sentence.id in self.handled or sentence.end_ms < self.since:
                continue
            if len(self.deferred) >= 32 and sentence.id not in self.deferred:
                self.overflow = True
                self.deferred.clear()
                self.log(event="field_backlog_overflow", version=self.version)
                return
            self.deferred[sentence.id] = sentence

    def _hear(self, speech, workers, rows, cols, external=()):
        self._collect(speech)
        if not hasattr(self, "_read_ahead"):
            from .field_precompute import ReadAhead

            self._read_ahead = ReadAhead()
        speculative = self._read_ahead.inspect(self, speech, workers, rows, cols, external, self._speech_rows)
        if speculative is self._read_ahead.WAIT:
            return False
        if speculative is not None:
            sentence = self.deferred.pop(speech.current.id)
            self.handled.add(sentence.id)
            self.pending = speculative, sentence, rows, cols, rows
        if self.overflow:
            return False
        if self.pending:
            future, voice, r, c, spoken_rows = self.pending
            if not future.done():
                return False
            self.pending = None
            try:
                result = future.result()
            except (TimeoutError, ValueError) as e:
                self._withdraw(voice, "error")
                self.log(event="field_error", error=type(e).__name__)
            else:
                if speculative is not None and not self._read_ahead.matches(result, self.instructions, voice, r, c):
                    result = None
                if speculative is not None and result:
                    self.log(event="field_precomputed", uid=voice.id, seq=self.panel.seq)
                if result and spoken_rows != r:
                    names = dict(zip(spoken_rows, r, strict=True))
                    for entry in result.get("assign", ()):
                        entry["row_label"] = names.get(entry["row_label"], entry["row_label"])
                    self.log(event="field_alias", uid=voice.id, observed=spoken_rows, targets=r)
                self._update(result, voice, r, c)
        if self.deferred:
            sentence = self.deferred.pop(min(self.deferred))
            self.handled.add(sentence.id)
            spoken_rows = self._speech_rows(sentence.text, rows, cols, external)
            self.pending = (
                workers.submit(self._extract, self.instructions, sentence.text, spoken_rows, cols),
                sentence,
                rows,
                cols,
                spoken_rows,
            )
            return False
        return speech.ready

    def _finish(self, external, count):
        if (
            not self.plan["finish"]
            or self.committed
            or not self.targets
            or self.unresolved
            or self.uncertain_originals - self.targets.keys()
        ):
            return None
        if self.fingerprint and self.interrupted:
            rows, columns = _roster(self.fingerprint)
            current = _addresses(self.targets)
            for (names, labels), missing in self.interrupted:
                if missing is not None and missing <= current:
                    continue
                # A partial read can hide addresses. Extra headers do not
                # establish a new form if a requested address still exists.
                if rows <= names and columns <= labels:
                    return None
                if missing is None:
                    # Unknown scope can involve any shared data cell. A
                    # generic summary row alone cannot identify a form.
                    if columns & labels and any(not _TOTAL.fullmatch(row) for row in rows & names):
                        return None
                elif any(row in rows and col in columns for row, col in missing):
                    return None
        label, subject = self.plan["finish"]
        statuses = {
            o["text"].strip()
            for o in external
            if re.fullmatch(
                re.escape(subject) + r"\s*(?:ended|finished|complete|completed|over)", o["text"].strip(), re.I
            )
        }
        active = re.compile(
            r"\b" + re.escape(subject) + r"\s+(?:is\s+)?(?:active|ongoing|in progress|pending|not\b|resumed)", re.I
        )
        if count < 1 or len(statuses) != 1 or any(active.search(o["text"]) for o in external):
            return None
        buttons = [o for o in external if re.sub("[^a-zA-Z ]", "", o["text"]).strip().casefold() == label.casefold()]
        if len(buttons) != 1:
            return None
        x, y, r, b = buttons[0]["box"]
        return dict(
            kind="finish",
            label=label,
            utterance=self.plan.get("finish_instruction") or f"{label} after the {subject}",
            status=statuses.pop(),
            count=count,
            box=[x, y, r, b],
            point=[(x + r) // 2, (y + b) // 2],
            token=("finish", self.version),
        )

    def _match(self, fields, rows, cols, external, *, probe=False, _source=None, _seen=None, _skip=None):
        from freefall.perception.aligned_values import locate

        seen = locate(external, rows, cols) if _seen is None else _seen
        unique = Counter((v["row_label"], v["column_label"]) for v in seen)
        values = {(v["row_label"], v["column_label"]): _numeric(v["value"]) for v in seen if v["confidence"] >= 0.8}
        work = dict(self.targets)
        calculation = ""
        complete = True
        if self.comparison:
            resolved = self._rank(fields, rows, values, unique)
            if resolved:
                target, work_item, calculation = resolved
                work[target] = work_item
            else:
                complete = False
        totals = [r for r in rows if _TOTAL.fullmatch(r)]
        body = [r for r in rows if not _TOTAL.fullmatch(r)]
        # A later, explicit total also requests the inputs it depends on.
        # This ranks *existing* copy work only. Never infer an edit or
        # substitute the calculation's utterance for the original permission.
        prerequisites = {
            col: rule["voice"].id
            for col, rule in self.sums.items()
            if rule["explicit"]
            and not self.unresolved
            and len(totals) == 1
            and body
            and frozenset(body) == rule["roster"]
            and all((r, col) in fields for r in rows)
        }

        def priority(task):
            (_, column), (op, voice, _) = task
            latest = max(voice.id, prerequisites.get(column, voice.id)) if op == "copy" else voice.id
            return op == "sum", op not in ("assign", "adjust"), -latest, -voice.id

        for col, rule in () if probe else self.sums.items():
            rule["observed"] |= bool(totals)
            if not rule["explicit"] and not rule["observed"]:
                continue
            if (
                self.unresolved
                or len(totals) != 1
                or not body
                or frozenset(body) != rule["roster"]
                or any((r, col) not in fields for r in rows)
                # Wait for any narrower spoken instruction before using a default.
                or not rule["explicit"]
                and self.plan["finish"]
                and not self._finish(external, len(work))
            ):
                complete = False
                continue
            target = totals[0], col
            formula = _sum_formula([fields[r, col] for r in body], fields[target])
            work[target] = ("sum", rule["voice"], formula)
        for key, (kind, sentence, amount) in sorted(work.items(), key=priority):
            if kind == "sum" and not complete:
                continue
            if key not in fields:
                complete = False
                continue
            row, col = key
            cell = fields[key]
            text = _numeric(cell["text"])
            if kind == "copy":
                amount = values.get(key) if unique[key] == 1 else None
            if not amount or not safe_number(amount):
                complete = False
                continue
            token = kind, row, col, amount, sentence.id
            if probe and token == _skip:
                continue
            confirmed = text == amount
            if kind == "sum" and token in self.sent:
                nums = [_numeric(c["text"]) for (r, k), c in fields.items() if k == col and r != row]
                confirmed = confirmed or bool(
                    nums and all(n.isdecimal() for n in nums) and str(sum(map(int, nums))) == text
                )
            if confirmed:
                if not probe and token not in self.verified:
                    self.verified.add(token)
                    self.log(event="field_verified", token=token, dispatched=token in self.sent)
                continue
            complete = False
            last = self.written.get(key)
            if token in self.sent or (last and last[-1] == sentence.id):
                continue
            if not cell["entry"]:
                if not _DIGITS.fullmatch(text):
                    continue
                if (
                    kind == "copy"
                    and last in self.verified
                    and last[3] == text
                    and last[-1] < sentence.id
                    and re.search(r"\b(?:latest|refresh|updated|newest|revised)\b", sentence.text, re.I)
                ):
                    kind = "refresh"
                elif kind not in ("assign", "adjust") or kind == "adjust" and not self.comparison:
                    continue
            if probe and kind != "copy":
                return None
            if _source is not None and kind == "copy":
                _source.extend(v for v in seen if (v["row_label"], v["column_label"]) == key)
            return dict(
                kind=kind,
                row=row,
                column=col,
                value=amount,
                token=token,
                voice=sentence.id,
                utterance=sentence.text[:220],
                box=cell["box"],
                point=cell["center"],
                **({"calculation": calculation} if kind == "adjust" else {}),
            )
        return self._finish(external, len(work)) if complete and not probe else None

    def _forecast(self, image, state, speech, grid, fields, proposal, sources, stable, seen):
        """Project only independently observed text. No assumed writes or model choices."""
        observation = copy_observation._view(self, image, state, speech, grid, fields, proposal, sources)
        if not observation:
            return None
        self.forecast_stamp = observation.stamp
        keys = ("kind", "row", "column", "value", "voice", "utterance")
        current = {key: proposal[key] for key in keys}
        following = None
        if stable:
            rows, cols = self.fingerprint
            hits = []
            # Skip the current token only in this probe. The normal matcher
            # still owns priority, readbacks, and all updates to sent/verified.
            item = self._match(
                fields, list(rows), list(cols), (), probe=True, _source=hits, _seen=seen, _skip=proposal["token"]
            )
            next_view = item and copy_observation._view(self, image, state, speech, grid, fields, item, hits)
            if next_view and next_view.stamp == observation.stamp:
                following = {key: item[key] for key in keys}
        return current, following

    def _pause(self, image, state, speech):
        if (
            not self.panel
            or self.paused_panel
            or self.recovery
            or self.committed
            or self.unresolved
            or self.overflow
            or self.sent - self.verified
            or not (self.requests or self.pending or self.deferred or self.comparison)
            or not self.panel.follows(image, state, speech)
        ):
            return False
        # A parser may still be working against the old view. Keep only
        # its original utterance, in order, for a new parse after recovery.
        if self.pending:
            voice = self.pending[1]
            if len(self.deferred) >= 32:
                return False
            self.deferred[voice.id] = voice
            self.pending = None
        self._collect(speech)
        if self.overflow:
            return False
        self.paused_panel, self.panel = self.panel, None
        self.revalidating = True
        self.version += 1
        self.previous = None
        self.prior_values = {}
        self.log(event="field_paused", seq=state["seq"], version=self.version, first=self.paused_panel.seq)
        return True

    def _missing(self, image, state, speech, reception=None, grid=None, measurement=None, *, mismatch=False):
        self.previous = None
        if self.panel and not self.panel.unchanged(image, state, speech):
            self.panel = None
        if self.fingerprint and _same_panel(self.anchors, state["objects"]):
            self.last_grid = state["ms"]
            self._collect(speech)
            return
        if self.fingerprint and reception:
            fresh = reception.step(self, image, state, speech, grid, measurement, reception.take(state))
            if not reception.closed:
                self._reception = reception
            if fresh:
                self._collect(speech)
                self.log(event="field_identity", seq=state["seq"], sample=reception.source, version=self.version)
                return
        if self.last_grid is not None and state["ms"] - self.last_grid > 900:
            if not self._pause(image, state, speech):
                self._retire("signature_change" if mismatch else "missing_fields", state, grid)
        elif self.panel:
            self._collect(speech)

    def observe(self, image, state, speech, workers, measurement=None):
        self.forecast = None
        self.forecast_stamp = None
        # Consume once even if this frame is stale, interrupted or incomplete.
        reception, self._reception = self._reception, None
        first_copy, self._copy_first = self._copy_first, None
        if self.recovery is None:
            self._copy_start = None
        self.early_copy = None
        sent, self.dispatched = self.dispatched, None
        self.preview = None
        if self.recovery is None and sent is None:
            self._projection = None
        generation = getattr(speech, "discontinuities", 0)
        changed = self.audio_generation is not None and self.audio_generation != generation
        self.audio_generation = generation
        if changed:
            self._retire("speech_gap", state)
            return None
        if state["reset"] or state["phase"] == "baseline":
            if sent and sent.follows(state, speech, image=image) and self.pending is None and not self.committed:
                self.version += 1
                self.previous = None
                self.prior_values = {}
                self.panel = None
                self.recovery = sent
                self.log(event="field_suspended", seq=state["seq"], version=self.version, token=sent.token)
                return None
            if not sent and self._pause(image, state, speech):
                return None
            self._retire("frame_reset", state)
            return None
        state = current_text(state)
        evidence = []
        if self.recovery and self._projection and not self._projection.closed and measurement is not None:
            grid = self._measure(image, state, measurement=measurement, _conflicts=evidence)
        else:
            grid = self._measure(image, state, measurement=measurement)
        fields = get_fields(grid)
        if self.fingerprint:
            labels = {r.casefold(): r for r in self.fingerprint[0]}
            canonical = {}
            for (r, c), field in fields.items():
                row = labels.get(r.casefold(), r)
                if row != r:
                    field = dict(field, row_label=row, row_labels=[*field["row_labels"][:-1], row])
                canonical[row, c] = field
            fields = canonical
        if self.paused_panel:
            self._collect(speech)
            proof = self.paused_panel
            result = "stale" if self.overflow else proof.check(image, state, speech, grid, fields)
            if result == "stale":
                self._retire("pause_failed", state, grid)
                self.log(event="field_pause_failed", seq=state["seq"], version=self.version)
            elif result == "verified":
                self.paused_panel = None
                self.last_grid = state["ms"]
                self.log(event="field_resumed", seq=state["seq"], version=self.version, first=proof.first[0])
            return None
        if self.recovery:
            proof = self.recovery
            first = proof.first
            direct = proof.table.delivered(state, grid, image, proof, measurement) if proof.table else None
            rechecked = None
            if direct:
                self._projection = None
                # The delivered panel is evidence only for an acknowledged write.
                # No planning, new permission or future recovery can use it.
                observed, seen_grid, seen_fields = direct
                result = proof.check(observed, speech, seen_fields, seen_grid, image=image, delivered=True)
            else:
                if self._projection and not self._projection.closed:
                    rechecked = self._projection.check(
                        proof, image, state, speech, grid, measurement, conflicts=evidence
                    )
                result = rechecked if rechecked is not None else proof.check(state, speech, fields, grid, image=image)
            local_read = False
            scan = getattr(proof, "rescan", None)
            if scan and scan.request:
                if result == "wait" and not direct and rechecked is None:
                    local_read = scan.check(proof, image, state, speech, grid)
                    if local_read:
                        result = "verified"
                else:
                    proof.rescan = None
            # A single fresh readback may overlap *decision work* with
            # the second sample. Never mark a field verified on this path.
            if (
                result == "wait"
                and not direct
                and rechecked is None
                and first is None
                and proof.first is not None
                and self.fingerprint
                and speech.ready
                and not (self.pending or self.deferred or self.unresolved or self.overflow or self.comparison)
                and all(v.id in self.handled for v in speech.sentences)
            ):
                rows, cols = self.fingerprint
                self.early_copy = self._match(
                    fields, list(rows), list(cols), outside(state["objects"], grid["box"]), probe=True
                )
                self._copy_start = copy_observation.begin(self, speech, proof, self.early_copy)
            if result == "stale":
                self._retire("recovery_failed", state, grid)
                self.log(event="field_recovery_failed", seq=state["seq"], token=proof.token)
            elif result == "verified":
                self.recovery = None
                self._projection = None
                self.last_grid = state["ms"]
                self.verified.add(proof.token)
                # A slow frame can immediately follow the second readback.
                # Only a complete fresh panel, never the pre-edit pixels,
                # may establish continuity for a later observation gap.
                if self.fingerprint and not direct and rechecked is None and not local_read:
                    self.panel = field_pause.capture(image, state, speech, grid, fields, self.fingerprint)
                    if self._copy_start and self.panel:
                        self._copy_first = copy_observation.retain(
                            self._copy_start,
                            self,
                            image,
                            state,
                            speech,
                            proof,
                            grid,
                            fields,
                            outside(state["objects"], grid["box"]),
                        )
                self._copy_start = None
                self.log(
                    event="field_verified",
                    token=proof.token,
                    dispatched=True,
                    reacquired=True,
                    delivered=bool(direct),
                    projected=rechecked is not None,
                    local_read=local_read,
                    seq=state["seq"],
                    version=self.version,
                    first=proof.first,
                )
            return None
        if not fields:
            self._missing(image, state, speech, reception, grid, measurement)
            return None
        rows = list(dict.fromkeys(r for r, _ in fields))
        cols = list(dict.fromkeys(c for _, c in fields))
        signature = tuple(rows), tuple(cols)
        external = outside(state["objects"], grid["box"])
        if signature != self.fingerprint:
            if self.fingerprint:
                old_rows, old_cols = self.fingerprint
                partial = set(rows) <= set(old_rows) and set(cols) <= set(old_cols)
                if partial or self.requests or self.pending or self.sent or self.deferred:
                    self._missing(image, state, speech, reception, grid, measurement, mismatch=True)
                    return None
            self.fingerprint = signature
            self.panel = None
            self.anchors = _anchors(grid, rows, cols)
            self.last_grid = state["ms"]
            self.previous = None
            self.prior_values = {}
            self.log(event="field_layout", seq=state["seq"], rows=rows, columns=cols)
            return None
        self.last_grid = state["ms"]
        self.panel = field_pause.capture(image, state, speech, grid, fields, self.fingerprint)
        self._remember(fields)
        ready = not self.committed and self._hear(speech, workers, rows, cols, external)
        if self.revalidating and (self.unresolved or self.overflow):
            # A deferred correction may supersede any frozen request.
            self._retire("revision_unresolved", state, grid)
            return None
        if not ready:
            self.previous = None
            return None
        can_project = self.forecast_enabled and not (
            self.revalidating or self.comparison or first_copy or sent or reception
        )
        self.revalidating = False
        sources = []
        if can_project:
            from freefall.perception.aligned_values import locate

            seen = locate(external, rows, cols)
            proposal = self._match(fields, rows, cols, external, _source=sources, _seen=seen)
        elif first_copy is None:
            proposal = self._match(fields, rows, cols, external)
        else:
            proposal = self._match(fields, rows, cols, external, _source=sources)
        key = (proposal["token"], tuple(proposal["box"])) if proposal else None
        stable = self.previous == (state["seq"] - 1, key)
        earlier = (
            not stable
            and first_copy is not None
            and copy_observation.confirms(first_copy, self, image, state, speech, grid, fields, proposal, sources)
        )
        stable = stable or earlier
        self.previous = (state["seq"], key)
        if stable and proposal:
            verified_writes = {
                k: token for k, token in self.written.items() if token in self.sent and token in self.verified
            }
            self.preview = self._expectation(
                state, speech, fields, proposal, grid=grid, image=image, verified_writes=verified_writes
            )
            if earlier:
                if not self.preview:
                    return None
                self.log(event="field_copy_observed", seq=state["seq"], first=first_copy.seq)
            self._projection = grid_recheck.Witness.capture(self.preview, state, grid, speech)
        if can_project and proposal and proposal["kind"] == "copy" and sources:
            self.forecast = self._forecast(image, state, speech, grid, fields, proposal, sources, stable, seen)
        return proposal if stable else None

    def receipt(self, offer):
        self._reception = None
        if self.preview and self.preview.token == offer["token"]:
            self.dispatched = self.preview
        self.preview = None
        self.sent.add(offer["token"])
        if offer["kind"] == "finish":
            self.committed = True
            # A preview is not a receipt. Retire only the known scopes
            # covered by this submission, never unrelated or unknown work.
            current = _addresses(self.targets)
            self.interrupted = {
                (scope, missing) for scope, missing in self.interrupted if missing is None or not missing <= current
            }
        else:
            # A matching value may have been observed before this edit.
            # Only a subsequent read can settle the newly dispatched write.
            self.verified.discard(offer["token"])
            self.written[offer["row"], offer["column"]] = offer["token"]
            self.prior_writes.add((offer["row"].casefold(), offer["column"].casefold(), _numeric(offer["value"])))
            if offer["kind"] == "adjust":
                # Freeze the selected row only after dispatch. Never promote
                # the runner-up if the previous write has not been read back.
                self.targets[offer["row"], offer["column"]] = ("adjust", self.comparison[1], offer["value"])
                self.comparison = None
            self._reception = Reception.start(self)
