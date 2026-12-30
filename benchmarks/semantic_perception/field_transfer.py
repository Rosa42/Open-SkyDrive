"""Transfer or amend visible numeric fields with an independent readback.

Names and values are dynamic. Only the current source grid and confirmed
speech supply data. A coordinate never identifies a row across requests.
"""

from __future__ import annotations

import re
from collections import Counter

from freefall.perception.table_grid import analyze_table

_ENTRY = re.compile(
    r"\b(?:click|select|choose)\b.+\bcell\b.+\b(?:type|enter|input)\b.+\b(?:number|numeric|value)\b.+\b(?:press|hit)\s+enter\b",
    re.I,
)
_NEG = re.compile(r"\b(?:not|do not|don't|don’t|never|avoid|unless|until)\b", re.I)
_SUBMIT = re.compile(r"^(submit|send|finish)\s+after\s+(?:the\s+)?(\w+)$", re.I)
_TOTAL = re.compile(r"(?:grand )?(?:total|sum|subtotal)s?", re.I)
_DIGITS = re.compile(r"(?:0|[1-9]\d{0,10})(?:\.\d{1,5})?")
_ARITHMETIC = re.compile(r"=SUM\(([A-Z]{1,2})([1-9]\d{0,3}):\1([1-9]\d{0,3})\)")


def extract(text):
    lines = [s.strip() for s in re.split(r"[.!?;\n]", text) if not _NEG.search(s)]
    entry = [s for s in lines if _ENTRY.search(s)]
    if len(entry) != 1:
        return None
    ends = [m.groups() for s in lines if (m := _SUBMIT.fullmatch(s))]
    return dict(
        action=entry[0],
        finish=ends[0] if len(ends) == 1 else None,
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


def _numeric(text):
    return text.replace(",", "").strip()


def _sum_formula(cells, tot):
    cells = sorted(cells, key=lambda c: c["row"])
    if not cells or any(not _DIGITS.fullmatch(_numeric(c["text"])) for c in cells):
        return None
    indices = [c["row"] for c in cells]
    if indices != list(range(indices[0], tot["row"])):
        return None
    columns = {str(v).strip() for c in cells for v in c.get("column_labels", []) if re.fullmatch(r"[A-Z]{1,2}", str(v))}
    rows = [[int(v) for v in c.get("row_labels", []) if re.fullmatch("[1-9][0-9]{0,3}", str(v))] for c in cells]
    if len(columns) != 1 or any(len(nums) != 1 for nums in rows):
        return None
    ids = [nums[0] for nums in rows]
    if ids != list(range(ids[0], ids[0] + len(ids))):
        return None
    letter = next(iter(columns))
    return f"=SUM({letter}{ids[0]}:{letter}{ids[-1]})"


def choose(decider, plan, offer):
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
        "sum": (
            "The named column is filled. Its visible total cell is blank and the cell references are verified.",
            "Enter the formula for the visible total of " + label + " and confirm with Enter",
        ),
        "finish": (
            "The required preceding activity has ended on screen and every requested value has been read back.",
            "Select " + label + " to complete the verified form",
        ),
    }
    fact, action = descriptions[kind]
    menu = {"apply": action, "wait": "Wait if the request, displayed numbers or destination remain unclear"}
    prompt = (
        ((" ".join(plan["finish"])) if kind == "finish" else plan["action"]) + "\n" + offer["utterance"] + "\n" + fact
    )
    result = decider.choose(prompt, menu)
    return dict(
        menu=menu,
        selection=result.choice,
        review=result.needs_review,
        confidence=result.confidence,
        route=result.route,
        sonic_ms=round(result.latency_ms, 2),
    )


class Transfer:
    def __init__(self, instructions, plan, log):
        self.instructions = instructions
        self.plan = plan
        self.log = log
        self.since = 0
        self.version = 0
        self.handled = set()
        self._clear()

    def _clear(self):
        self.version += 1
        self.pending = None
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

    def _update(self, result, sentence, rows, cols):
        if not result or not any(result.get(key) for key in ("copy", "sum", "assign")):
            # Do not submit past an unparsed instruction. Individual previously
            # authorized, non-conflicting blank fields may still be completed.
            self.unresolved = True
            return
        for name in result.get("copy", []):
            if name in cols:
                for row in rows:
                    if not _TOTAL.fullmatch(row):
                        self.targets[row, name] = ("copy", sentence, None)
        for name in result.get("sum", []):
            if name in cols and self.plan["sums"]:
                self.sums[name] = sentence
        for patch in result.get("assign", []):
            row, name, value = patch["row_label"], patch["column_label"], patch["value"]
            if row in rows and name in cols and not _TOTAL.fullmatch(row) and _DIGITS.fullmatch(value):
                self.targets[row, name] = ("assign", sentence, value)
        self.requests += 1
        self.log(event="field_request", uid=sentence.id, change=result, version=self.version)

    def _hear(self, speech, workers, rows, cols):
        if self.pending:
            future, voice, r, c = self.pending
            if not future.done():
                return False
            self.pending = None
            try:
                result = future.result()
            except (TimeoutError, ValueError) as e:
                self.unresolved = True
                self.log(event="field_error", error=type(e).__name__)
            else:
                self._update(result, voice, r, c)
        for sentence in speech.sentences:
            if not sentence.final or sentence.id in self.handled or sentence.end_ms < self.since:
                continue
            if __package__:
                from .spoken_fields import extract as interpret
            else:
                from spoken_fields import extract as interpret
            self.handled.add(sentence.id)
            self.pending = (
                workers.submit(interpret, self.instructions, sentence.text, rows, cols),
                sentence,
                rows,
                cols,
            )
            return False
        return speech.ready

    def _finish(self, external):
        if not self.plan["finish"] or self.committed or not self.targets or self.unresolved:
            return None
        label, subject = self.plan["finish"]
        if not any(
            re.fullmatch(re.escape(subject) + r"\s+(?:ended|finished|complete|completed|over)", o["text"].strip(), re.I)
            for o in external
        ):
            return None
        buttons = [o for o in external if re.sub("[^a-zA-Z ]", "", o["text"]).strip().casefold() == label.casefold()]
        if len(buttons) != 1:
            return None
        x, y, r, b = buttons[0]["box"]
        return dict(
            kind="finish",
            label=label,
            utterance=" ".join(self.plan["finish"]),
            box=[x, y, r, b],
            point=[(x + r) // 2, (y + b) // 2],
            token=("finish", self.version),
        )

    def _match(self, fields, rows, cols, external):
        from freefall.perception.aligned_values import locate

        seen = locate(external, rows, cols)
        unique = Counter((v["row_label"], v["column_label"]) for v in seen)
        values = {(v["row_label"], v["column_label"]): _numeric(v["value"]) for v in seen if v["confidence"] >= 0.8}
        work = dict(self.targets)
        for col, sentence in self.sums.items():
            totals = [r for r in rows if _TOTAL.fullmatch(r) and (r, col) in fields]
            if len(totals) == 1:
                cells = [fields[r, col] for r in rows if not _TOTAL.fullmatch(r) and (r, col) in fields]
                if len(cells) == len(rows) - 1:
                    work[totals[0], col] = ("sum", sentence, _sum_formula(cells, fields[totals[0], col]))
        complete = True
        for key, (kind, sentence, amount) in sorted(work.items(), key=lambda p: (p[1][0] != "assign", -p[1][1].id)):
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
            confirmed = text == amount
            if kind == "sum" and token in self.sent:
                nums = [_numeric(c["text"]) for (r, k), c in fields.items() if k == col and r != row]
                confirmed = confirmed or bool(
                    nums and all(n.isdecimal() for n in nums) and str(sum(map(int, nums))) == text
                )
            if confirmed:
                if token not in self.verified:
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
                elif kind != "assign":
                    continue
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
            )
        return self._finish(external) if complete else None

    def observe(self, image, state, speech, workers, measurement=None):
        if state["reset"] or state["phase"] == "baseline":
            self._clear()
            self.since = state["ms"]
            return None
        grid = analyze_table(image, state, measurement=measurement)
        fields = get_fields(grid)
        if not fields:
            self.previous = None
            if self.last_grid is not None and state["ms"] - self.last_grid > 900:
                self._clear()
                self.since = state["ms"]
            return None
        self.last_grid = state["ms"]
        rows = list(dict.fromkeys(r for r, _ in fields))
        cols = list(dict.fromkeys(c for _, c in fields))
        signature = tuple(rows), tuple(cols)
        if signature != self.fingerprint:
            self.fingerprint = signature
            self.previous = None
            self.log(event="field_layout", seq=state["seq"], rows=rows, columns=cols)
            return None
        if self.committed or not self._hear(speech, workers, rows, cols):
            self.previous = None
            return None
        external = outside(state["objects"], grid["box"])
        proposal = self._match(fields, rows, cols, external)
        key = (proposal["token"], tuple(proposal["box"])) if proposal else None
        stable = self.previous == (state["seq"] - 1, key)
        self.previous = (state["seq"], key)
        return proposal if stable else None

    def receipt(self, offer):
        self.sent.add(offer["token"])
        if offer["kind"] == "finish":
            self.committed = True
        else:
            self.written[offer["row"], offer["column"]] = offer["token"]
