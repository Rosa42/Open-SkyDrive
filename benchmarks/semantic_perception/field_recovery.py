"""Reacquire a labeled form after an acknowledged, slow keyboard transaction.

No prior input location, image, object ID or authorization is reused.
"""

from dataclasses import dataclass


def _signature(fields):
    return tuple((k, tuple(c["row_labels"]), tuple(c["column_labels"]), c["row"], c["col"]) for k, c in fields.items())


def _observed(fields):
    return {k: (v["text"].strip().replace(",", ""), v["entry"]) for k, v in fields.items()}


def _identity(state, speech):
    return (state["stream"], state["width"], state["height"], getattr(speech, "discontinuities", 0))


def _reappeared_index(before, after, grid):
    """Only a directly read, previously blank interior column letter may be new."""
    if not grid or len(grid.get("header_rows", [])) != 2 or len(before) != len(after):
        return None
    columns, changed = {}, set()
    for old, new in zip(before, after):
        key, _, labels, _, col = new
        prior = old[2]
        if (
            old[:2] != new[:2]
            or old[3:] != new[3:]
            or len(prior) != 2
            or len(labels) != 2
            or not key[1]
            or prior[1] != key[1]
            or labels[1] != key[1]
            or len(labels[0]) != 1
            or not "A" <= labels[0] <= "Z"
            or columns.setdefault(col, (prior, labels)) != (prior, labels)
        ):
            return None
        if prior != labels:
            if prior[0]:
                return None
            changed.add(col)
    if len(changed) != 1:
        return None
    index = changed.pop()
    if index - 1 not in columns or index + 1 not in columns:
        return None
    letter = columns[index][1][0]
    if any(ord(pair[1][0]) - ord(letter) != col - index for col, pair in columns.items()):
        return None
    headers = [c for c in grid["cells"] if c["row"] == grid["header_rows"][0] and c["col"] == index]
    if len(headers) != 1:
        return None
    header = headers[0]
    if (
        header.get("header")
        and not header.get("ambiguous")
        and header.get("text") == letter
        and len(header.get("text_ids", ())) == 1
    ):
        return header
    return None


@dataclass
class Checkpoint:
    token: tuple
    identity: tuple
    epoch: int
    seq: int
    ms: float
    signature: tuple
    expected: dict
    first: int | None = None
    observed_signature: tuple | None = None

    def follows(self, state, speech):
        return (
            state.get("reset") == "time_gap"
            and self.identity == _identity(state, speech)
            and state["epoch"] == self.epoch + 1
            and state["seq"] == self.seq + 1
            and 250 < state["ms"] - self.ms <= 1500
        )

    def check(self, state, speech, fields, grid=None):
        if (
            self.identity != _identity(state, speech)
            or state["epoch"] != self.epoch + 1
            or not 0 < state["ms"] - self.ms <= 3600
        ):
            return "stale"
        signature = _signature(fields) if fields else ()
        extra = None if signature == self.signature else _reappeared_index(self.signature, signature, grid)
        if not fields or (signature != self.signature and not extra) or _observed(fields) != self.expected:
            self.first = None
            return "wait"
        if self.observed_signature != signature:
            self.first = None
            self.observed_signature = signature
        cell = fields[self.token[1:3]]
        visible = {o["id"]: o for o in state["objects"]}
        stamps = []
        ids = cell.get("text_ids", ())
        if not ids:
            return "wait"
        extra_ids = extra["text_ids"] if extra else ()
        for uid in (*ids, *extra_ids):
            obj = visible.get(uid, {})
            text = obj.get("evidence", {}).get("text", {})
            seq, ms = text.get("seq"), text.get("ms")
            if (
                obj.get("status") not in ("observed", "tracked", "moved")
                or (uid in extra_ids and (uid in ids or obj.get("text") != extra["text"] or obj["status"] == "moved"))
                or type(seq) is not int
                or not self.seq < seq <= state["seq"]
                or not isinstance(ms, (int, float))
                or not self.ms < ms <= state["ms"]
            ):
                return "wait"
            stamps.append(seq)
        if extra and len(set(stamps)) != 1:
            self.first = None
            return "wait"
        if stamps:
            if self.first is not None and min(stamps) > self.first:
                return "verified"
            self.first = max(stamps)
        return "wait"


def expectation(state, speech, fields, offer):
    if offer["kind"] == "finish" or not all(k in state for k in ("stream", "width", "height", "epoch")):
        return None
    key = offer["row"], offer["column"]
    before = _observed(fields)
    if key not in before or (before[key][0] == offer["value"] and not before[key][1]):
        return None
    expected = offer["value"]
    if offer["kind"] == "sum":
        nums = [v for (r, c), (v, _) in before.items() if c == key[1] and r != key[0]]
        if not nums or any(not n.isdecimal() for n in nums):
            return None
        expected = str(sum(map(int, nums)))
    before[key] = (expected, False)
    return Checkpoint(
        offer["token"], _identity(state, speech), state["epoch"], state["seq"], state["ms"], _signature(fields), before
    )
