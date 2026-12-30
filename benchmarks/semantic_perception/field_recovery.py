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

    def follows(self, state, speech):
        return (
            state.get("reset") == "time_gap"
            and self.identity == _identity(state, speech)
            and state["epoch"] == self.epoch + 1
            and state["seq"] == self.seq + 1
            and 250 < state["ms"] - self.ms <= 1500
        )

    def check(self, state, speech, fields):
        if (
            self.identity != _identity(state, speech)
            or state["epoch"] != self.epoch + 1
            or not 0 < state["ms"] - self.ms <= 3600
        ):
            return "stale"
        if not fields or _signature(fields) != self.signature or _observed(fields) != self.expected:
            self.first = None
            return "wait"
        cell = fields[self.token[1:3]]
        visible = {o["id"]: o for o in state["objects"]}
        stamps = []
        for uid in cell.get("text_ids", ()):
            obj = visible.get(uid, {})
            text = obj.get("evidence", {}).get("text", {})
            seq, ms = text.get("seq"), text.get("ms")
            if (
                obj.get("status") not in ("observed", "tracked", "moved")
                or type(seq) is not int
                or not self.seq < seq <= state["seq"]
                or not isinstance(ms, (int, float))
                or not self.ms < ms <= state["ms"]
            ):
                return "wait"
            stamps.append(seq)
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
