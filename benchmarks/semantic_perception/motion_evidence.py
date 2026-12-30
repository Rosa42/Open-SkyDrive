"""Bounded in-session evidence for isolated visual cues. No action selection."""

from collections import OrderedDict
from math import isfinite

from freefall.perception.motion_regions import MotionRegions, compare


_CAPACITY = 24
_REPORT_MS = 1550
_LIFETIME_MS = 30_000


def _store(bank, ident, value):
    bank[ident] = value
    if len(bank) > _CAPACITY:
        bank.popitem(last=False)


def _leads(score, alternative):
    # Require both an absolute gap and a relative advantage. A tiny isolated
    # score and two nearly equal strong explanations are both inconclusive.
    return score - alternative >= 0.1 and score >= 1.5 * alternative


class MotionEvidence:
    """Track on preparation/trigger frames only, observe boundaries every frame.

    Supply the complete verified group from the same frame. Call teach only
    after the ordinary receipt checks accept this exact ended ID. A retrieved
    label is evidence for the caller and confers no permission.
    """

    def __init__(self):
        self._sensor = MotionRegions()
        self._clear()

    def _clear(self):
        self._sensor.reset()
        self._surface = self._live = None
        self._pending = OrderedDict()
        self._examples = OrderedDict()

    def _expire(self, now):
        for ident, (end, captured, _) in list(self._pending.items()):
            if now - end > _REPORT_MS or now - captured > _LIFETIME_MS:
                del self._pending[ident]
        for ident, (_, captured, _) in list(self._examples.items()):
            if now - captured > _LIFETIME_MS:
                del self._examples[ident]

    def teach(self, ident, label):
        """Consume one ended, continuously witnessed sample at most once."""
        ended = self._pending.pop(ident, None)
        if not ended or not self._surface or ident in self._examples:
            return False
        if not isinstance(label, str) or label not in {name for _, name, _ in self._surface[-1]}:
            return False
        _, captured, sample = ended
        _store(self._examples, ident, (label, captured, sample))
        return True

    def _query(self, ident, sample, state):
        if len(self._examples) < 2:
            return {}
        best = {}
        supported = {}
        for key, (label, _, reference) in self._examples.items():
            match = compare(sample, reference)
            # Rank all rivals, including unordered ones, before checking the
            # winning example. Discarding an inconvenient rival inflates gaps.
            score = match["score"]
            best[label] = max(best.get(label, 0), score)
            if (
                match["complete"] and match["ordered"] and match["intervals"] == 2
                and match["pairs"] >= 2 and score >= 0.25 and _leads(score, match["reverse_score"])
                and (label not in supported or score > supported[label][1]["score"])
            ):
                supported[label] = key, match
        if len(best) < 2:
            return {}
        winner, second = sorted(best, key=best.get, reverse=True)[:2]
        if winner not in supported:
            return {}
        # One exemplar of the overall winning class must pass every test on
        # its own. It cannot borrow a stronger score from a partial match.
        key, match = supported[winner]
        score = match["score"]
        runner = best[second]
        if not _leads(score, runner):
            return {}
        evidence = dict(
            method="motion_regions", epoch=state["epoch"], first_seq=state["seq"] - 2,
            seq=state["seq"], ms=state["ms"], steps=sample.steps, counts=list(sample.counts),
            example_id=key, runner_up=runner, reverse_score=match["reverse_score"],
            intervals=match["intervals"], pairs=match["pairs"], ordered=match["ordered"],
        )
        return {ident: dict(label=winner, score=score, evidence=evidence)}

    def update(self, image, state, active, excluded, legend, preparing):
        """Return evidence once, on the third consecutive isolated trigger frame."""
        seq, now = state["seq"], state["ms"]
        stream, epoch = state.get("stream"), state.get("epoch")
        if (
            state.get("reset") or not stream or epoch is None or not isfinite(now)
            or not legend or len(legend) < 2
        ):
            self._clear()
            return {}
        surface = (stream, epoch, image.shape, legend)
        if self._surface is not None and (
            self._surface != surface or seq != self._seq + 1 or not 0 < now - self._ms <= self._sensor.max_gap
        ):
            self._clear()
        self._surface, self._seq, self._ms = surface, seq, now
        self._expire(now)
        if not active and self._live is not None:
            ident, captured, sample = self._live
            if now - captured <= _LIFETIME_MS:
                _store(self._pending, ident, (now, captured, sample))
            self._live = None
        if (
            (not active and not preparing) or len(active) > 1 or (active and preparing)
            or (self._live is not None and self._live[0] not in active)
            or any(key in self._pending or key in self._examples for key in active)
        ):
            self._live = None
            self._sensor.reset()
            return {}
        samples = self._sensor.update(
            image, seq=seq, ms=now, stream=stream, epoch=epoch, active=active, excluded=excluded,
        )
        if not samples:
            return {}
        ident, sample = next(iter(samples.items()))
        if sample.steps != 3 or not all(sample.counts):
            return {}
        self._live = (ident, now, sample)
        return self._query(ident, sample, state)
