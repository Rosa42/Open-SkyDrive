"""Observe approved control visibility in RAM. No input, image, model or permission interface."""

from collections import Counter
from threading import Lock
from time import monotonic
from types import SimpleNamespace

from freefall.perception.decision_memory import DecisionMemory


def _milliseconds():
    return monotonic() * 1000


class ObservationMemory:
    """One adapter owns one task. A stop may race publication, but cannot reopen the store."""

    def __init__(self, task):
        self._task = task
        self._lock = Lock()
        self._counts = Counter()
        self._memory = DecisionMemory(None, clock=_milliseconds, limit=1)
        self._empty = self._closed = False

    @property
    def stats(self):
        with self._lock:
            return dict(self._counts)

    def _drop(self):
        if not self._empty:
            self._memory.close()
            self._empty = True

    def discard(self, *, close=False, reason=None):
        with self._lock:
            if not self._closed:
                self._closed = close
                self._drop()
                if reason:
                    self._counts[reason] += 1
                    if reason != "error":
                        self._counts["unknown"] += 1

    def record(self, *, index, origin, seq, taken, continuous):
        """Return True only for a direct observation, False for late publication, None if unavailable."""
        with self._lock:
            if self._closed:
                return
            if self._empty:
                self._memory = DecisionMemory(None, clock=_milliseconds, limit=1)
                self._empty = False
            stamp = taken * 1000
            # There is no speech input here. Only the approved step changes revision.
            stage = SimpleNamespace(revision=index, discontinuities=0, ready=True)
            state = dict(stream=self._task, epoch=index, seq=seq, ms=stamp, expires_ms=stamp + 150,
                         reset=not continuous)
            self._memory.advance(state, stage)
            subject = f"control-{index + 1}"
            prior = self._memory.recall("control", index, subject)
            fact = self._memory.observe("control", index, subject, (origin, "visible"), capture=(seq, stamp))
            if fact is None:
                self._drop()
                self._counts["unknown"] += 1
                if self._memory.clock() > stamp + 150:
                    self._counts["expired"] += 1
                    return False
                return
            self._counts["direct"] += 1
            self._counts[origin] += 1
            if prior is not None and prior.value == fact.value:
                self._counts["continued"] += 1
            return True
