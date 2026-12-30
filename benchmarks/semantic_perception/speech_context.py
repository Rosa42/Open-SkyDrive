"""Bounded, revision-aware speech history for a single ordered ArenaAudio stream."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Utterance:
    id: int
    text: str
    onset_ms: float | None
    end_ms: float
    final: bool


class SpeechContext:
    """New instance per stream. A proposal is valid only while ready and revision match."""

    def __init__(self):
        self.revision = 0
        self.discontinuities = 0
        self._history = deque(maxlen=3)
        self._pending = None
        self._latest_final = None
        self._last_id = self._last_version = -1
        self._failed = False
        self.confirmed_before_onset = None

    @property
    def sentences(self) -> tuple[Utterance, ...]:
        rows = tuple(self._history)
        if self._pending and self._pending.text:
            rows += (self._pending,)
        return rows[-3:]

    @property
    def text(self) -> list[str]:
        return [u.text for u in self.sentences]

    @property
    def ready(self) -> bool:
        return self._pending is None and not self._failed

    @property
    def latest_final(self) -> Utterance | None:
        """The current sealed endpoint, including silence. History omits empty text."""
        return self._latest_final

    @property
    def current(self) -> Utterance | None:
        """Return only a nonempty final at the current endpoint, with no history fallback."""
        item = self.latest_final
        return item if self.ready and item is not None and item.text else None

    @property
    def onset_ms(self) -> float | None:
        if self._pending:
            return self._pending.onset_ms
        return self._history[-1].onset_ms if self._history else None

    def update(self, events):
        """Apply ordered ASR evidence. Never turn a partial or delayed revision into a new sentence."""
        completed = None
        for event in events:
            if self._failed:
                return
            kind = event["kind"]
            if kind in ("gap", "error"):
                self.discontinuities += 1
                self._history.clear()
                self._pending = None
                self._latest_final = None
                self.confirmed_before_onset = completed = None
                self._failed = kind == "error"
                self._last_id = max(self._last_id, event.get("utterance_id", -1))
                self.revision += 1
                continue
            if kind not in ("onset", "partial", "final"):
                raise ValueError("unknown speech event")
            uid, version = event["utterance_id"], event["revision"]
            if uid < self._last_id or (
                uid == self._last_id and (self._pending is None or version <= self._last_version)
            ):
                continue
            self._last_id, self._last_version = uid, version
            onset = event.get("t0_ms")
            end = float(event["end_ms"])
            if onset is None or not isfinite(onset) or not 0 <= onset <= end:
                onset = None
            item = Utterance(uid, event.get("text", "").strip(), onset, end, kind == "final")
            previous = self._pending
            self._latest_final = item if item.final else None
            self.confirmed_before_onset = None
            if item.final:
                self._pending = None
                completed = item if item.text else None
                if item.text:
                    self._history.append(item)
            else:
                if (
                    kind == "onset"
                    and not item.text
                    and completed is not None
                    and onset is not None
                    and completed.end_ms <= onset
                ):
                    self.confirmed_before_onset = completed
                completed = None
                self._pending = item
                if previous and (item.id, item.text, item.onset_ms) == (previous.id, previous.text, previous.onset_ms):
                    continue
            self.revision += 1


def state_at_onset(states, onset_ms, *, max_lag_ms=120):
    """Find the most recent valid observation at or before speech within the current visual epoch.

    Supply a chronological sequence of SemanticStream results, using the same
    perf_counter millisecond clock as the audio stream. Use the result for recall
    only. Revalidate any intended target against the current frame before acting.
    """
    if onset_ms is None or not isfinite(onset_ms):
        return None
    epoch = None
    for state in reversed(states):
        key = state["stream"], state["epoch"]
        if epoch is None:
            epoch = key
        if key != epoch or state["phase"] == "baseline" or state["reset"]:
            return None
        if state["ms"] <= onset_ms:
            if onset_ms - state["ms"] <= max_lag_ms and onset_ms <= state["expires_ms"]:
                return state
            return None
    return None
