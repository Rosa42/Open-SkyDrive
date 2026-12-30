"""Thread-safe live packet adapter for one authorised process audio stream.

The matcher consumes each slice synchronously. The adapter retains only clock
boundaries and a short-lived decision. It has no audio capture or export path.
"""

from __future__ import annotations

from collections import Counter, deque
from math import ceil, floor, isfinite
from threading import Lock

import numpy as np

from freefall.perception.sound_match import SoundMatch


def _valid_time(t):
    return isinstance(t, (int, float, np.integer, np.floating)) and isfinite(t) and t >= 0


class AcousticStream:
    """Mark learn/search intervals on the same monotonic ms clock as WASAPI.

    Call phase before the worker consumes samples past the intended boundary.
    A queued packet straddling the transition is split in sample coordinates.
    There is no rewind. A late boundary fails closed until a new learn phase.
    poll is a snapshot. Consecutive polls may see the same end_ms briefly.
    """

    _JITTER = 8.0  # same packet continuity tolerance as the process decoder

    def __init__(self, sample_rate=16000, *, hold_ms=120, isolated=False, complete=False):
        if not _valid_time(hold_ms) or not hold_ms:
            raise ValueError("expected a positive decision lifetime")
        self._matcher = SoundMatch(sample_rate, complete=complete)
        self._isolated = isolated
        self._step = 1000 / sample_rate
        self._lock = Lock()
        self._hold = hold_ms
        # Keep clock watermarks across resets so stale worker and foreground
        # data cannot open a second observation of an earlier interval.
        self._last_phase = self._last_poll = self._consumed = -1.0
        self._counts = Counter()
        self._clear()

    def counts(self):
        """Detached totals for this stream, without event timing or content."""
        with self._lock:
            total = self._counts.copy()
            total.update(self._matcher.counts())
            return dict(total)

    def _clear(self):
        self._counts.update(self._matcher.counts())
        self._matcher.reset()
        self._mode = "reset"
        self._begin = self._switch = None
        self._search_by = None
        self._clock_error = 0.0
        self._ready = False
        self._last_qpc = self._last_end = None
        self._cursor = self._learn_end = None
        self._history_ms = 0.0
        self._times = deque()
        self._latest = None

    def phase(self, mode, ms, *, clock=None, expires_ms=None, search_by_ms=None):
        """Timestamp the live change under the packet lock.

        search_by_ms can only corroborate separation inside the reference.
        It never changes the packet split or the search clock.
        """
        with self._lock:
            request = ms
            if mode not in ("learn", "search", "reset"):
                self._clear()
                raise ValueError("expected learn, search or reset")
            if clock is not None:
                # The capture worker may have advanced since screen validation.
                # Never set a timestamp from the cursor or use an expired view.
                now = clock()
                if not all(map(_valid_time, (ms, now, expires_ms))) or not ms <= now <= expires_ms:
                    self._counts["invalid_phase_clock"] += 1
                    self._clear()
                    return False
                ms = now
            if not _valid_time(ms) or ms < self._last_phase:
                self._clear()
                return False
            self._last_phase = float(ms)
            if mode == "reset":
                self._clear()
                return True
            if mode == self._mode:
                return True
            if mode == "learn":
                self._clear()
                if ms + 1e-6 < max(self._consumed, self._last_poll):
                    self._counts["late_learn"] += 1
                    return False
                self._mode = mode
                self._begin = float(ms)
                self._counts["references"] += 1
                return True
            if (
                self._mode != "learn"
                or ms <= self._begin
                or self._learn_end is not None
                and self._learn_end > ms + 1e-6
            ):
                self._counts["missing_learn" if self._mode != "learn" else "late_search"] += 1
                self._clear()
                return False
            self._mode = mode
            self._switch = float(ms)
            if (
                self._isolated and clock is not None and _valid_time(search_by_ms)
                and self._begin < search_by_ms <= request and ms - search_by_ms <= 1200
            ):
                self._search_by = float(search_by_ms)
            if self._last_end is not None and self._last_end >= ms - 1e-6:
                self._finish()
            return self._mode == mode

    def _finish(self):
        if (
            self._cursor is None
            or self._switch - self._learn_end > self._JITTER + self._step
            or abs(self._learn_end - self._cursor) > 2 * self._JITTER + self._step
        ):
            self._counts["clock_mismatch"] += 1
            self._clear()
            return
        interval = None
        if self._search_by is not None and self._clock_error <= 2 * self._JITTER + self._step:
            # The matcher advances by sample count. Bound the physical QPC
            # discrepancy across the entire reference, not just its last packet.
            margin = self._clock_error + self._JITTER + self._step
            interval = self._search_by - margin, self._search_by + margin
        self._search_by = None
        if not self._matcher.end(self._cursor, isolated=self._isolated, search_interval=interval):
            self._counts["invalid_reference"] += 1
            self._clear()
            return
        self._counts["armed"] += 1
        self._ready = True
        self._history_ms = 1.2 * (self._switch - self._begin) + 100

    def _consume(self, samples, actual):
        # Keep detector time contiguous by sample count. QPC jitter does not
        # justify inserting synthetic samples or replaying part of a packet.
        if self._cursor is None:
            if actual - self._begin > self._JITTER + self._step:
                self._counts["clock_mismatch"] += 1
                self._clear()
                return
            self._cursor = actual
            self._matcher.begin(actual)
        start = self._cursor
        self._cursor = start + len(samples) * self._step
        report = self._matcher.feed(samples, start, self._cursor)
        self._consumed = max(self._consumed, actual + len(samples) * self._step)
        if not self._ready:
            self._clock_error = max(self._clock_error, abs(actual - start))
            self._learn_end = actual + len(samples) * self._step
            return
        # Map accepted window boundaries back to observed QPC, not wall time
        # of the worker. The timing ledger contains no per-packet signal data.
        self._times.append((start, actual))
        while len(self._times) > 1 and self._cursor - self._times[1][0] > self._history_ms:
            self._times.popleft()
        if report["matched"] is not True:
            return
        for logical, physical in reversed(self._times):
            if logical <= report["start_ms"] + 0.00051:
                lo = physical + max(0.0, report["start_ms"] - logical)
                hi = actual + min(len(samples) * self._step, report["end_ms"] - start)
                observed = hi - lo
                expected = report["end_ms"] - report["start_ms"]
                if self._switch <= lo < hi and abs(observed - expected) <= 2 * self._JITTER + self._step:
                    self._counts["clock_verified"] += 1
                    self._latest = dict(
                        matched=True,
                        confidence=report["confidence"],
                        similarity=report["similarity"],
                        start_ms=lo,
                        end_ms=hi,
                    )
                return

    def feed(self, qpc_ms, flags, pcm, dropped):
        """Worker callback: first-sample QPC ms, WASAPI flags, mono PCM16LE, drop flag."""
        with self._lock:
            if self._mode == "reset":
                return
            if not _valid_time(qpc_ms) or qpc_ms <= 0 or not isinstance(flags, int) or flags & ~3:
                self._clear()
                return
            try:
                buf = memoryview(pcm)
                if (
                    buf.ndim != 1
                    or buf.format not in ("B", "b", "h", "<h")
                    or not buf.c_contiguous
                    or not buf.nbytes
                    or buf.nbytes % 2
                ):
                    self._clear()
                    return
                samples = np.frombuffer(buf, dtype="<i2")
            except (TypeError, ValueError, BufferError):
                self._clear()
                return
            t = float(qpc_ms)
            end = t + len(samples) * self._step
            if self._last_qpc is None and end <= self._begin:
                return
            if dropped or flags & 1:
                self._counts["dropped" if dropped else "capture_gap"] += 1
                self._clear()
                return
            if self._last_qpc is not None and (
                t <= self._last_qpc or end <= self._last_end or abs(t - self._last_end) > self._JITTER
            ):
                self._counts["clock_mismatch"] += 1
                self._clear()
                return
            self._last_qpc, self._last_end = t, end
            if flags & 2:
                samples = np.zeros_like(samples)
            if not self._ready:
                lo = max(0, ceil((self._begin - t) / self._step - 1e-7))
                hi = len(samples)
                if self._switch is not None:
                    hi = min(hi, floor((self._switch - t) / self._step + 1e-7))
                if lo < hi:
                    self._consume(samples[lo:hi], t + lo * self._step)
                if self._switch is None or end < self._switch - 1e-6:
                    return
                self._finish()
            if self._ready:
                lo = max(0, ceil((self._switch - t) / self._step - 1e-7))
                if lo < len(samples):
                    self._consume(samples[lo:], max(self._switch, t + lo * self._step))

    def poll(self, ms):
        """Return a fresh, completed match only, never a mutable internal result."""
        with self._lock:
            if not _valid_time(ms) or ms < self._last_poll or ms < self._last_phase:
                return None
            self._last_poll = float(ms)
            if not self._ready or self._latest is None:
                return None
            age = ms - self._latest["end_ms"]
            if age > self._hold:
                self._counts["stale"] += 1
                self._latest = None
                return None
            return self._latest.copy() if age >= 0 else None
