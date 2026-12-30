"""One live event compared with later sound. No recording or source access.

begin/end mark capture-clock boundaries. Only coarse quantised energy and
timing descriptors survive a call. No samples, phases or individual spectral
lines are retained. A score describes similarity, not identity or causation.
"""

from __future__ import annotations

from math import isfinite

import numpy as np


_ACTIVITY_DB = 32
_PROFILE_FLOOR_DB = 35


def _clock(ms):
    if not isfinite(ms) or ms < 0:
        raise ValueError("expected finite, nonnegative capture time in ms")
    return float(ms)


def _unknown(ms):
    return dict(matched=None, similarity=None, confidence=0.0, start_ms=None, end_ms=ms)


def _rms(x):
    return np.sqrt(np.mean(x * x, axis=tuple(range(1, x.ndim))))


def _cosine(a, b):
    numerator = (a * b).sum(axis=tuple(range(1, a.ndim)))
    denominator = np.sqrt(np.sum(a * a, axis=tuple(range(1, a.ndim))) * np.sum(b * b, axis=tuple(range(1, b.ndim))))
    return numerator / np.maximum(denominator, 1e-6)


def _represent(rows):
    """Separate overall level variation from changing broad-band balance."""
    x = rows.astype(np.float32)
    # Brief smoothing reduces sensitivity to event edges landing between cells.
    x[:, 1:-1] = 0.25 * x[:, :-2] + 0.5 * x[:, 1:-1] + 0.25 * x[:, 2:]
    level = x[:, :, 0]
    peak = level.max(axis=1, keepdims=True)
    relative = np.maximum(-36, level - peak)
    envelope = relative - relative.mean(axis=1, keepdims=True)
    # De-emphasise the spectral shape of quiet intervals. Time centering
    # rejects a stationary filter response shared by many different events.
    gate = np.clip((relative + _PROFILE_FLOOR_DB) / 20, 0, 1)
    profile = x[:, :, 1:] - x[:, :, 1:].mean(axis=2, keepdims=True)
    profile *= gate[:, :, None]
    dynamics = profile - profile.mean(axis=1, keepdims=True)
    contrast = _rms(envelope)
    variation = _rms(dynamics)
    quality = np.clip((contrast + variation - 1.8) / 4, 0, 1)
    quality[peak[:, 0] < -84] = 0
    return envelope, profile, dynamics, quality


def _aligned(matrix, shift):
    center = matrix[:, :, 1:-1]
    if not shift:
        return center
    adjacent = matrix[:, :, 2:] if shift > 0 else matrix[:, :, :-2]
    return 0.5 * (center + adjacent)


def _similarity(template, rows):
    envelope, profile, dynamics, quality = _represent(rows)
    base, colour, change, reference_quality = template
    level = _cosine(base, envelope)
    # The same bounded relative shift must explain the entire event.
    # Interpolate half a broad band on either side, discarding outer bands.
    spectral = np.full(len(rows), -1, dtype=np.float32)
    for shift in (-1, 0, 1):
        shape = _cosine(colour[:, :, 1:-1], _aligned(profile, shift))
        motion = _cosine(change[:, :, 1:-1], _aligned(dynamics, shift))
        spectral = np.maximum(spectral, 0.35 * shape + 0.65 * motion)
    variation = _rms(base)
    temporal = np.minimum(variation / (variation + _rms(change) + 1e-6), 0.80)
    similarity = np.clip(temporal * level + (1 - temporal) * spectral, 0, 1)
    confidence = similarity * np.minimum(quality, reference_quality)
    return similarity, confidence


def _contrast(profile):
    """Downweight near-empty bands relative to the observed peak of each cell."""
    relative = profile - profile.max(axis=2, keepdims=True)
    soft = 10 * np.log10(10 ** (relative / 10) + 0.006)
    return soft - soft.mean(axis=2, keepdims=True)


def _one_sided_gap(signal, other):
    """Sustained activity versus the profile floor, away from isolated jitter."""
    absent = (signal >= -_ACTIVITY_DB) & (other <= -_PROFILE_FLOOR_DB)
    # Require a full three-cell smoothing neighborhood in one direction.
    return (absent[:, :-2] & absent[:, 1:-1] & absent[:, 2:]).any(axis=1)


def _consistent(template, rows, *, counts=None):
    """A short change in broad-band balance can hide in an excellent mean.

    Compare loud intervals under one common alignment. The decision never
    exposes a spectrum, a sequence of matches, or a frequency estimate.
    """
    env, profile, _, _ = _represent(rows)
    base, reference, _, _ = template
    ref_level = base - base.max(axis=1, keepdims=True)
    level = env - env.max(axis=1, keepdims=True)
    # Shared loud cells alone cannot reveal an omitted quieter passage.
    # This veto applies to both comparison paths, including exact contrasts.
    gap = _one_sided_gap(ref_level, level) | _one_sided_gap(level, ref_level)
    loud = base > base.max(axis=1, keepdims=True) - 15
    active = env > env.max(axis=1, keepdims=True) - 15
    shared = active & loud
    width = max(4, round(base.shape[1] / 10))

    def record(name, mask):
        if counts is not None and (n := int(np.count_nonzero(mask))):
            counts[name] = counts.get(name, 0) + n

    record("reject_gap", gap)

    def sums(array):
        prefix = np.concatenate([np.zeros((len(rows), 1)), np.cumsum(array, axis=1)], axis=1)
        return prefix[:, width:] - prefix[:, :-width]

    count = sums(shared)
    supported = shared.sum(axis=1) >= 0.80 * np.maximum(loud.sum(axis=1), active.sum(axis=1))
    worst = np.full(len(rows), np.inf)
    for shift in (0, -1, 1):
        error = np.mean(np.abs(_aligned(profile, shift) - reference[:, :, 1:-1]), axis=2)
        window = sums(error * shared) / np.maximum(0.65 * width, count)
        worst = np.minimum(worst, window.max(axis=1))
    direct = supported & (worst <= 3)
    if direct.all():
        return direct & ~gap

    # Interference in very quiet bands can dominate an unweighted dB
    # difference. Check peak-relative contrasts with no band shift, and
    # require a single gain adjustment to explain every loud interval.
    size = np.maximum(1, shared.sum(axis=1))
    ratio = size >= 0.90 * np.maximum(loud.sum(axis=1), active.sum(axis=1))
    local = sums(active ^ loud).max(axis=1) < width / 2
    difference = np.abs(_contrast(profile) - _contrast(reference)).mean(axis=2)
    residual = env - base
    gain = (residual * shared).sum(axis=1, keepdims=True) / size[:, None]
    drift = np.abs(residual - gain)

    def maximum(error):
        return (sums(error * shared) / np.maximum(0.65 * width, count)).max(axis=1)

    coverage = ratio & local & (shared.sum(axis=1) >= width)
    mean = (difference * shared).sum(axis=1) <= 1.15 * size
    peak = maximum(difference) < 1.5
    contrast = mean & peak
    stable = maximum(drift) <= 1.25
    alternative = supported & coverage & contrast & stable
    # Count each rejected eligible window once, without keeping timestamps
    # or a history of cell measurements.
    pending = ~(gap | direct)
    record("reject_support", pending & ~supported)
    record("reject_coverage", pending & supported & ~coverage)
    record("reject_contrast", pending & supported & coverage & ~contrast)
    record("reject_drift", pending & supported & coverage & contrast & ~stable)
    record("contrast_only", pending & alternative)
    if counts is not None:
        # Partition each rejection category. The two *_alone counters are
        # separate subsets, never additional rejections or measurements.
        missed = pending & supported & ~coverage
        failed = pending & supported & coverage & ~contrast
        if missed.any():
            record("coverage_ratio", missed & ~ratio)
            record("coverage_local", missed & ratio & ~local)
            record("coverage_minimum", missed & ratio & local)
            record("coverage_alone", missed & contrast & stable)
        if failed.any():
            record("contrast_mean", failed & ~mean & peak)
            record("contrast_peak", failed & mean & ~peak)
            record("contrast_both", failed & ~mean & ~peak)
            record("contrast_alone", failed & stable)
    return (direct | alternative) & ~gap


class SoundMatch:
    """Live mono stream, one reference. All timestamps are in milliseconds.

    Use one instance per source and reset on any source change. Mark a new
    reference at a chunk boundary with begin, feed contiguous chunks, then
    end at the last supplied boundary. The boolean from end indicates whether
    the observation had sufficient duration and variation. Subsequent feed
    results concern the best window newly completed in that call. Overlapping
    windows can describe the same event. None means no fresh comparison.
    """

    def __init__(self, sample_rate, *, max_reference_ms=12000, threshold=0.80, complete=False):
        if type(sample_rate) is not int or not 4000 <= sample_rate <= 192000:
            raise ValueError("expected an integer sample rate in Hz")
        if not isfinite(max_reference_ms) or max_reference_ms < 200 or not 0 < threshold <= 1:
            raise ValueError("invalid duration or threshold")
        self._rate = sample_rate
        self._complete = complete
        self._threshold = max(threshold, 0.90) if complete else threshold
        self._step = round(sample_rate * 0.020)
        self._limit = max_reference_ms
        # Pool the positive spectrum into wide bands immediately. No inverse
        # transform or complex coefficient is available to the matcher.
        self._edges = np.unique(np.rint(np.geomspace(1, self._step // 2 + 1, 15)).astype(int))
        self._widths = np.diff(self._edges)
        self._tolerance = max(0.5, 1000 / sample_rate)
        self.reset()

    def reset(self):
        self._counts = dict(compared=0, similar=0, eligible=0, coherent=0)
        self._mode = "idle"
        self._last = None
        self._begin = None
        self._template = None
        self._reference = []
        self._uncertainty = 0.0
        self._unverified_quiet = False
        self._lengths = self._indexes = None
        self._window = self._times = None
        self._clear_pending()

    def counts(self):
        """Aggregate window counts only. No signal or time series."""
        return dict(sorted(self._counts.items()))

    def _clear_pending(self):
        self._sum = np.zeros(len(self._widths), np.float64)
        self._cell_power = 0.0
        self._used = 0
        self._count = 0
        self._cell_start = None
        if self._window is not None:
            self._window.fill(0)
            self._times.fill(0)

    def begin(self, start_ms):
        """Discard any earlier reference and open a new live interval."""
        stamp = _clock(start_ms)
        if self._last is not None and stamp < self._last - self._tolerance:
            raise ValueError("reference cannot reach into the past")
        self.reset()
        self._begin = self._last = stamp
        self._mode = "learning"

    def _isolated_prefix(self, level, active, breaks, interval):
        """The entire capture uncertainty must fit between complete quiet cells."""
        if self._unverified_quiet or len(breaks) != 1 or not isinstance(interval, tuple) or len(interval) != 2:
            return None
        if not all(type(t) in (int, float) and isfinite(t) for t in interval):
            return None
        cut = active[breaks[0]] + 1
        later = active[breaks[0] + 1]
        cell = 1000 * self._step / self._rate
        lo, hi = interval
        quiet_start = self._begin + cut * cell + self._uncertainty
        quiet_end = self._begin + later * cell - self._uncertainty
        if not (
            (later - cut) * cell > 480
            and quiet_start < lo <= hi < quiet_end
            and np.all(level[cut:later] < -68)
        ):
            return None
        # A stronger second event must not determine which parts of the
        # first event are retained. Reject any internal split in that prefix.
        prefix = level[:cut]
        principal = np.flatnonzero(prefix >= max(-68, int(prefix.max()) - _ACTIVITY_DB))
        if np.any(np.diff(principal) * cell > 480):
            return None
        return principal[0]

    def end(self, end_ms, *, isolated=False, search_interval=None):
        stamp = _clock(end_ms)
        if self._mode not in ("learning", "broken"):
            raise ValueError("no reference is open")
        if abs(stamp - self._last) > self._tolerance:
            raise ValueError("end at the last supplied chunk boundary")
        self._mode = "idle"
        self._clear_pending()
        rows, self._reference = self._reference, []
        if isolated and rows:
            # A delayed screen-phase update can extend an isolated reference
            # past a silence into the next sound. Only use the first complete
            # burst, with short internal pauses preserved. Never seek or replay.
            level = np.asarray([int(row[0]) for row in rows])
            active = np.flatnonzero(level >= max(-68, int(level.max()) - _ACTIVITY_DB))
            if not active.size:
                return False
            breaks = np.flatnonzero(np.diff(active) * self._step / self._rate > 0.48)
            first = active[0]
            end = active[breaks[0]] if breaks.size else active[-1]
            if self._complete and breaks.size:
                # A long quiet interval can split a single complex event.
                # Comparable energy in a later burst requires independent
                # evidence of separation. Never stitch the two sounds together.
                power = 10.0 ** ((level - level.max()) / 10.0)
                if power[: end + 1].sum() <= 2 * power[end + 1 :].sum():
                    first = self._isolated_prefix(level, active, breaks, search_interval)
                    if first is None:
                        self._counts["ambiguous_burst"] = 1
                        return False
                    self._counts["screen_separated"] = 1
            rows = rows[first : end + 1]
        n = len(rows)
        if n < 8:
            return False
        template = _represent(np.asarray(rows)[None])
        if template[3][0] < 0.4:
            return False
        # Uniform dilation hypotheses are relative to the measured duration.
        # Precompute the time lookup to bound work on the live path.
        margin = max(1, round(n * 0.09))
        lengths = np.unique(np.rint(np.linspace(n - margin, n + margin, min(13, 2 * margin + 1))).astype(int))
        self._lengths = lengths
        self._indexes = -1 - np.rint((lengths[:, None] - 1) * np.linspace(1, 0, n)).astype(int)
        self._window = np.zeros((2 * int(lengths[-1]), len(self._widths) + 1), np.int8)
        self._times = np.zeros(len(self._window), np.float64)
        self._template = template
        self._mode = "search"
        return True

    def _pool(self, part):
        # This fragment is consumed here, including when the chunk cuts a
        # cell in two. Only band energies cross chunk boundaries.
        if len(part) < 8:
            return
        taper = np.hanning(len(part))
        local = (part - part.mean()) * taper
        power = np.abs(np.fft.rfft(local, n=self._step)) ** 2
        pooled = np.add.reduceat(power, self._edges[:-1])
        self._sum += pooled * (2 * len(part) / (self._step * np.dot(taper, taper)))

    def _feature(self):
        power = self._sum / self._step
        energy = power.sum()
        # Retain 1 dB level and coarse relative band density only.
        loudness = 10 * np.log10(max(energy, 1e-12))
        relative = power * self._widths.sum() / (max(energy, 1e-12) * self._widths)
        profile = 10 * np.log10(np.maximum(relative, 1e-4))
        result = np.empty(len(power) + 1, np.int8)
        result[0] = round(min(1, max(-120, loudness)))
        result[1:] = np.rint(profile)
        self._sum.fill(0)
        self._used = 0
        return result

    def _compare(self, feature, stamp):
        capacity = int(self._lengths[-1])
        i = self._count % capacity
        self._window[i] = self._window[i + capacity] = feature
        self._times[i] = self._times[i + capacity] = self._cell_start
        self._count += 1
        if self._count < self._lengths[0]:
            return None
        stop = i + capacity + 1
        valid = self._lengths <= self._count
        rows = self._window[stop + self._indexes[valid]]
        similarity, confidence = _similarity(self._template, rows)
        accepted = (similarity >= self._threshold) & (confidence >= 0.4)
        self._counts["compared"] += len(rows)
        self._counts["similar"] += int(np.count_nonzero(similarity >= min(0.80, self._threshold)))
        self._counts["eligible"] += int(np.count_nonzero(accepted))
        if self._complete and accepted.any():
            accepted[accepted] = _consistent(self._template, rows[accepted], counts=self._counts)
        self._counts["coherent"] += int(np.count_nonzero(accepted))
        j = int(np.argmax(confidence + accepted))
        score = float(similarity[j])
        certainty = float(confidence[j])
        return dict(
            matched=bool(accepted[j]),
            similarity=round(score, 4),
            confidence=round(certainty, 4),
            start_ms=round(float(self._times[stop - self._lengths[j]]), 3),
            end_ms=round(stamp, 3),
        )

    def feed(self, mono, start_ms, end_ms):
        """Accept current float PCM in [-1,1] or signed integer PCM. Never replay."""
        start, end = _clock(start_ms), _clock(end_ms)
        x = np.asarray(mono)
        if x.ndim != 1 or not x.size or x.dtype.kind not in "fi":
            raise ValueError("expected nonempty mono float or signed integer PCM")
        if end <= start or abs((end - start) - 1000 * len(x) / self._rate) > self._tolerance:
            raise ValueError("sample count and time interval disagree")
        if self._last is not None and (start < self._last - self._tolerance or end <= self._last):
            raise ValueError("out-of-order audio interval")
        if x.dtype.kind == "i":
            x = x.astype(np.float32) / float(-np.iinfo(x.dtype).min)
        elif not np.isfinite(x).all() or np.max(np.abs(x)) > 1:
            raise ValueError("expected finite normalized PCM")
        if self._last is not None and start > self._last + self._tolerance:
            self._clear_pending()
            if self._mode == "learning":
                self._reference.clear()
                self._mode = "broken"
        self._last = end
        if self._mode == "learning" and end - self._begin > self._limit + self._tolerance:
            self._reference.clear()
            self._clear_pending()
            self._mode = "broken"
        if self._mode not in ("learning", "search"):
            return _unknown(end)
        verify = self._complete and self._mode == "learning"
        if verify:
            # Per-chunk timestamp rounding can accumulate over a reference.
            offset = self._step * len(self._reference) + self._used
            nominal = self._begin + 1000 * offset / self._rate
            nominal_end = nominal + 1000 * len(x) / self._rate
            self._uncertainty = max(self._uncertainty, abs(start - nominal), abs(end - nominal_end))
        best = None
        offset = 0
        while offset < len(x):
            take = min(self._step - self._used, len(x) - offset)
            if not self._used:
                self._cell_start = start + (end - start) * offset / len(x)
            part = x[offset : offset + take]
            if verify:
                self._cell_power += float(np.dot(part, part))
            self._pool(part)
            self._used += take
            offset += take
            if self._used < self._step:
                continue
            feature = self._feature()
            if self._mode == "learning":
                # Tapering and very short fragments can hide energy. A
                # disagreement about silence disqualifies visual separation.
                if verify and feature[0] < -68 and self._cell_power >= self._step * 10 ** (-68 / 10):
                    self._unverified_quiet = True
                self._cell_power = 0.0
                self._reference.append(feature)
                continue
            stamp = start + (end - start) * offset / len(x)
            hit = self._compare(feature, stamp)
            if hit is not None and (
                best is None or (hit["matched"], hit["confidence"]) > (best["matched"], best["confidence"])
            ):
                best = hit
        return best if best is not None else _unknown(end)
