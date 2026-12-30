"""Live timing and noise-only tests. No audio device or files."""

import json
import weakref

import numpy as np
import pytest

from freefall.perception.sound_match import SoundMatch


def noise(seed=9, rate=16000, seconds=0.72):
    n = round(seconds * rate)
    rng = np.random.default_rng(seed)
    envelope = np.interp(
        np.linspace(0, 1, n),
        np.r_[0, np.sort(rng.uniform(0.04, 0.96, 10)), 1],
        np.r_[0.0002, rng.uniform(0.03, 1, 10) ** 3, 0.0002],
    )
    base = rng.standard_normal(n)
    smooth = np.convolve(base, np.ones(7) / np.sqrt(7), mode="same")
    balance = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 6), rng.uniform(size=6))
    values = ((1 - balance) * base + balance * smooth) * envelope
    return (0.65 * values / np.max(np.abs(values))).astype(np.float32)


def test_isolated_reference_does_not_keep_late_unrelated_noise():
    s = SoundMatch(16000)
    sample = noise()
    sample_period = np.concatenate([np.zeros(3200), sample, np.zeros(11200), noise(15)[:3520]])
    s.begin(0)
    end = len(sample_period) / 16
    s.feed(sample_period, 0, end)
    assert s.end(end, isolated=True)
    result = s.feed(sample, end, end + len(sample) / 16)
    assert result["matched"]
    assert result["start_ms"] >= end


@pytest.mark.parametrize("seed", [804, 1205])
def test_complete_reference_cannot_be_a_short_prefix_before_another_burst(seed):
    # Independent low-energy stretches in irregular random noise can split
    # a reference. A loud later burst cannot be silently omitted.
    x = np.convolve(noise(seed, seconds=1.2), np.ones(13) / 13, mode="same")
    s = SoundMatch(16000, complete=True)
    s.begin(0)
    blocks(s, x, block=170)
    assert not s.end(1200, isolated=True)
    assert s.counts()["ambiguous_burst"] == 1
    assert not any(r["matched"] for r in blocks(s, x, 1200, block=170))


def _separated_noise(*, quiet_ms=620, residual=False, third=False):
    rng = np.random.default_rng(801)
    gains = rng.uniform(0.06, 0.9, size=32)
    gains[[0, -1]] = 0.8
    first = rng.uniform(-1.0, 1.0, 10240) * gains.repeat(320)
    gap = np.zeros(quiet_ms * 16)
    if residual:
        gap[:] = rng.uniform(-0.003, 0.003, gap.size)
    parts = [first, gap, first]
    if third:
        parts.extend((gap, first))
    return first, np.concatenate(parts)


def test_complete_reference_can_exclude_a_later_burst_only_with_independent_screen_evidence():
    first, packet = _separated_noise()
    s = SoundMatch(16000, complete=True)
    end = 1000 + len(packet) / 16
    s.begin(1000)
    s.feed(packet, 1000, end)
    assert s.end(end, isolated=True, search_interval=(1740, 1760))
    assert s.counts()["screen_separated"] == 1
    assert not s.counts()["compared"]
    assert s.feed(first, end, end + len(first) / 16)["matched"]


@pytest.mark.parametrize(
    "bounds,options",
    [
        ((1630, 1641), {}), ((1640, 1660), {}), ((2250, 2260), {}), ((2250, 2270), {}),
        ((1700, 1699), {}), ((float("nan"), 1790), {}), ((1750, 1800), dict(quiet_ms=480)),
        ((1750, 1800), dict(residual=True)), ((1750, 1800), dict(third=True)),
        ((3000, 3100), dict(third=True)),
    ],
)
def test_uncertain_or_nonisolated_visual_boundary_keeps_prefix_rejected(bounds, options):
    first, packet = _separated_noise(**options)
    s = SoundMatch(16000, complete=True)
    end = 1000 + len(packet) / 16
    s.begin(1000)
    s.feed(packet, 1000, end)
    assert not s.end(end, isolated=True, search_interval=bounds)
    assert s.counts()["ambiguous_burst"] == 1
    assert not s.feed(first, end, end + len(first) / 16)["matched"]


def test_fragments_too_small_for_the_signal_pool_are_not_proof_of_silence():
    first, _ = _separated_noise()
    s = SoundMatch(16000, complete=True)
    s.begin(1000)
    s.feed(first, 1000, 1640)
    # Every payload carries random noise, but the normal feature extractor
    # cannot resolve a fragment this short.
    blocks(s, first, 1640, block=4)
    s.feed(first, 2280, 2920)
    assert not s.end(2920, isolated=True, search_interval=(1800, 1830))
    assert s.counts()["ambiguous_burst"] == 1


def test_cell_time_rounding_may_not_accumulate_into_false_visual_separation():
    _, packet = _separated_noise()
    s = SoundMatch(16000, complete=True)
    s.begin(1000)
    t = 1000
    for part in packet.reshape(-1, 320):
        s.feed(part, t, t + 20.4)
        t += 20.4
    # Nominally quiet at this time, but the actual first event is still active.
    assert not s.end(t, isolated=True, search_interval=(1649, 1650))
    assert s.counts()["ambiguous_burst"] == 1


@pytest.mark.parametrize("seed", [9, 19, 29])
def test_complete_match_needs_local_agreement_inside_a_similar_noise_envelope(seed):
    ref = noise(seed, seconds=1.2)
    changed = ref.copy()
    width = len(ref) // 6
    i = int(np.argmax(np.convolve(ref**2, np.ones(width), mode="valid")))
    region = changed[i : i + width]
    energy = np.linalg.norm(region)
    region[:] = np.convolve(region, np.ones(23) / 23, mode="same")
    region *= energy / np.linalg.norm(region)

    def matches(sample):
        s = SoundMatch(16000, complete=True)
        s.begin(0)
        blocks(s, ref, block=160)
        assert s.end(len(ref) / 16, isolated=True)
        return any(r["matched"] for r in blocks(s, np.r_[sample, np.zeros(1120)], len(ref) / 16, block=160))

    assert matches(ref * 0.6)
    assert matches(np.r_[np.zeros(109), ref * 0.35])
    assert not matches(changed)


@pytest.mark.parametrize("block", [160, 320])
@pytest.mark.parametrize("seed", [0, 5, 11])
@pytest.mark.parametrize("gap", ["reference", "candidate", "both", "neither"])
def test_complete_match_requires_presence_below_loud_intersection(seed, block, gap):
    rng = np.random.default_rng(seed)
    n = 19200
    noise_input = rng.uniform(-1, 1, n)
    envelope = np.interp(np.arange(n), np.arange(0, n, 960), rng.uniform(0.01, 0.6, n // 960))
    envelope[640:3520] *= 0.02
    envelope[7680:10880] = 0.034
    reference = noise_input * envelope
    candidate = reference.copy()
    # This entire interval contributes to reference activity but lies
    # below the common loud mask. A shared pause is legitimate.
    if gap in ("reference", "both"):
        reference[8000:10560] = 0
    if gap in ("candidate", "both"):
        candidate[8000:10560] = 0
    if gap == "neither":
        candidate *= 0.24
    m = SoundMatch(16000, complete=True)
    m.begin(0)
    blocks(m, reference, block=block)
    assert m.end(1200, isolated=True)
    reports = blocks(m, np.r_[candidate, np.zeros(1600)], 1200, block=block)
    agree = gap in ("both", "neither")
    assert any(r["matched"] for r in reports) is agree
    counts = m.counts()
    assert counts["eligible"] > 0
    if not agree:
        assert counts["reject_gap"] > 0
    _check_rejections(counts)


def _check_rejections(counts):
    reasons = ("reject_gap", "reject_support", "reject_coverage", "reject_contrast", "reject_drift")
    assert counts["eligible"] == counts["coherent"] + sum(counts.get(k, 0) for k in reasons)
    assert all(type(v) is int and v >= 0 for v in counts.values())
    _check_diagnostics(counts)


def _check_diagnostics(counts):
    family = ("coverage_ratio", "coverage_local", "coverage_minimum")
    contrast = ("contrast_mean", "contrast_peak", "contrast_both")
    assert sum(counts.get(k, 0) for k in family) == counts.get("reject_coverage", 0)
    assert sum(counts.get(k, 0) for k in contrast) == counts.get("reject_contrast", 0)
    assert counts.get("coverage_alone", 0) <= counts.get("reject_coverage", 0)
    assert counts.get("contrast_alone", 0) <= counts.get("reject_contrast", 0)


def blocks(matcher, x, start=0, rate=16000, block=320):
    out = []
    for offset in range(0, len(x), block):
        lo = start + 1000 * offset / rate
        interval = x[offset : offset + block]
        hi = lo + 1000 * len(interval) / rate
        out.append(matcher.feed(interval, lo, hi))
    return out


def learn(reference, rate=16000, block=320, **options):
    matcher = SoundMatch(rate, **options)
    matcher.begin(0)
    captures = blocks(matcher, reference, rate=rate, block=block)
    assert all(report["matched"] is None for report in captures)
    stamp = 1000 * len(reference) / rate
    assert matcher.end(stamp)
    return matcher, stamp


def compare(reference, sample, block=320):
    matcher, stamp = learn(reference)
    stream = np.r_[np.zeros(1585), sample, np.zeros(2531)]
    return blocks(matcher, stream, stamp, block=block)


@pytest.mark.parametrize("speed,gain,block", [(1, 1, 320), (0.95, 0.15, 91), (1.07, 0.77, 480), (1, -0.4, 179)])
def test_relative_gain_time_and_non_aligned_chunks(speed, gain, block):
    ref = noise()
    altered = np.interp(np.linspace(0, len(ref) - 1, round(len(ref) * speed)), np.arange(len(ref)), ref) * gain
    reports = compare(ref, altered, block)
    best = max(reports, key=lambda s: s["confidence"])
    assert best["matched"] and best["similarity"] > 0.85
    assert set(best) == {"matched", "similarity", "confidence", "start_ms", "end_ms"}
    expected = (len(ref) + 1585) / 16
    assert abs(best["start_ms"] - expected) < 42
    assert abs(best["end_ms"] - expected - len(altered) / 16) < 42
    assert all(report["end_ms"] >= len(ref) / 16 for report in reports)
    json.dumps(reports, allow_nan=False)


def test_mild_filter_and_background_noise():
    ref = noise()
    sample = np.convolve(ref, np.ones(3) / 3, mode="same")
    sample += np.random.default_rng(99).normal(0, 0.003, len(ref))
    assert any(r["matched"] for r in compare(ref, sample))


@pytest.mark.parametrize("seed", [53, 92, 107])
@pytest.mark.parametrize("change", ["none", "reverse", "smooth", "replace", "mute"])
def test_background_perturbation_of_weak_bands_requires_complete_local_agreement(seed, change):
    # Irregular filtered noise, independent stationary interference and an
    # unaligned boundary. All perturbations are confined to a loud interval.
    source = np.convolve(noise(seed, seconds=1.2), np.hanning(23) / 11, mode="same")
    source *= 0.5 / np.max(np.abs(source))
    altered = source.copy()
    width = len(source) // 7
    start = int(np.argmax(np.convolve(source**2, np.ones(width), mode="valid")))
    region = altered[start : start + width]
    power = np.linalg.norm(region)
    if change == "reverse":
        region[:] = region[::-1].copy()
    if change == "smooth":
        region[:] = np.convolve(region, np.hanning(41) / 20, mode="same")
    if change == "replace":
        region[:] = np.random.default_rng(13 + seed).standard_normal(width)
    region *= power / np.linalg.norm(region)
    if change == "mute":
        region[:] = 0
    observed = np.r_[np.zeros(65), altered, np.zeros(1280)]
    observed += np.random.default_rng(300 + seed).normal(0, 0.003, len(observed))
    matcher = SoundMatch(16000, complete=True)
    matcher.begin(0)
    blocks(matcher, source, block=170)
    assert matcher.end(1200, isolated=True)
    reports = blocks(matcher, observed, 1200, block=170)
    _check_rejections(matcher.counts())
    if change == "none":
        assert any(report["matched"] for report in reports)
        assert 0 < matcher.counts()["contrast_only"] <= matcher.counts()["eligible"]
    else:
        assert not any(report["matched"] for report in reports)


@pytest.mark.parametrize("rate", [8000, 44100, 48000])
def test_different_source_rates_and_signed_pcm(rate):
    ref = noise(rate=rate)
    m, stamp = learn(ref, rate, rate // 100)
    pcm = (ref * 24200).astype(np.int16)
    out = blocks(m, pcm, stamp, rate, rate // 100)
    assert out[-1]["matched"]
    assert out[-1]["start_ms"] == pytest.approx(stamp)
    assert out[-1]["end_ms"] == pytest.approx(2 * stamp)


def test_reversed_random_unrelated_or_silent_windows_do_not_match():
    ref = noise()
    for sample in (ref[::-1], noise(7), noise(10), np.zeros_like(ref)):
        reports = compare(ref, sample)
        assert any(item["matched"] is False for item in reports)
        assert not any(item["matched"] for item in reports)


def test_low_information_and_too_brief_references_never_arm():
    for x in (
        np.zeros(16000),
        np.full(16000, 0.6),
        noise(seconds=0.08),
        np.clip(np.random.default_rng(32).normal(0, 0.05, 16000), -1, 1),
    ):
        matcher = SoundMatch(16000)
        matcher.begin(0)
        matcher.feed(x, 0, len(x) / 16)
        assert not matcher.end(len(x) / 16)
        result = matcher.feed(noise(), len(x) / 16, len(x) / 16 + 720)
        assert result["matched"] is None and result["confidence"] == 0


def test_interrupted_or_overlong_reference_is_discarded():
    ref = noise()
    m = SoundMatch(16000)
    m.begin(0)
    m.feed(ref[:6400], 0, 400)
    m.feed(ref[6400:], 412, 732)
    assert not m.end(732)
    m = SoundMatch(16000, max_reference_ms=400)
    m.begin(0)
    m.feed(ref, 0, 720)
    assert not m.end(720)


def test_missing_search_time_discards_old_partial_windows_but_preserves_reference():
    ref = noise()
    m, t = learn(ref)
    split = len(ref) // 2
    assert m.feed(ref[:split], t, t + 360)["matched"] is None
    assert m.feed(ref[split:], t + 410, t + 770)["matched"] is None
    assert m.feed(ref, t + 770, t + 1490)["matched"]
    m.reset()
    assert m.feed(ref, 0, 720)["matched"] is None


def test_no_stale_output_for_incomplete_cell_or_previous_reference():
    a = noise()
    m, t = learn(a)
    assert m.feed(a, t, 2 * t)["matched"]
    assert m.feed(a[:120], 2 * t, 2 * t + 7.5)["matched"] is None
    start = 2 * t + 7.5
    m.begin(start)
    m.feed(np.zeros(3200), start, start + 200)
    assert not m.end(start + 200)
    assert m.feed(a, start + 200, start + 920)["matched"] is None


def test_reference_boundaries_and_bad_inputs_are_rejected():
    m = SoundMatch(16000)
    m.begin(30)
    for chunk in (np.zeros((320, 2)), np.full(320, np.inf), np.full(320, 1.2), np.zeros(64), np.zeros(320, np.uint8)):
        with pytest.raises(ValueError):
            m.feed(chunk, 30, 50)
    m.feed(noise()[:320], 30, 50)
    with pytest.raises(ValueError):
        m.end(80)
    with pytest.raises(ValueError):
        m.feed(np.zeros(320), 30, 50)
    with pytest.raises(ValueError):
        m.begin(25)
    with pytest.raises(ValueError):
        SoundMatch(0)


def test_partial_cell_does_not_retain_the_supplied_pcm_buffer():
    m = SoundMatch(16000)
    m.begin(0)

    def send():
        samples = noise(seconds=0.413)
        pointer = weakref.ref(samples)
        m.feed(samples, 0, 413)
        return pointer

    pointer = send()
    assert pointer() is None


def test_reference_change_accepts_only_subsequent_observations():
    a = noise()
    b = noise(7)
    m, t = learn(a)
    m.begin(t)
    m.feed(b, t, 2 * t)
    assert m.end(2 * t)
    assert m.feed(a, 2 * t, 3 * t)["matched"] is False
    report = m.feed(b, 3 * t, 4 * t)
    assert report["matched"]
    assert report["start_ms"] == pytest.approx(3 * t)
