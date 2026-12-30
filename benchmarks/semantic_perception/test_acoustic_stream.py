"""CPU-only synthetic noise checks for callback and foreground timing."""

import json
from threading import Event, Thread
import weakref

import numpy as np
import pytest

if __package__:
    from .acoustic_stream import AcousticStream
    from .audio_response import Responses
else:
    from acoustic_stream import AcousticStream
    from audio_response import Responses


def noise(seed=27):
    rng = np.random.default_rng(seed)
    n = 10240
    knots = np.r_[0, np.sort(rng.uniform(0.03, 0.97, 13)), 1]
    weights = np.r_[0.0001, rng.uniform(size=13) ** 3, 0.0001]
    level = np.interp(np.linspace(0, 1, n), knots, weights)
    values = rng.standard_normal(n) * level
    return np.rint(24000 * values / np.max(np.abs(values))).astype("<i2")


def packets(stream, samples, start, *, jitter=False, step=160, flags=0):
    for i in range(0, len(samples), step):
        delta = 0.0
        if jitter and i and i + step < len(samples):
            delta = 2.75 if i // step % 2 else -2.75
        stream.feed(start + i / 16 + delta, flags, samples[i : i + step].tobytes(), False)


def waiting(*, jitter=False):
    samples = noise()
    stream = AcousticStream(16000)
    stream.phase("learn", 1000)
    packets(stream, samples, 1000, jitter=jitter)
    stream.phase("search", 1640)
    return stream, samples


def _two_bursts():
    data = noise()
    rng = np.random.default_rng(317)
    data[:320] = rng.integers(-15000, 15000, 320)
    data[-320:] = rng.integers(-15000, 15000, 320)
    gap = np.zeros(540 * 16, dtype="<i2")
    return data, np.concatenate([data, gap, data])


@pytest.mark.parametrize("queued", [False, True])
def test_visual_bound_can_validate_a_reference_but_never_moves_live_switch_backwards(queued):
    data, burst = _two_bursts()
    s = AcousticStream(isolated=True, complete=True)
    assert s.phase("learn", 1000)
    if not queued:
        packets(s, burst, 1000)
    assert s.phase("search", 2819, clock=lambda: 2820, expires_ms=2840, search_by_ms=1850)
    if queued:
        packets(s, burst, 1000)
    assert not s.poll(2820)
    counts = s.counts()
    assert counts["armed"] == counts["screen_separated"] == 1
    assert counts["compared"] == 0 and all(type(n) is int for n in counts.values())
    packets(s, data, 2820)
    assert s.poll(3460)["start_ms"] == 2820


@pytest.mark.parametrize("capture", [None, 1000, 1642, 2179, 2340, 2820, 2830, float("nan")])
def test_screen_capture_must_be_causal_and_inside_the_gap_even_after_clock_uncertainty(capture):
    data, burst = _two_bursts()
    s = AcousticStream(isolated=True, complete=True)
    assert s.phase("learn", 1000)
    packets(s, burst, 1000, jitter=True)
    assert not s.phase("search", 2819, clock=lambda: 2820, expires_ms=2840, search_by_ms=capture)
    assert s.counts()["ambiguous_burst"] == 1
    packets(s, data, 2820)
    assert not s.poll(3460)


def test_visual_evidence_cannot_repair_a_late_clock_or_survive_a_new_reference():
    _, burst = _two_bursts()
    s = AcousticStream(isolated=True, complete=True)
    assert s.phase("learn", 1000)
    packets(s, burst, 1000)
    assert not s.phase("search", 2818, clock=lambda: 2819, expires_ms=2840, search_by_ms=1850)
    assert s.counts()["late_search"] == 1
    assert s.phase("learn", 3000)
    packets(s, burst, 3000)
    assert not s.phase("search", 4820)
    assert s.counts()["ambiguous_burst"] == 1


def test_temporary_clock_drift_cannot_be_hidden_by_a_correct_final_timestamp():
    _, burst = _two_bursts()
    s = AcousticStream(isolated=True, complete=True)
    assert s.phase("learn", 1000)
    packets_count = len(burst) // 160
    for i, packet in enumerate(burst.reshape(packets_count, 160)):
        shift = 4 * min(i, 5, packets_count - i - 1)
        s.feed(1000 + 10 * i + shift, 0, packet.tobytes(), False)
    assert not s.phase("search", 2819, clock=lambda: 2820, expires_ms=2840, search_by_ms=1850)
    assert s.counts()["ambiguous_burst"] == 1


@pytest.mark.parametrize("valid", [True, False])
def test_live_screen_receipt_and_stream_are_both_required_to_accept_later_noise(valid):
    data, burst = _two_bursts()
    s = AcousticStream(isolated=True, complete=True)
    action = Responses({}, dict(selection="respond", review=False), s, lambda **row: None)

    def observe(n, ms, title=None):
        objects = []
        if title:
            receipt = dict(seq=4, ms=1800 if valid else 1801)
            objects.append(dict(
                id=3, status="observed", since=4, text=title,
                evidence={"text": receipt}, box=[10, 40, 70, 55],
            ))
        state = dict(
            stream="surface", epoch=1, seq=n, phase="quiet", ms=ms,
            expires_ms=ms + 120, reset=None, objects=objects,
        )
        return action.observe(state, lambda: ms)

    assert not observe(0, 1000, "Learn the sample")
    for n in range(1, 10):
        assert not observe(n, 1000 + n * 200)
    packets(s, burst, 1000)
    assert not observe(10, 2820, "Listening now")
    assert not s.counts()["compared"]
    packets(s, data, 2820)
    reply = observe(11, 3460, "Listening now")
    assert bool(reply) is valid
    if reply:
        assert reply["start_ms"] >= 2820 and reply["end_ms"] <= 3460


def test_diagnostics_only_expose_counts_and_preserve_rejected_windows():
    stream = AcousticStream(complete=True)
    stream.phase("learn", 1000)
    samples = noise()
    packets(stream, samples, 1000)
    stream.phase("search", 1640)
    packets(stream, samples, 1640)
    assert stream.poll(2280)
    counts = stream.counts()
    assert counts["references"] == counts["armed"] == 1
    assert 0 < counts["coherent"] <= counts["eligible"] <= counts["similar"] <= counts["compared"]
    assert counts["clock_verified"] > 0
    counts.clear()
    stream.feed(2280, 1, samples[:160].tobytes(), False)
    assert not stream.poll(2300)
    stream.phase("learn", 2400)
    packets(stream, np.zeros_like(samples), 2400)
    stream.phase("search", 3040)
    result = stream.counts()
    assert result["references"] == 2 and result["armed"] == 1
    assert result["capture_gap"] == 1 and result["invalid_reference"] == 1
    assert set(result) <= {
        "references",
        "armed",
        "capture_gap",
        "invalid_reference",
        "clock_mismatch",
        "compared",
        "similar",
        "eligible",
        "coherent",
        "clock_verified",
        "stale",
        "dropped",
    }
    assert all(type(v) is int for v in result.values())
    json.dumps(result)


def test_capture_boundaries_and_jitter_allow_a_live_match():
    stream, samples = waiting(jitter=True)
    assert stream.poll(1640) is None
    packets(stream, samples, 1640, jitter=True)
    result = stream.poll(2280)
    assert result and result["matched"] is True
    assert result["confidence"] > 0.9 and result["similarity"] > 0.9
    assert result["start_ms"] == pytest.approx(1640)
    assert result["end_ms"] == pytest.approx(2280)
    assert set(result) == {"matched", "start_ms", "end_ms", "confidence", "similarity"}
    json.dumps(result, allow_nan=False)
    result["confidence"] = 0
    assert stream.poll(2320)["confidence"] > 0.9
    assert stream.poll(2450) is None
    assert stream.poll(2280) is None


@pytest.mark.parametrize("stamp,accepted", [(1639.9, False), (1640, True), (1640.1, False), (1638.0, False)])
def test_live_switch_reads_clock_under_lock_and_never_rewinds_or_outlives_the_view(stamp, accepted):
    stream = AcousticStream()
    data = noise()
    stream.phase("learn", 1000)
    packets(stream, data, 1000)
    called = []

    def clock():
        called.append(stream._lock.locked())
        return stamp

    # The screen was checked just before the last packet was consumed.
    assert stream.phase("search", 1639, clock=clock, expires_ms=1640) is accepted
    assert called == [True]
    packets(stream, data, 1640)
    assert bool(stream.poll(2280)) is accepted


def test_learning_and_search_split_a_single_queued_packet_at_sample_boundaries():
    samples = noise()
    stream = AcousticStream()
    # The first and last fractional samples of the learning range straddle
    # markers, so neither is evidence for the adjacent interval.
    start = 1000.0
    prefix = 75
    begin = start + prefix / 16 - 0.02
    switch = start + (prefix + len(samples)) / 16 + 0.03
    finish = start + (prefix + 1 + 2 * len(samples)) / 16
    stream.phase("learn", begin)
    stream.phase("search", switch)
    packet = np.r_[np.zeros(prefix, dtype="<i2"), samples, np.array([1], dtype="<i2"), samples]
    stream.feed(start, 0, packet.tobytes(), False)
    assert stream.poll(finish - 0.01) is None
    match = stream.poll(finish)
    assert match and match["start_ms"] == pytest.approx(finish - 640)
    assert match["start_ms"] >= switch
    assert match["end_ms"] == pytest.approx(finish)


def test_reference_may_not_extend_back_before_marker_or_beyond_late_transition():
    samples = noise()
    s = AcousticStream()
    s.phase("learn", 1600)
    packets(s, samples, 1000)
    s.phase("search", 1640)
    packets(s, samples, 1640)
    assert s.poll(2280) is None
    s.phase("learn", 2300)
    packets(s, samples, 2300)
    s.phase("search", 2930)
    packets(s, samples, 2940)
    assert s.poll(3580) is None
    assert s.counts()["late_search"] == 1


@pytest.mark.parametrize(
    "qpc,flags,dropped",
    [
        (2280, 1, False),
        (2280, 4, False),
        (2280, 0, True),
        (2270, 0, False),
        (2260, 0, False),
        (2300, 0, False),
        (float("nan"), 0, False),
    ],
)
def test_unreliable_packet_revokes_a_previously_available_match(qpc, flags, dropped):
    s, x = waiting()
    packets(s, x, 1640)
    assert s.poll(2280)
    s.feed(qpc, flags, x[:160].tobytes(), dropped)
    assert s.poll(2285) is None
    packets(s, x, 2310)
    assert s.poll(2950) is None


def test_explicit_silence_does_not_use_nonzero_payload():
    s, x = waiting()
    packets(s, x, 1640, flags=2)
    assert s.poll(2280) is None


def test_search_without_learning_and_silent_learning_are_unarmed():
    s = AcousticStream()
    s.phase("search", 1000)
    x = noise()
    packets(s, x, 1000)
    assert s.poll(1640) is None
    s.phase("learn", 1700)
    packets(s, x, 1700, flags=2)
    s.phase("search", 2340)
    packets(s, x, 2340)
    assert s.poll(2980) is None
    assert s.counts()["missing_learn"] == 1


def test_incomplete_search_and_interrupted_learning_never_match():
    s, x = waiting()
    packets(s, x[:3000], 1640)
    assert s.poll(1840) is None
    s.phase("learn", 1900)
    packets(s, x[:5120], 1900)
    packets(s, x[5120:], 2230)
    s.phase("search", 2550)
    packets(s, x, 2550)
    assert s.poll(3190) is None


def test_reset_and_older_commands_cannot_reuse_a_match():
    s, x = waiting()
    packets(s, x, 1640)
    assert s.poll(2280)
    s.phase("reset", 2282)
    assert s.poll(2283) is None
    s.phase("learn", 1000)
    packets(s, x, 1000)
    s.phase("search", 1640)
    packets(s, x, 1640)
    assert s.poll(2300) is None
    s.phase("learn", 2400)
    packets(s, x, 2400)
    s.phase("search", 3040)
    packets(s, x, 3040)
    assert s.poll(3680)


def test_different_events_and_malformed_callbacks_are_rejected():
    s, x = waiting()
    packets(s, noise(2), 1640)
    assert s.poll(2280) is None
    s.feed(2280, 0, b"", False)
    packets(s, x, 2280)
    assert s.poll(2920) is None


def test_does_not_retain_callback_memory():
    s = AcousticStream()
    s.phase("learn", 1000)

    def invoke():
        samples = noise()[:93].copy()
        pointer = weakref.ref(samples)
        s.feed(1000, 0, samples, False)
        return pointer

    pointer = invoke()
    assert pointer() is None


def test_flagged_packet_entirely_before_interval_cannot_affect_its_reference():
    s = AcousticStream()
    x = noise()
    s.phase("learn", 1000)
    s.feed(950, 1, x[:160].tobytes(), True)
    packets(s, x, 1000)
    s.phase("search", 1640)
    packets(s, x, 1640)
    assert s.poll(2280)


def test_new_learning_cannot_reuse_an_already_consumed_search_interval():
    s, x = waiting()
    packets(s, x, 1640)
    s.phase("learn", 1800)
    packets(s, x, 1800)
    s.phase("search", 2440)
    packets(s, x, 2440)
    assert s.poll(3080) is None


def test_small_but_continuous_gaps_are_not_packet_jitter():
    s, x = waiting()
    for i in range(0, len(x), 160):
        s.feed(1640 + 12 * (i // 160), 0, x[i : i + 160].tobytes(), False)
    assert s.poll(2410) is None


def test_next_positive_observation_replaces_a_held_match():
    s, x = waiting()
    packets(s, x, 1640)
    first = s.poll(2280)
    packets(s, x, 2280)
    second = s.poll(2920)
    assert second["start_ms"] >= first["end_ms"]


def test_delayed_worker_and_foreground_reset_use_independent_calls():
    s = AcousticStream()
    x = noise()
    scheduled = Event()
    pending = Event()
    finished = Event()

    def deliver():
        if scheduled.wait(3):
            packets(s, x, 1000)
            packets(s, x, 1640)
            pending.set()
            if finished.wait(3):
                packets(s, x, 2280)

    worker = Thread(target=deliver)
    worker.start()
    try:
        s.phase("learn", 1000)
        s.phase("search", 1640)
        scheduled.set()
        assert pending.wait(3)
        assert s.poll(2280)
        s.phase("reset", 2281)
    finally:
        finished.set()
        worker.join(4)
    assert not worker.is_alive()
    assert s.poll(2920) is None
