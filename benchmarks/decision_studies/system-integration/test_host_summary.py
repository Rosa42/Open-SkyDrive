"""Synthetic clocks and host counters only."""

import pytest

from host_summary import summarize


def host(t, memory, cpu=0, freq=2100):
    return dict(
        at_ms=t, available_mib=memory, frequency_mhz=freq, cpu_total_pct=cpu, worker_cores=cpu / 10, worker_rss_mib=400
    )


def frame(seq, ms):
    return dict(event="frame", seq=seq, ms=ms, t=0)


def reset(seq, reason="time_gap"):
    return dict(event="timing", seq=seq, reset=reason, t=999999)


def test_alignment_and_exposure_use_frame_clock_and_never_future_samples():
    trace = [
        reset(0, "initial"),
        frame(0, 0),
        dict(event="sent", op="type", seq=0),
        reset(1),
        frame(1, 500),
        reset(2),
        frame(2, 1000),
        reset(3),
        frame(3, 11000),
        reset(4),
        frame(4, 22001),
        reset(5, None),
        frame(5, 25000),
    ]
    summary = summarize([host(1000, 1900), host(11000, 2048, 50, None)], {"x": trace})
    x = summary["tasks"]["x"]
    assert x["resets"] == [
        [1, 500, "time_gap", None, None, True],
        [2, 1000, "time_gap", 1900, 0, False],
        [3, 11000, "time_gap", 2048, 0, False],
        [4, 22001, "time_gap", None, None, False],
    ]
    assert x["metrics"]["available_mib"] == [2, 1900, 1974, 2048]
    assert x["metrics"]["frequency_mhz"] == [1, 2100, 2100, 2100]
    assert x["metrics"]["worker_cores"] == [1, 5, 5, 5]
    assert x["metrics"]["cpu_total_pct"] == [1, 50, 50, 50]
    assert summary["mixed_tasks"] == ["x"]
    assert summary["reset_counts"] == {"time_gap": 4}
    assert x["bands"]["low"]["seconds"] == 10
    assert x["bands"]["low"]["per_min"] == 6
    assert x["bands"]["higher"]["seconds"] == 11
    assert x["bands"]["unknown"]["seconds"] == 4
    assert x["bands"]["unknown"]["after_type"] == 1
    assert x["bands"]["unknown"]["other_per_min"] == 15


def test_task_boundary_no_crossing_cpu_or_memory_and_sensitivity():
    data = {"y": [frame(0, 12000), frame(1, 30000)], "x": [frame(0, 0), reset(1), frame(1, 5000)]}
    summary = summarize([host(1000, 500), host(14000, 2200, 99), host(24000, 2400, 12)], data)
    assert summary["tasks"]["x"]["metrics"]["cpu_total_pct"] == [0, None, None, None]
    assert summary["tasks"]["y"]["metrics"]["cpu_total_pct"] == [1, 12, 12, 12]
    assert summary["tasks"]["y"]["bands"]["unknown"]["seconds"] == 2
    assert summary["mixed_tasks"] == [] and summary["omitted_task"] == "x"
    assert summary["all"]["low"]["resets"] == 1
    assert summary["without_peak"]["low"]["per_min"] is None


def test_missing_window_has_no_imputed_cpu_or_memory():
    data = {"x": [frame(0, 100), reset(1), frame(1, 1500)]}
    summary = summarize([host(1, 1600), host(2000, 2500)], data)
    assert summary["in_window_samples"] == 0
    assert summary["tasks"]["x"]["sample_ms"] is None
    assert summary["all"]["unknown"]["resets"] == 1
    assert summary["all"]["unknown"]["seconds"] == 1.4


@pytest.mark.parametrize(
    "rows",
    [
        [frame(0, 10), frame(1, 9)],
        [frame(0, 0), reset(3), frame(1, 2)],
        [frame(0, 0), reset(1), reset(1), frame(1, 2)],
    ],
)
def test_invalid_clocks_and_unmatched_or_repeated_resets(rows):
    with pytest.raises(ValueError):
        summarize([host(1, 700)], {"x": rows})


def test_overlapping_tasks_or_disordered_host_are_rejected():
    trace = [frame(0, 0), frame(1, 5000)]
    with pytest.raises(ValueError):
        summarize([host(1, 700)], {"x": trace, "y": trace})
    with pytest.raises(ValueError):
        summarize([host(2, 700), host(1, 730)], {"x": trace})
