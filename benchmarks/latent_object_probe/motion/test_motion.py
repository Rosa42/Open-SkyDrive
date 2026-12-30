"""Small invariants, no weights or frames required."""

from dataclasses import replace

import numpy as np
import pytest

from association import associate, events, solve, timeline
from stimuli import TEST, triple


def test_ambiguous_histories_have_identical_inputs():
    for seed in TEST:
        x, y = [triple(seed, case) for case in ("hidden_swap", "hidden_stay")]
        assert x[-1][1] == y[-1][1][::-1]
        for (a, _), (b, _) in zip(x, y, strict=True):
            np.testing.assert_array_equal(a.image, b.image)
            np.testing.assert_array_equal(a.xy, b.xy)
        assert events([f for f, _ in x], np.array([0, 1])) == {"occluded", "revealed", "uncertain"}


def test_reversal_and_middle_only_events():
    seq = [f for f, _ in triple(111, "appear")]
    assert events(seq, None) == {"appeared"}
    backward = [replace(f, seq=i, ms=i * 33.33) for i, f in enumerate(reversed(seq))]
    assert events(backward, None) == {"disappeared"}
    with pytest.raises(ValueError):
        events(list(reversed(seq)), None)
    flash = [f for f, _ in triple(111, "blink")]
    assert events(flash, np.array([0, 1])) == {"transient"}


def test_ordered_occlusion_evidence():
    seq = [f for f, _ in triple(111, "covered")]
    trace = timeline(seq, np.array([0, 1]))
    assert [(rec["kind"], rec["start"], rec["end"]) for rec in trace] == [("occluded", 0, 1), ("revealed", 1, 2)]


def test_one_to_one_and_tie_policy():
    assert solve(np.ones((2, 2))) is None
    np.testing.assert_array_equal(solve(np.array([[0, 1], [0, 3]])), [1, 0])
    with pytest.raises(ValueError):
        solve(np.ones((2, 3)))


def test_invalid_order_is_rejected():
    a, b, c = [f for f, _ in triple(111, "translate")]
    with pytest.raises(ValueError):
        associate(a, c, b, None, None)
    with pytest.raises(ValueError):
        associate(a, b, b, None, None)
