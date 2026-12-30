"""Identical features from two disjoint tracks do not support one event."""

import numpy as np
import pytest
import freefall.perception.event_examples as module


def paths(monkeypatch, before, after):
    bank = module.EventExamples()
    frame = np.full((96, 184, 3), 75, np.uint8)

    def obs(i, keys):
        return bank.update(frame, ms=i * 70, seq=i, stream="local", epoch=4, active=keys)

    results = iter(before + after)

    def motions(*args):
        sample = next(results)
        if sample is None:
            return [], [0, 0]
        x, modes = sample
        rows = []
        for j, label in enumerate(modes):
            feature = np.zeros((4,), np.float32)
            feature[label] = 1
            left = x + j * 96
            rows.append((52, [left, 24, left + 16, 41], feature))
        return rows, [0, 0]

    monkeypatch.setattr(module, "_motions", motions)
    obs(0, [])
    q = 0
    for _ in before:
        q += 1
        obs(q, [10])
    q += 1
    obs(q, [])
    assert bank.teach(10, "event")
    for _ in after:
        q += 1
        row = obs(q, [12])[12]
    return row


PAIR = [(12, [0]), (17, [1])]


@pytest.mark.parametrize("case", ["jump", "hole", "switch", "tie"])
@pytest.mark.parametrize("in_memory", [False, True])
def test_no_cross_subject_votes_or_missing_frames(monkeypatch, case, in_memory):
    bad = dict(
        jump=[(10, [0]), (136, [1])],
        hole=[(10, [0]), None, (14, [1])],
        switch=[(12, [0, 3]), (17, [3, 1])],
        tie=[(12, [0, 0]), (17, [1, 1])],
    )[case]
    row = paths(monkeypatch, bad, PAIR) if in_memory else paths(monkeypatch, PAIR, bad)
    assert row["score"] == 1
    assert row["label"] is None and row["evidence"]["reason"] == "unlinked_motion"


@pytest.mark.parametrize("offset", [0, -1, 1])
def test_real_pair_can_move_in_both_frames_and_realign(monkeypatch, offset):
    before = ([(15, [3])] if offset > 0 else []) + PAIR
    after = ([(102, [2])] if offset < 0 else []) + [(109, [0]), (107, [1])]
    row = paths(monkeypatch, before, after)
    assert row["label"] == "event" and row["score"] == 1


def test_geometry_is_checked_on_winners_not_the_first_box(monkeypatch):
    row = paths(monkeypatch, PAIR, [(20, [3, 0]), (18, [2, 1])])
    assert row["label"] == "event"
