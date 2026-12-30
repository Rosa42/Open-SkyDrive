"""Exercise the evidence boundary using only generated shapes and cue IDs."""

import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.motion_regions import MotionRegions

if __package__:
    from . import motion_evidence
else:
    import motion_evidence

MotionEvidence = motion_evidence.MotionEvidence


LEGEND = (("a", "elm", (3, 4, 28, 18)), ("b", "ash", (36, 4, 59, 18)))
ANCHOR = (9, 115, 34, 135)
RIGHT = [(50, 59), (55, 59), (60, 59)]
LEFT = list(reversed(RIGHT))
TURN = [RIGHT[0], RIGHT[1], RIGHT[0]]


class Feed:
    def __init__(self):
        self.bank = MotionEvidence()
        self.seq = 0
        self.ms = 0

    def tick(self, point=None, *, ids=(), preparing=False, legend=LEGEND, excluded=(),
             advance=50, skip=0, **changes):
        self.seq += 1 + skip
        self.ms += advance
        state = dict(seq=self.seq, ms=self.ms, stream="sample", epoch=1)
        state.update(changes)
        image = np.full((150, 205, 3), 42, np.uint8)
        if point:
            cv.circle(image, point, 8, (232, 108, 173), -1)
        return self.bank.update(image, state, dict.fromkeys(ids, ANCHOR), excluded, legend, preparing)

    def prepare(self, count=3):
        for _ in range(count):
            assert not self.tick(preparing=True)

    def run(self, ident, path, pre=3, **kwargs):
        self.prepare(pre)
        for i, point in enumerate(path):
            result = self.tick(point, ids=[ident], **kwargs)
            if i < 2:
                assert not result
        return result

    def teach(self, ident, label, path):
        self.run(ident, path)
        self.tick()
        assert self.bank.teach(ident, label)


def trained():
    feed = Feed()
    feed.teach(1, "elm", RIGHT)
    feed.teach(2, "ash", LEFT)
    return feed


def test_only_complete_current_match_with_distinct_competitor_is_reported_once():
    f = trained()
    result = f.run("live", [(x + 57, y + 18) for x, y in RIGHT])
    item = result["live"]
    assert item["label"] == "elm" and item["score"] == pytest.approx(1)
    assert set(item) == {"label", "score", "evidence"}
    evidence = item["evidence"]
    assert evidence["ordered"] and evidence["intervals"] == 2 and evidence["example_id"] == 1
    assert evidence["reverse_score"] == 0 and evidence["runner_up"] == 0
    assert evidence["first_seq"] == f.seq - 2 and evidence["seq"] == f.seq
    assert not f.tick((122, 77), ids=["live"])
    json.dumps(result, allow_nan=False)


def test_no_single_class_repeated_example_or_self_teaching():
    f = Feed()
    f.teach(1, "elm", RIGHT)
    f.teach(2, "elm", RIGHT)
    assert not f.run(3, RIGHT)
    assert not f.bank.teach(3, "ash")
    f.tick()
    assert f.bank.teach(3, "ash")
    assert not f.bank.teach(3, "elm")
    assert not f.run(4, RIGHT)  # Exact conflict between two labels.


def test_near_tie_is_not_broken_by_order_of_learning():
    f = Feed()
    f.teach(1, "elm", [(50, 59), (55, 60), (60, 61)])
    f.teach(2, "ash", RIGHT)
    assert not f.run(3, RIGHT)


def test_reversal_control_can_defeat_a_perfect_unordered_match():
    f = Feed()
    f.teach(1, "elm", TURN)
    f.teach(2, "ash", [(47, 40), (47, 45), (47, 50)])
    assert not f.run(3, TURN)


@pytest.mark.parametrize("path", [RIGHT[:2], RIGHT[:1] * 3, [RIGHT[0], RIGHT[1], RIGHT[1]]])
def test_short_or_missing_transition_is_neither_competitor_nor_result(path):
    f = Feed()
    f.teach(1, "elm", RIGHT)
    assert not f.run(2, path)
    f.tick()
    assert not f.bank.teach(2, "ash")
    assert not f.run(3, RIGHT)


@pytest.mark.parametrize("change", [
    dict(epoch=2), dict(stream="changed"), dict(stream=None), dict(skip=1), dict(advance=351),
    dict(advance=0), dict(reset="time_gap"), dict(legend=None), dict(legend=()),
    dict(legend=(LEGEND[0], ("b", "ash", (37, 4, 60, 18)))),
    dict(legend=(LEGEND[1], ("a", "other", (3, 4, 28, 18)))),
])
def test_boundary_erases_submitted_examples_and_pending_receipts(change):
    f = trained()
    f.run(3, RIGHT)
    f.tick()
    f.tick(**change)
    assert not f.bank.teach(3, "elm")
    assert not f.run(4, RIGHT)


@pytest.mark.parametrize("interruption", [dict(ids=[3, 4]), dict(ids=[3], preparing=True),
                                           dict(ids=[3], legend=None), dict(ids=[3], reset="time_gap")])
def test_concurrency_or_missing_proof_during_or_after_prefix_cannot_teach(interruption):
    f = trained()
    f.prepare()
    for point in RIGHT[:2]:
        assert not f.tick(point, ids=[3])
    assert not f.tick(RIGHT[2], **interruption)
    assert not f.tick((65, 59), ids=[3])
    f.tick()
    assert not f.bank.teach(3, "elm")
    f.run(5, RIGHT)
    f.tick(ids=[5, 6])
    f.tick()
    assert not f.bank.teach(5, "elm")


def test_idle_skips_detector_and_preparation_must_be_contiguous(monkeypatch):
    f = trained()
    f.prepare()
    with monkeypatch.context() as patch:
        patch.setattr(MotionRegions, "update", lambda *a, **kw: pytest.fail("idle motion work"))
        assert not f.tick()
    assert not f.run(3, RIGHT, pre=2)
    f.tick()
    assert not f.bank.teach(3, "elm")
    assert not f.run(4, RIGHT, excluded=[(35, 40, 80, 80)])


def test_unverified_name_expired_receipt_and_expired_example_are_rejected():
    f = trained()
    f.run(3, RIGHT)
    f.tick()
    assert not f.bank.teach(3, "missing")
    f.run(4, RIGHT)
    f.tick()
    for _ in range(6):
        f.tick(advance=300)
    assert not f.bank.teach(4, "elm")
    for _ in range(100):
        f.tick(advance=300)
    assert not f.run(5, RIGHT)


@pytest.mark.parametrize("alternative, reverse, eligible", [
    (0.12, 0.10, True),  # Ordered evidence independently defeats the rival.
    (0.49, 0.10, False),  # Only the unverified higher score clears the margin.
    (0.12, 0.55, False),  # Reverse test must use the ordered exemplar itself.
    (0.95, 0.10, False),  # An unordered rival cannot be dropped from the race.
])
def test_partial_exemplar_cannot_hide_or_lend_strength_to_its_peer(monkeypatch, alternative, reverse, eligible):
    f = trained()
    f.teach(3, "elm", RIGHT)
    # Stub only the geometry metric. The lifecycle, label bank and ranking
    # remain live. The order is the order of receipt, not the winning order.
    comparisons = iter([(0.90, 0.01, False), (alternative, 0.15, False), (0.60, reverse, True)])

    def metric(*args):
        score, backwards, ordered = next(comparisons)
        return dict(score=score, reverse_score=backwards, ordered=ordered, complete=True,
                    pairs=2, intervals=2 if ordered else 1)

    monkeypatch.setattr(motion_evidence, "compare", metric)
    result = f.run(4, RIGHT)
    assert bool(result) == eligible
    if eligible:
        assert result[4]["evidence"]["example_id"] == 3
        assert result[4]["score"] == 0.60
        assert result[4]["evidence"]["runner_up"] == alternative
