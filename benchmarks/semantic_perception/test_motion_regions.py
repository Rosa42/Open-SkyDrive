"""Synthetic checks for anonymous motion evidence. No labels or external data."""

from dataclasses import asdict
import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.motion_regions import MotionRegions, MotionSample, compare


def frame(point=None, *, value=(213, 162, 113), background=28, pan=None):
    bgr = np.full((180, 300, 3), background, np.uint8)
    if pan is not None:
        for y in range(18, 170, 48):
            for x in range(20, 280, 47):
                cv.rectangle(bgr, (x + pan, y), (x + pan + 14, y + 15), (98, 120, 175), -1)
    if point is not None:
        cv.circle(bgr, point, 8, value, -1)
    return bgr


def step(bank, seq, image, active=(), **kwargs):
    return bank.update(image, seq=seq, ms=kwargs.pop("ms", 45 * seq), epoch=kwargs.pop("epoch", 1),
                       active=active, **kwargs)


def start():
    bank = MotionRegions()
    for i in range(3):
        assert step(bank, i, frame()) == {}
    return bank


def sample(start_point=(50, 90), velocity=(5, 0), **kwargs):
    bank = start()
    for i in range(3):
        im = frame(tuple(a + i * b for a, b in zip(start_point, velocity)), **kwargs)
        original = im.copy()
        out = step(bank, i + 3, im, ["candidate"])
        assert np.array_equal(im, original)
    return out["candidate"]


def test_position_and_palette_are_not_stored_or_required_for_matching():
    reference = sample()
    query = sample((192, 107), value=(37, 41, 19), background=224)
    assert asdict(query) == asdict(reference)
    assert query.counts == (1, 1) and query.steps == 3
    result = compare(query, reference)
    assert result["score"] == pytest.approx(1)
    assert result["complete"] and result["pairs"] == result["intervals"] == 2
    assert result["reverse_score"] == 0
    assert not {"action", "label", "key", "allowed"} & result.keys()
    json.dumps(result, allow_nan=False)


def test_first_three_observations_only_and_partial_query_explicit():
    bank = start()
    assert not step(bank, 3, frame((60, 50)), [5])
    partial = step(bank, 4, frame((65, 50)), [5])[5]
    complete = step(bank, 5, frame((70, 50)), [5])[5]
    assert partial.steps == 2 and partial.counts == (1,)
    result = compare(partial, complete)
    assert not result["complete"] and result["pairs"] == result["intervals"] == 1
    assert not step(bank, 6, frame((75, 50)), [5])
    assert not step(bank, 7, frame())


def test_opposite_direction_and_static_observation_provide_no_support():
    reference = sample()
    opposite = compare(sample(velocity=(-5, 0)), reference)
    assert opposite["score"] == 0 and opposite["reverse_score"] == pytest.approx(1)
    assert opposite["pairs"] == opposite["intervals"] == 0
    stationary = sample(velocity=(0, 0))
    assert stationary.counts == (0, 0)
    assert compare(stationary, stationary)["score"] == 0


@pytest.mark.parametrize("mask", ["exclusion", "anchor"])
def test_excluded_controls_are_never_matched_even_at_the_edge(mask):
    bank = start()
    for i in range(3):
        box = [57 + i * 5, 48, 95, 75]
        active = {13: box} if mask == "anchor" else [13]
        exclusions = [dict(box=box)] if mask == "exclusion" else []
        result = step(bank, 3 + i, frame((52 + i * 5, 54)), active, excluded=exclusions)
    assert result[13].counts == (0, 0)


def test_background_drift_repeated_tiles_and_independent_observation():
    for velocity, expected in [(None, (0, 0)), (3, (0, 0)), (-5, (1, 1))]:
        bank = MotionRegions()
        for i in range(6):
            point = None if i < 3 or velocity is None else (145 + (i - 3) * velocity, 49)
            result = step(bank, i, frame(point, pan=3 * i), [] if i < 3 else ["x"])
        assert result["x"].counts == expected


@pytest.mark.parametrize("boundary", ["skip", "epoch", "reset", "stream", "gap", "size", "compete", "replace"])
def test_interruption_or_concurrent_cues_cannot_resume_a_partial_window(boundary):
    bank = start()
    step(bank, 3, frame((45, 104)), [3])
    kw = dict(epoch=2) if boundary == "epoch" else {}
    if boundary == "reset":
        kw["reset"] = "time_gap"
    if boundary == "stream":
        kw["stream"] = "alternate"
    if boundary == "gap":
        kw["ms"] = 640
    active = [3, 5] if boundary == "compete" else [5] if boundary == "replace" else [3]
    im = frame((50, 104))
    if boundary == "size":
        im = im[:-1]
    assert not step(bank, 4 + int(boundary == "skip"), im, active, **kw)
    for i in range(5, 9):
        assert not step(bank, i, frame((39 + i * 5, 104)), [3])


def test_no_history_or_reused_background_does_not_qualify():
    bank = MotionRegions()
    for i in range(5):
        assert not step(bank, i, frame((100 + i * 3, 50)), [9])
    for i in range(5, 11):
        result = step(bank, i, frame((100 + i * 3, 50)), [12] if i >= 8 else [])
    assert result[12].counts == (0, 0)


def test_ambiguous_correspondence_does_not_break_a_tie_by_scan_order():
    bank = start()
    im = frame((90, 90))
    cv.circle(im, (130, 90), 8, (213, 162, 113), -1)
    step(bank, 3, im, [8])
    sample = step(bank, 4, frame((110, 90)), [8])[8]
    assert sample.counts == (0,)


def test_ordered_requires_independent_agreement_on_both_aligned_intervals():
    first = ((7, 9, 6, 1.1, 5, 0),)
    second = ((17, 8, 11, 1.3, -5, 0),)
    reference = MotionSample((first, second))
    crossed = compare(MotionSample((second, first)), reference)
    assert crossed["intervals"] == 2 and crossed["score"] == pytest.approx(1)
    assert crossed["ordered"] is False
    assert compare(reference, reference)["ordered"] is True
    assert compare(MotionSample((first + second, ())), reference)["ordered"] is False
    assert compare(MotionSample((first,)), reference)["ordered"] is False
    assert compare(MotionSample(((), ())), reference)["ordered"] is False
