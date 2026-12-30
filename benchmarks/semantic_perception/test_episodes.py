"""Synthetic time references. The fixture provides geometry, never task identities."""

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.episodes import VisualHistory


def _texture(seed):
    tiles = np.random.default_rng(seed).integers(0, 256, (8, 12, 3), dtype=np.uint8)
    return cv.resize(tiles, (144, 96), interpolation=cv.INTER_NEAREST)


def _observe(history, ms, tiles, *, epoch=1, extra=()):
    image = np.zeros((220, 460, 3), np.uint8)
    boxes = []
    for x, y, patch in tiles:
        h, w = patch.shape[:2]
        image[y : y + h, x : x + w] = patch
        boxes.append((x, y, x + w, y + h))
    objects = [dict(id=i + 1, box=list(box), text="", status="tracked") for i, box in enumerate([*boxes, *extra])]
    state = dict(epoch=epoch, stream="source", objects=objects, ms=ms)
    history.update(image, state)
    return image, state


def _sequence(history):
    for index in range(3):
        for step in range(4):
            _observe(history, index * 400 + step * 100, [(20, 20, _texture(index))])


def _small(seed, border=0):
    crop = cv.resize(_texture(seed), (72, 48), interpolation=cv.INTER_AREA)
    return cv.copyMakeBorder(crop, border, border, border, border, cv.BORDER_REPLICATE)


def test_distinct_appearances_keep_time_order_after_scaling_and_rearrangement():
    history = VisualHistory()
    _sequence(history)
    image, state = _observe(history, 1200, [(190, 80, _small(2)), (290, 80, _small(0)), (380, 80, _small(1))])
    for anchor in range(3):
        for dest, identity in enumerate((2, 3, 1)):
            found = history.retrieve(image, state, anchor * 400 + 150, dest - anchor)
            assert found["target"] == identity
            assert found["sample_ms"] == dest * 400
    assert history.retrieve(image, state, 350, 0) is None  # unsampled transition
    assert history.retrieve(image, state, 150, -1) is None
    assert history.retrieve(image, state, 950, 1) is None
    assert history.retrieve(image, state, None, 0) is None


def test_partial_match_cannot_win_over_complete_view_with_new_rim():
    history = VisualHistory()
    source = _texture(1)
    for ms in (0, 100, 200):
        _observe(history, ms, [(12, 30, source)], extra=[(12, 30, 84, 78)])
    image, state = _observe(history, 300, [(220, 10, source[:48, :72]), (310, 120, _small(1, 3))])
    found = history.retrieve(image, state, 100, 0)
    assert found and found["target"] == 2


def test_disappearing_part_within_same_display_is_not_a_new_candidate():
    history = VisualHistory()
    for ms in (0, 100, 200):
        _observe(history, ms, [(12, 30, _texture(1))], extra=[(12, 30, 84, 78)])
    modified = _texture(2)
    modified[48:, 72:] = _texture(1)[:48, :72]
    image, state = _observe(history, 300, [(12, 30, modified)], extra=[(84, 78, 156, 126)])
    assert history.retrieve(image, state, 100, 0) is None


def test_ambiguous_matches_and_past_or_discontinuous_queries_abstain():
    history = VisualHistory()
    _sequence(history)
    image, state = _observe(history, 1200, [(200, 40, _small(2)), (310, 40, _small(2))])
    assert history.retrieve(image, state, 900, 0) is None
    old, previous = _observe(history, 1300, [(200, 40, _small(2))])
    assert history.retrieve(old, previous, 900, 0)["target"] == 1
    _observe(history, 1400, [])
    assert history.retrieve(old, previous, 900, 0) is None
    with pytest.raises(ValueError):
        _observe(history, 1300, [])
    image, state = _observe(history, 10, [(200, 40, _small(2))], epoch=2)
    assert history.retrieve(image, state, 900, 0) is None
    assert len(history.sites) == 1


def test_sparse_regular_samples_allow_jitter_but_no_cross_gap_offsets():
    history = VisualHistory()
    for ms in (0, 260, 520, 780, 1120):
        _observe(history, ms, [(12, 30, _texture(0))])
    assert len(history.sites[0]) == 1
    for ms in (1800, 2060):
        _observe(history, ms, [(12, 30, _texture(1))])
    image, state = _observe(history, 2320, [(300, 60, _small(1))])
    assert history.retrieve(image, state, 260, 1) is None
    assert history.retrieve(image, state, 1900, 0)["target"] == 1
