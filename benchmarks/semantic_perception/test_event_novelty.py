"""Synthetic observations only. No capture, inference or input dispatch."""

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.event_novelty import EventNovelty, _Hit, _consistent


def texture(seed):
    tile = np.random.default_rng(seed).integers(0, 255, (21, 23), dtype=np.uint8)
    return cv.resize(tile, (69, 63), interpolation=cv.INTER_NEAREST)


def frame(*tiles):
    image = np.full((320, 560, 3), 78, np.uint8)
    for seed, x, y in tiles:
        image[y : y + 63, x : x + 69] = texture(seed)[:, :, None]
    return image


def feed(bank, seq, active=(), *tiles, **options):
    state = dict(seq=seq, ms=seq * 90, epoch=1, stream="local", active=active)
    state.update(options)
    return bank.update(frame(*tiles), **state)


def teach(bank, start=1, key=4, label="blue"):
    feed(bank, start)
    feed(bank, start + 1)
    feed(bank, start + 2, [key], (2, 78, 135))
    feed(bank, start + 3, [key], (3, 105, 142))
    assert not bank.teach(key, label)
    feed(bank, start + 4)
    assert not bank.teach(key, "   ")
    assert bank.teach(key, label)
    assert not bank.teach(key, label)


def test_retrieval_requires_current_and_ordered_distinct_past_frames():
    bank = EventNovelty()
    teach(bank)
    feed(bank, 6)
    first = feed(bank, 7, [10], (2, 342, 85))[10]
    assert first["label"] is None
    result = feed(bank, 8, [10], (3, 363, 94))[10]
    assert result["label"] == "blue"
    assert 0 < result["score"] <= 1
    proof = result["evidence"]
    assert proof["example_id"] == 4 and proof["support"] >= 2 and proof["boxes"]
    assert proof["seq"] == 8 and proof["epoch"] == 1 and proof["reason"] == "matched"
    assert feed(bank, 9, [10])[10]["label"] is None


@pytest.mark.parametrize("pair", [(3, 2), (2, 2), (1, 8)])
def test_reversal_reusing_an_exemplar_frame_or_unrelated_texture_is_unknown(pair):
    bank = EventNovelty()
    teach(bank)
    feed(bank, 6)
    feed(bank, 7, [10], (pair[0], 280, 78))
    assert feed(bank, 8, [10], (pair[1], 294, 80))[10]["label"] is None


@pytest.mark.parametrize("kind", ["ocr", "control", "anchor", "adjacent", "before_only"])
def test_exclusions_remove_pixels_and_the_descriptor_support_around_them(kind):
    bank = EventNovelty()
    teach(bank)
    rect = [240, 92, 344, 172]
    active = {6: rect} if kind == "anchor" else [6]
    excluded = [dict(box=rect)] if kind == "ocr" else [rect]
    feed(bank, 6, excluded=excluded)
    for s in (7, 8):
        result = feed(
            bank,
            s,
            active,
            (s - 5, 351 if kind == "adjacent" else 252, 97),
            excluded=[] if kind in ("anchor", "before_only") else excluded,
        )
        assert result[6]["label"] is None
    feed(bank, 9)
    assert not bank.teach(6, "concealed")


def test_texture_already_present_even_elsewhere_is_not_new():
    bank = EventNovelty()
    teach(bank)
    feed(bank, 6, (), (2, 43, 90), (3, 273, 56))
    feed(bank, 7, [6], (2, 293, 189))
    assert feed(bank, 8, [6], (3, 309, 187))[6]["label"] is None
    feed(bank, 9)
    assert not bank.teach(6, "background")


def test_any_overlap_invalidates_both_clips_even_after_one_disappears():
    bank = EventNovelty()
    teach(bank)
    feed(bank, 6)
    feed(bank, 7, [8], (2, 132, 118))
    result = feed(bank, 8, [8, 9], (3, 144, 119))
    assert all(r["label"] is None for r in result.values())
    feed(bank, 9, [9], (2, 132, 118))
    assert feed(bank, 10, [9], (3, 144, 119))[9]["label"] is None
    feed(bank, 11)
    assert not bank.teach(8, "one") and not bank.teach(9, "two")


def test_different_labels_for_the_same_evidence_are_ambiguous():
    bank = EventNovelty()
    teach(bank)
    teach(bank, 6, 12, "other")
    feed(bank, 11)
    feed(bank, 12, [23], (2, 100, 103))
    row = feed(bank, 13, [23], (3, 115, 110))[23]
    assert row["label"] is None and row["evidence"]["reason"] == "ambiguous"


def test_a_strong_frame_cannot_replace_independent_support_in_a_weak_frame():
    weak = _Hit(17, 4, 4, np.array([30, 60]), np.array([3, 5]), (0, 0, 0, 0))
    strong = _Hit(18, 5, 30, np.array([40, 60]), np.array([3, 5]), (0, 0, 0, 0))
    assert not _consistent(weak, strong)


def test_mismatched_legend_drops_locally_taught_examples():
    bank = EventNovelty()
    feed(bank, 0, legend=(("abc", "efg"),))
    teach(bank)
    feed(bank, 6, legend=(("def", "hij"),))
    feed(bank, 7, [8], (2, 45, 153))
    assert feed(bank, 8, [8], (3, 47, 164))[8]["label"] is None


def test_missing_frame_between_supports_blocks_current_retrieval():
    bank = EventNovelty()
    teach(bank)
    feed(bank, 6)
    feed(bank, 7, [8], (2, 45, 153))
    feed(bank, 8, [8])
    assert feed(bank, 9, [8], (3, 47, 164))[8]["label"] is None


def test_disjoint_copies_are_not_a_unique_geometric_match():
    bank = EventNovelty()
    teach(bank)
    feed(bank, 6)
    feed(bank, 7, [8], (2, 45, 153), (2, 297, 125))
    assert feed(bank, 8, [8], (3, 47, 164), (3, 299, 136))[8]["label"] is None


def test_isolated_samples_cannot_teach_after_the_event():
    bank = EventNovelty()
    feed(bank, 1)
    feed(bank, 2)
    feed(bank, 3, [8], (2, 45, 153))
    feed(bank, 4, [8])
    feed(bank, 5, [8], (3, 47, 164))
    feed(bank, 6)
    assert not bank.teach(8, "transient")


def test_repeated_id_cannot_replace_its_example_or_assign_itself_a_label():
    bank = EventNovelty()
    teach(bank)
    feed(bank, 6)
    feed(bank, 7, [4], (2, 45, 153))
    assert feed(bank, 8, [4], (3, 47, 164))[4]["label"] is None
    feed(bank, 9)
    assert not bank.teach(4, "other")


@pytest.mark.parametrize("cause", ["reset", "epoch", "stream", "skip", "late", "manual"])
def test_no_transfer_across_discontinuity(cause):
    bank = EventNovelty()
    teach(bank)
    if cause == "manual":
        bank.reset()
    options = {"stream": "other"} if cause == "stream" else {"epoch": 2} if cause == "epoch" else {}
    for s in (6, 7, 8, 9):
        seq = s + (1 if cause == "skip" else 0)
        gap = 500 if cause == "late" else 0
        args = ((),) if s < 8 else ([7], (s - 6, 145, 98))
        result = feed(
            bank, seq, *args, ms=seq * 90 + gap, reset="gap" if cause == "reset" and s == 6 else None, **options
        )
    assert result[7]["label"] is None


def test_bound_cache_and_reject_expired_examples_or_delayed_feedback():
    bank = EventNovelty(capacity=1)
    teach(bank)
    for s in range(6, 190):
        feed(bank, s)
    feed(bank, 190, [8], (2, 88, 63))
    assert feed(bank, 191, [8], (3, 102, 71))[8]["label"] is None
    for s in range(192, 225):
        feed(bank, s)
    assert not bank.teach(8, "late")
