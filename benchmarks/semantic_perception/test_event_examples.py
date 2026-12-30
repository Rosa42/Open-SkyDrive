"""Lightweight synthetic motion sequences. No capture or model calls."""

import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.event_examples import EventExamples


class Stream:
    def __init__(self, **kwargs):
        self.bank = EventExamples(**kwargs)
        self.seq = 0
        self.epoch = 1

    def step(self, image, active=(), **kwargs):
        self.seq += 1
        return self.bank.update(image, ms=40 * self.seq, epoch=self.epoch, seq=self.seq, active=active, **kwargs)


def scene():
    image = np.full((160, 300, 3), 32, np.uint8)
    cv.putText(image, "FIXED", (140, 144), cv.FONT_HERSHEY_SIMPLEX, 0.6, (203, 165, 222), 1)
    return image


def draw(image, x, y, kind=0):
    if kind == 0:
        cv.circle(image, (x, y), 7, (210, 230, 179), -1)
    else:
        cv.rectangle(image, (x - 6, y - 6), (x + 6, y + 6), (60, 189, 233), -1)


def run(stream, key, vector=(4, 0), *, start=(50, 58), kind=0, count=5):
    for i in range(count):
        image = scene()
        draw(image, start[0] + vector[0] * i, start[1] + vector[1] * i, kind)
        rows = stream.step(image, [key])
    return rows[key]


def teach(stream, key, label, *args, **kwargs):
    run(stream, key, *args, **kwargs)
    stream.step(scene())
    assert stream.bank.teach(key, label)


def test_learn_only_after_visible_event_ends_and_match_moved_repetition():
    s = Stream()
    row = run(s, 7)
    assert row["label"] is None and row["evidence"]["reason"] == "no_examples"
    assert not s.bank.teach(7, "first")
    s.step(scene())
    assert not s.bank.teach(7, "  ") and s.bank.teach(7, "first")
    assert not s.bank.teach(7, "changed")
    teach(s, 8, "second", (0, 4), kind=1)
    row = run(s, 9, start=(151, 93))
    assert row["label"] == "first" and row["evidence"]["example_id"] == 7
    assert row["evidence"]["support"] >= 2 and row["score"] > 0.87
    json.dumps(row, allow_nan=False)
    s.step(scene())
    row = run(s, 10, (0, 4), start=(122, 34), kind=1)
    assert row["label"] == "second"


def test_opposite_motion_is_unknown_then_learnable():
    s = Stream()
    teach(s, 1, "one")
    reverse = run(s, 2, (-4, 0))
    assert reverse["label"] is None
    s.step(scene())
    assert s.bank.teach(2, "two")
    assert run(s, 3, (-4, 0), start=(136, 72))["label"] == "two"


def test_changing_excluded_surfaces_and_static_text_do_not_teach():
    s = Stream()
    original = scene()
    for i in range(6):
        image = original.copy()
        image[21:41, 10:84] = 40 * i
        image[83:135, 210:269] = 255 - 35 * i
        previous = image.copy()
        row = s.step(image, {"k": [10, 21, 84, 41]}, excluded=[dict(box=[210, 83, 269, 135])])["k"]
        assert np.array_equal(image, previous)
        assert row["evidence"]["steps"] == 0
    s.step(original)
    assert not s.bank.teach("k", "unproven")


@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("subdivided", [False, True])
def test_long_animating_surface_cannot_identify_a_local_event(vertical, subdivided):
    s = Stream()
    for tick in range(6):
        view = scene()
        if subdivided:
            for x in range(12, 284, 16):
                view[50:55, x : x + 9] = 40 + tick * 40
        else:
            view[50:55, 12:284] = 40 + tick * 40
        s.step(view.transpose(1, 0, 2).copy() if vertical else view, [4])
    end = scene()
    s.step(end.transpose(1, 0, 2).copy() if vertical else end)
    assert not s.bank.teach(4, "ambient")


def test_repeated_long_surface_does_not_override_an_independent_local_change():
    s = Stream()
    for key, direction in [(1, 1), (2, -1), (3, 1)]:
        for i in range(6):
            view = scene()
            view[20:25, 12:284] = 40 + i * 40
            draw(view, 120 + i * direction * 4, 90)
            item = s.step(view, [key])[key]
        s.step(scene())
        if key == 1:
            assert s.bank.teach(key, "positive")
        else:
            assert item["label"] == ("positive" if direction > 0 else None)


def test_coherent_scroll_is_removed_and_foreground_remains():
    s = Stream()
    rng = np.random.default_rng(72)
    texture = cv.GaussianBlur(rng.integers(0, 110, (160, 350, 3), np.uint8), (3, 3), 0)
    for i in range(6):
        view = texture[:, 3 * i : 3 * i + 300]
        row = s.step(view, [1])[1]
    assert row["evidence"]["steps"] == 0 and row["evidence"]["scroll"] == [-3, 0]
    s.step(view)
    assert not s.bank.teach(1, "background")
    for key, offset in [(2, 0), (3, 9)]:
        for i in range(6):
            view = texture[:, offset + 3 * i : offset + 3 * i + 300].copy()
            draw(view, 75 + 4 * i, 60)
            row = s.step(view, [key])[key]
        if key == 2:
            s.step(view)
            assert s.bank.teach(key, "subject")
    assert row["label"] == "subject"


def test_concurrent_signals_with_and_without_assignable_sites():
    s = Stream()
    teach(s, 1, "one")
    teach(s, 2, "two", (0, 4), kind=1)
    for i in range(5):
        im = scene()
        draw(im, 31 + i * 4, 62)
        draw(im, 246, 50 + i * 4, 1)
        rows = s.step(im, {3: [20, 12, 50, 23], 4: [235, 10, 255, 30]})
    assert [rows[j]["label"] for j in [3, 4]] == ["one", "two"]
    for i in range(5):
        im = scene()
        draw(im, 31 + i * 4, 62)
        rows = s.step(im, [5, 6])
    assert all(r["label"] is None for r in rows.values())


def test_conflicting_evidence_discontinuity_reset_and_bounded_storage():
    s = Stream(capacity=2)
    teach(s, 1, "one")
    teach(s, 2, "other")
    row = run(s, 3)
    assert row["label"] is None and row["evidence"]["reason"] == "ambiguous"
    s.seq += 1
    row = s.step(scene(), [3])[3]
    assert row["evidence"]["reason"] == "discontinuous"
    s.step(scene())
    assert not s.bank.teach(3, "one")
    teach(s, 4, "four", (0, 4))
    assert run(s, 5)["label"] == "other"
    s.epoch += 1
    assert run(s, 6)["evidence"]["reason"] == "no_examples"
    s.bank.reset()
    assert s.bank.query(6) is None


def test_validation():
    s = Stream()
    with pytest.raises(ValueError):
        s.step(scene(), [1], excluded=[[-1, 0, 4, 5]])
    with pytest.raises(ValueError):
        s.step(scene()[:, :, 0], [1])
    with pytest.raises(ValueError):
        EventExamples(capacity=0)


def test_motion_expires_and_new_epoch_cannot_teach_old_ids():
    s = Stream()
    teach(s, 1, "one")
    assert run(s, 2)["label"] == "one"
    frozen = scene()
    draw(frozen, 66, 58)
    s.step(frozen, [2])
    row = s.step(frozen, [2])[2]
    assert row["label"] is None and row["evidence"]["reason"] == "stale_motion"
    s.step(frozen)
    assert s.bank.query(2) is not None
    s.epoch += 1
    s.step(frozen)
    assert not s.bank.teach(2, "wrong epoch")


def test_animated_hint_alone_cannot_change_a_match():
    s = Stream()
    teach(s, 1, "one")
    for i in range(5):
        image = scene()
        draw(image, 100 + 4 * i, 82)
        image[0:38, 10:230] = 49 * i
        frame = s.step(image, {2: [10, 0, 230, 38]})[2]
    assert frame["label"] == "one"
    assert all(b[1] > 38 for b in frame["evidence"]["boxes"])


class _PanelStream(Stream):
    def __init__(self):
        super().__init__()
        self.stream = "pane"
        self.delay = 0
        self.legend = (("a", "North", (2, 3, 26, 24)), ("b", "South", (42, 3, 66, 24)))

    def step(self, image, active=(), **kwargs):
        self.seq += 1
        return self.bank.update(
            image, ms=40 * self.seq + self.delay, epoch=self.epoch, seq=self.seq, active=active,
            stream=self.stream, legend=self.legend, **kwargs
        )

    def interrupt(self, reason="time_gap", duration=310, image=None):
        self.epoch += 1
        self.delay += duration - 40
        self.step(scene() if image is None else image, reset=reason)


def test_short_gap_quarantines_only_final_motion_until_current_evidence_is_available():
    s = _PanelStream()
    teach(s, 1, "North")
    run(s, 2)
    s.step(scene())
    run(s, 3)
    original = s.legend
    s.legend = None
    s.interrupt()
    assert s.bank.query(3) is None and not s.bank.teach(2, "South")
    assert run(s, 4)["label"] is None
    s.legend = original
    s.step(scene())
    # An old identifier and old spatial evidence must not survive the gap.
    fresh = run(s, 1, start=(134, 62))
    assert fresh["label"] == "North"
    assert fresh["evidence"]["example_id"] is None
    assert fresh["evidence"]["first_seq"] > 15
    assert fresh["evidence"]["epoch"] == 2
    s.legend = None
    assert run(s, 5)["label"] is None


@pytest.mark.parametrize("case", [
    "no_reset", "resize", "missing_frame", "stream", "epoch", "long", "skip", "no_prior", "unknown",
    "different_legend", "different_site", "different_scene", "shape", "expired", "late", "double_gap",
])
def test_reset_without_all_independent_checks_discards_prior_motion(case):
    s = _PanelStream()
    original = s.legend
    if case == "no_prior":
        s.legend = None
    teach(s, 1, "North")
    s.legend = original
    if case == "stream":
        s.stream = "new"
    elif case == "epoch":
        s.epoch += 1
    elif case == "skip":
        s.seq += 1
    elif case in ("unknown", "late"):
        s.legend = None
    elif case == "different_legend":
        s.legend = (("b", "North", original[0][2]), ("a", "South", original[1][2]))
    elif case == "different_site":
        s.legend = (("a", "North", (15, 5, 41, 26)), original[1])
    elif case == "expired":
        for _ in range(405):
            s.step(scene())
    reason = case if case in ("resize", "missing_frame") else None if case == "no_reset" else "time_gap"
    image = 255 - scene() if case == "different_scene" else scene()[:-1] if case == "shape" else scene()
    s.interrupt(reason, duration=1200 if case == "long" else 310, image=image)
    if case == "late":
        for _ in range(40):
            s.step(scene())
        s.legend = original
    elif case == "double_gap":
        s.interrupt()
    assert run(s, 2)["label"] is None


def test_local_training_evicts_older_carried_entries_at_capacity():
    s = _PanelStream()
    s.bank = EventExamples(capacity=1)
    teach(s, 1, "North")
    s.interrupt()
    assert run(s, 2)["label"] == "North"
    s.step(scene())
    teach(s, 3, "South", (0, 4), kind=1)
    assert run(s, 4)["label"] is None
