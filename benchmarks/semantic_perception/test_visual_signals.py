"""Synthetic stream tests. No capture, model, known application or action."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.visual_signals import VisualSignals


def scene(*labels, shape=(212, 640)):
    image = np.full((*shape, 3), 18, np.uint8)
    for text, x, y in labels:
        cv.putText(image, text, (x + 4, y + 25), cv.FONT_HERSHEY_SIMPLEX, 0.72, (220, 230, 250), 2, cv.LINE_AA)
    return image


def packet(seq, *labels, **kwargs):
    ms = seq * 50
    objects = []
    for i, (text, x, y) in enumerate(labels):
        box = [x, y, x + 96, y + 34]
        objects.append(dict(id=i, status="observed", box=box, text=text, evidence=dict(text=dict(seq=seq, ms=ms))))
    state = dict(
        stream="capture", epoch=1, phase="quiet", seq=seq, ms=ms, expires_ms=ms + 120, reset=None, objects=objects
    )
    state.update(kwargs)
    return state


def active(rows):
    return [row for row in rows if row["event"] != "disappeared"]


def metered(seq, lengths, *, vertical=False, reverse=False, extra=False, **attrs):
    sites = {1: [(290, 105)], 2: [(72, 232), (478, 190)], 3: [(72, 232), (478, 190), (750, 211)]}
    labels = [("Prompt", *point) for point in sites[len(lengths)]]
    image = scene(*labels, shape=(405, 940))
    for (_, x, y), size in zip(labels, lengths):
        if not size:
            continue
        for distance in [8, 24] if extra else [8]:
            start = (y + 17 if vertical else x + 48) + (75 - size if reverse else -75)
            if vertical:
                image[start : start + size, x - distance - 5 : x - distance] = (213, 106, 23)
            else:
                image[y + 34 + distance : y + 39 + distance, start : start + size] = (38, 190, 213)
    return (255 - image if reverse else image), packet(seq, *labels, **attrs)


@pytest.mark.parametrize("vertical,reverse,survivor", [(False, False, 1), (True, True, 0), (True, False, 1)])
def test_only_the_exhausted_cue_ends_on_asymmetric_reflow(vertical, reverse, survivor):
    tracker = VisualSignals("Prompt")
    options = dict(vertical=vertical, reverse=reverse)
    # Different rates. The last sampling interval is twice as long as the first.
    order = 1 if survivor else -1
    first = tracker.update(*metered(1, (36, 132)[::order], **options))
    old = first[survivor]["id"]
    assert tracker.consume(old)
    tracker.update(*metered(2, (20, 110)[::order], **options))
    image, state = metered(3, (66,), ms=200, **options)
    state["objects"].clear()  # Verify the new site directly from the learned pixels.
    rows = tracker.update(image, state)
    assert [(r["id"], r["event"]) for r in rows] == [(old, "continued"), (first[1 - survivor]["id"], "disappeared")]
    assert rows[0]["first_ms"] == 50 and rows[0]["consumed"] and not tracker.consume(old)
    assert rows[0]["evidence"]["source"] == "template" and rows[0]["evidence"]["ms"] == 100


def test_reflow_preserves_unrelated_occupied_site():
    tracker = VisualSignals("Prompt")
    start = tracker.update(*metered(1, (92, 36, 125)))
    tracker.update(*metered(2, (82, 17, 105)))
    image, state = metered(3, (72, 85))
    # Keep the first and move the last to a new site.
    shifted, packet3 = metered(3, (85,))
    image[:, 380:] = 18
    image[:180, 180:380] = shifted[:180, 180:380]
    state["objects"][1]["box"] = packet3["objects"][0]["box"]
    rows = tracker.update(image, state)
    assert [r["id"] for r in active(rows)] == [start[0]["id"], start[2]["id"]]
    assert [r["id"] for r in rows if r["event"] == "disappeared"] == [start[1]["id"]]


@pytest.mark.parametrize("vertical,reverse", [(True, False), (False, True)])
def test_a_short_residual_must_use_the_previous_strip_axis(vertical, reverse):
    tracker = VisualSignals("Prompt")
    frames = [(23, 125), (3, 105), (85,)]
    for seq, sizes in enumerate(frames, 1):
        rows = tracker.update(*metered(seq, sizes, vertical=vertical, reverse=reverse))
    assert [(r["id"], r["event"]) for r in rows] == [(2, "continued"), (1, "disappeared")]


def test_residual_cannot_move_away_from_the_established_edge():
    tracker = VisualSignals("Prompt")
    tracker.update(*metered(1, (23, 125)))
    image, state = metered(2, (3, 105))
    image[270:, :260] = np.roll(image[270:, :260], 14, axis=1)
    tracker.update(image, state)
    rows = tracker.update(*metered(3, (85,)))
    assert [r["event"] for r in rows] == ["appeared", "disappeared", "disappeared"]


def test_reflow_must_not_bridge_a_stream_reset():
    tracker = VisualSignals("Prompt")
    tracker.update(*metered(1, (36, 125)))
    tracker.update(*metered(2, (17, 105)))
    rows = tracker.update(*metered(3, (85,), reset="time_gap"))
    assert len(rows) == 2 and all(r["reason"] == "reset" for r in rows)
    assert tracker.update(*metered(4, (65,)))[0]["event"] == "appeared"


@pytest.mark.parametrize(
    "first,second,third,options",
    [
        ((125, 125), (105, 105), (85,), {}),  # two identical predictions
        ((112, 67), (64, 49), (31,), {}),  # near exhaustion, but either trajectory could still match
        ((96, 125), (81, 105), (85,), {}),  # unexplained disappearance
        ((36, 125), (17, 105), (105,), {}),  # stationary
        ((36, 125), (17, 105), (133,), {}),  # restart
        ((36, 125), (17, 105), (55,), {}),  # wrong rate
        ((36, 125), (17, 105), (85,), {"reverse": True}),
        ((36, 125), (17, 105), (85,), {"vertical": True}),
        ((36, 125), (17, 105), (85,), {"extra": True}),
        ((36, 125), (17, 105), (0,), {}),
        ((0, 125), (17, 105), (85,), {}),
        ((36, 0), (17, 105), (85,), {}),
    ],
)
def test_reflow_does_not_guess_from_partial_or_conflicting_evidence(first, second, third, options):
    tracker = VisualSignals("Prompt")
    tracker.update(*metered(1, first))
    tracker.update(*metered(2, second))
    rows = tracker.update(*metered(3, third, **options))
    assert [r["event"] for r in rows] == ["appeared", "disappeared", "disappeared"]


def test_reflow_must_have_two_prior_observations_per_site():
    tracker = VisualSignals("Prompt")
    tracker.update(*metered(1, (17, 105)))
    rows = tracker.update(*metered(2, (85,)))
    assert [r["event"] for r in rows] == ["appeared", "disappeared", "disappeared"]


@pytest.mark.parametrize("conflicting", [True, False])
def test_report_at_reflow_can_only_teach_a_unique_departure(monkeypatch, conflicting):
    if __package__:
        from . import event_binding as binding
    else:
        import event_binding as binding

    reports = []
    observer = binding.EventBinding(dict(preparation="Wait", trigger="Prompt", allowed={}), lambda **kw: None)
    monkeypatch.setattr(binding, "legend", lambda *_: {"note": ("u", [2, 1, 13, 16])})
    monkeypatch.setattr(observer.bank, "update", lambda *args, **kw: {})
    monkeypatch.setattr(observer.bank, "teach", lambda i, label: reports.append((i, label)))
    observer.observe(*metered(1, (36, 125)))
    observer.observe(*metered(2, (17, 105)))
    image, state = metered(3, (85,), extra=conflicting)
    state["objects"].append(
        dict(id=8, box=[530, 50, 690, 75], text="Requested · Note", evidence=dict(text=dict(seq=3, ms=150)))
    )
    observer.observe(image, state)
    assert reports == ([] if conflicting else [(1, "note")])


def test_distinct_simultaneous_sites_continue_and_retire_independently():
    a, b, c = ("Prompt", 39, 40), ("Prompt", 431, 107), ("Before", 157, 63)
    image = scene(a, b, c)
    tracker = VisualSignals("Prompt", preparation="Before")
    first = tracker.update(image, packet(1, a, c))
    assert len(first) == 3 and len({row["id"] for row in first}) == 3
    assert all(r["event"] == "appeared" and r["first_ms"] == 50 for r in first)
    left, middle, right = sorted(first, key=lambda r: r["box"][0])
    assert [left["phase"], middle["phase"], right["phase"]] == ["trigger", "preparation", "trigger"]
    assert right["evidence"]["source"] == "template"
    assert not tracker.consume(middle["id"])
    assert tracker.consume(right["id"], now_ms=60)
    assert not tracker.consume(right["id"])
    rows = tracker.update(scene(b, c), packet(2))
    assert len(active(rows)) == 2
    assert next(r for r in rows if r["id"] == left["id"])["event"] == "disappeared"
    assert not tracker.consume(left["id"])
    current = next(r for r in rows if r["id"] == right["id"])
    assert current["event"] == "continued" and current["consumed"]
    assert current["evidence"]["ms"] == 50 and current["ms"] == 100
    assert not tracker.consume(right["id"])
    rows = tracker.update(scene(a, b), packet(3))
    returned = min(active(rows), key=lambda r: r["box"][0])
    assert returned["event"] == "appeared" and returned["id"] != left["id"]
    assert returned["first_ms"] == 150 and not returned["consumed"]
    assert not tracker.consume(returned["id"], now_ms=271)
    assert tracker.consume(returned["id"], now_ms=160)


def test_ocr_recheck_and_preparation_transition_with_parent_anchor():
    a, b = ("Before", 120, 72), ("Prompt", 120, 72)
    tracker = VisualSignals(["Prompt"], ["Before"])
    before = tracker.update(scene(a), packet(1, a))[0]
    assert before["phase"] == "preparation"
    state = packet(2, b)
    state["objects"].append(dict(id=40, box=[90, 50, 251, 126], text="", status="tracked"))
    old = deepcopy(state)
    rows = tracker.update(scene(b), state)
    assert state == old
    assert len(rows) == 2
    assert next(r for r in rows if r["id"] == before["id"])["event"] == "disappeared"
    signal = active(rows)[0]
    assert signal["preparation_id"] == before["id"]
    assert signal["anchor"] == [90, 50, 251, 126]
    assert signal["box"] == [120, 72, 216, 106]
    assert tracker.consume(signal["id"])
    signal["evidence"]["ms"] = 99
    signal["box"][0] = 23
    moved = ("Prompt", 123, 71)
    after = tracker.update(scene(moved), packet(3))[0]
    assert after["event"] == "continued" and after["consumed"] and after["id"] == signal["id"]
    assert after["evidence"]["ms"] == 100 and after["box"][0] == 123


@pytest.mark.parametrize("cause", ["epoch", "stream", "gap", "missing", "resize", "baseline"])
def test_discontinuity_clears_samples_and_ids(cause):
    a = ("Prompt", 123, 71)
    tracker = VisualSignals("Prompt")
    first = tracker.update(scene(a), packet(1, a))[0]
    frame = scene(a, shape=(240, 640) if cause == "resize" else (212, 640))
    attrs = {
        "epoch": dict(epoch=2),
        "stream": dict(stream="new"),
        "gap": dict(ms=500),
        "missing": dict(seq=4),
        "resize": {},
        "baseline": dict(phase="baseline"),
    }[cause]
    state = packet(2)
    state.update(attrs)
    rows = tracker.update(frame, state)
    assert len(rows) == 1 and rows[0]["event"] == "disappeared" and rows[0]["reason"] == "reset"
    assert not tracker.consume(first["id"])
    state.update(seq=state["seq"] + 1, ms=state["ms"] + 50, phase="quiet")
    assert tracker.update(frame, state) == []
    state.update(seq=state["seq"] + 1, ms=state["ms"] + 50, objects=packet(1, a)["objects"])
    assert tracker.update(frame, state) == []


def test_pixels_do_not_extend_ocr_lifetime_and_stale_conflicts_fail_closed():
    a = ("Prompt", 123, 71)
    tracker = VisualSignals("Prompt", ttl_ms=120)
    tracker.update(scene(a), packet(1, a))
    assert len(active(tracker.update(scene(a), packet(2)))) == 1
    conflict = packet(3, ("Other", 123, 71))
    assert not active(tracker.update(scene(a), conflict))
    assert not tracker.update(scene(a), packet(4))
    assert tracker.update(scene(a), packet(5, a))[0]["event"] == "appeared"


def test_only_confirmed_exact_ocr_on_nonflat_pixels_can_teach():
    a = ("Prompt", 123, 71)
    for mutation in ("missing", "flat", "future", "weak", "ambiguous", "substring", "label_only"):
        state = packet(1, a)
        item = state["objects"][0]
        if mutation == "missing":
            item["evidence"] = {}
        if mutation == "future":
            item["evidence"]["text"]["seq"] = 3
        if mutation == "weak":
            item["confidence"] = 0.5
        if mutation == "ambiguous":
            item["status"] = "ambiguous"
        if mutation == "substring":
            item["text"] = "Wait until Prompt appears"
        if mutation == "label_only":
            item["label"] = item.pop("text")
        tracker = VisualSignals("Prompt")
        assert tracker.update(scene() if mutation == "flat" else scene(a), state) == []
        assert tracker.update(scene(a), packet(2)) == []


def test_unicode_case_and_late_confirmed_source_are_recorded():
    a = ("Prompt", 123, 71)
    tracker = VisualSignals("prompt")
    current = packet(3, a)
    obj = current["objects"][0]
    obj["text"] = " Ｐｒｏｍｐｔ "
    obj["evidence"]["text"] = dict(seq=1, ms=50)
    row = tracker.update(scene(a), current)[0]
    assert row["first_ms"] == 50 and row["ms"] == 150 and row["phrase"] == "prompt"
    assert row["evidence"] == dict(source="ocr", object_id=0, seq=1, ms=50)
    assert tracker.update(scene(a), packet(4, a))[0]["evidence"]["seq"] == 4


def test_invalid_or_ambiguous_configuration():
    with pytest.raises(ValueError):
        VisualSignals("  ")
    with pytest.raises(ValueError):
        VisualSignals("Cue", preparation="CUE")
    with pytest.raises(ValueError):
        VisualSignals("Example", ttl_ms=0)


def test_projected_text_rows_can_teach_without_their_own_joined_caption_vetoing():
    cue, other = ("Prompt", 44, 33), ("Note", 44, 77)
    image = scene(cue, other)
    state = packet(1, cue, other)
    state["objects"] = [
        dict(
            id=8,
            status="moved",
            text="Prompt Note",
            box=[25, 17, 175, 134],
            text_rows=state["objects"],
            evidence={"moving_text": dict(seq=1, ms=50)},
        )
    ]
    signals = VisualSignals("Prompt")
    row = signals.update(image, state)[0]
    assert row["anchor"] == [25, 17, 175, 134]
    assert row["box"] == [44, 33, 140, 67]
    assert row["evidence"]["object_id"] == 8


def test_conflicting_templates_abstain_when_ocr_goes_away():
    a, b = ("Prompt", 44, 33), ("Prompt", 280, 33)
    image = scene(a, b)
    signals = VisualSignals("Prompt", "Before")
    # Direct OCR disagrees about two indistinguishable crops.
    first = signals.update(image, packet(1, a, ("Before", 280, 33)))
    assert len(first) == 2
    assert not active(signals.update(image, packet(2)))


def test_full_frame_thumbnail_verification_finds_multiple_shifted_boxes():
    a, b = ("Prompt", 110, 107), ("Before", 710, 304)
    signals = VisualSignals("Prompt", "Before")
    signals.update(scene(a, b, shape=(800, 1280)), packet(1, a, b))
    moved = [("Prompt", 112, 109), ("Before", 712, 306), ("Prompt", 967, 340)]
    found = signals.update(scene(*moved, shape=(800, 1280)), packet(2))
    assert sorted((r["phrase"], *r["box"][:2]) for r in active(found)) == sorted(moved)
    assert [r["event"] for r in found].count("continued") == 2
    assert [r["event"] for r in found].count("appeared") == 1
