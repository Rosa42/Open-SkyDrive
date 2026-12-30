"""Synthetic captures, labels and irregular timestamps for the crossing observer."""

import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.crossings import CrossingStream


def screen(i, centers=(), *, layout=(("K", 40), ("7", 98), ("X", 156)), transpose=False, flip=False, invert=False):
    image = np.full((230, 205, 3), 42, np.uint8)
    objects = []
    for k, (text, x) in enumerate(layout):
        cv.rectangle(image, (x - 22, 152), (x + 21, 185), (121, 188, 173), 2)
        cv.putText(image, text, (x - 8, 176), cv.FONT_HERSHEY_SIMPLEX, 0.6, (202, 202, 227), 2)
        objects.append(
            dict(id=k + 15, text=text, box=[x - 9, 160, x + 10, 179], evidence={"text": {"ms": 0, "seq": 0}})
        )
    for x, y in centers:
        cv.rectangle(image, (x - 7, y - 6), (x + 6, y + 5), (164, 72, 246), -1)
    if flip:
        image = image[::-1]
        for o in objects:
            l, t, r, b = o["box"]
            o["box"] = [l, image.shape[0] - b, r, image.shape[0] - t]
    if transpose:
        image = image.transpose(1, 0, 2)
        for o in objects:
            l, t, r, b = o["box"]
            o["box"] = [t, l, b, r]
    return np.ascontiguousarray(255 - image if invert else image), dict(
        seq=i, ms=20 * i, epoch=1, stream="surface", objects=objects
    )


def run(points, **kwargs):
    stream = CrossingStream()
    return [stream.feed(*screen(i, p, **kwargs)) for i, p in enumerate(points)]


def events(rows):
    return [e for row in rows for e in row["events"]]


@pytest.mark.parametrize(
    "transpose,flip,invert", [(False, False, False), (False, True, True), (True, False, True), (True, True, False)]
)
def test_measured_crossing_in_all_directions(transpose, flip, invert):
    rows = run([[]] + [[(98, 70 + 9 * i)] for i in range(1, 16)], transpose=transpose, flip=flip, invert=invert)
    assert all(t["source"] == "outline" for t in rows[0]["targets"])
    assert [t["text"] for t in rows[0]["targets"]] == ["K", "7", "X"]
    approach, arrival, departure = events(rows)
    assert [e["kind"] for e in (approach, arrival, departure)] == ["approaching", "arrived", "departed"]
    assert len({e["track_id"] for e in (approach, arrival, departure)}) == 1
    assert approach["text"] == "7" and approach["target_id"] == 16
    k = int(not transpose)
    assert approach["axis"] == "xy"[k]
    assert approach["velocity"][k] == (-450 if flip else 450)
    assert approach["samples"] >= 3 and approach["eta_ms"] > 0
    assert 0 < approach["confidence"] <= 1
    # Timing is relative to a measured control edge and the leading edge of the body.
    target = approach["target_box"]
    edge = 230 - target[k + 2] if flip else target[k]
    entry = (edge - 76) / 0.45
    assert approach["window_ms"][0] <= entry <= approach["window_ms"][1]
    assert approach["eta_ms"] + approach["ms"] == pytest.approx(entry, abs=0.1)
    assert arrival["window_ms"][0] <= entry <= arrival["window_ms"][1]
    assert arrival["ms"] < departure["ms"]
    assert arrival["eta_ms"] == 0
    assert approach["overlap"] == departure["overlap"] == 0 and arrival["overlap"] > 0
    assert arrival["box"][k] < target[k + 2] and arrival["box"][k + 2] > target[k]
    assert departure["box"][k] >= target[k + 2] or departure["box"][k + 2] <= target[k]
    assert len([row for row in rows if row["predictions"]]) > 1
    assert all(not row["predictions"] for row in rows if row["ms"] >= arrival["ms"])
    json.dumps(rows, allow_nan=False)


@pytest.mark.parametrize("layout", [(("4", 52), ("W", 138)), (("Y", 33), ("C", 84), ("P", 138), ("2", 185))])
def test_distinct_simultaneous_trajectories_can_start_with_objects_already_visible(layout):
    chosen = (layout[0], layout[1])
    rows = run([[(x, 70 + 9 * i) for _, x in chosen] for i in range(16)], layout=layout)
    arrivals = [e for e in events(rows) if e["kind"] == "arrived"]
    assert {e["text"] for e in arrivals} == {text for text, _ in chosen}
    assert len({e["track_id"] for e in arrivals}) == 2


def test_no_crossing_from_flashes_reverse_or_between_sites():
    for points in [
        [[], [(98, 73)], [], [(98, 83)], [], [(98, 93)]],
        [[], [(98, 83)], [(98, 93)], [(98, 78)], [(98, 88)]],
        [[]] + [[(98, 92 - 6 * i)] for i in range(8)],
        [[]] + [[(69, 70 + 9 * i)] for i in range(16)],
        [[]] + [[(98, 98)] for _ in range(5)],
        [[], [(98, 80)], [(98, 85)], [(98, 99)]],
    ]:
        assert not events(run(points))


def test_loss_never_creates_a_departure():
    rows = run([[]] + [[(98, 70 + 9 * i)] for i in range(1, 11)] + [[], []])
    assert [e["kind"] for e in events(rows)] == ["approaching", "arrived"]
    assert not rows[-1]["tracks"]


def test_targets_need_multiple_visible_unique_labels():
    image, state = screen(0)
    stream = CrossingStream()
    assert not stream.feed(image, {**state, "objects": state["objects"][:1]})["targets"]
    duplicate = {**state["objects"][1], "id": 60, "text": "B"}
    out = stream.feed(image, {**state, "seq": 1, "ms": 22, "objects": state["objects"] + [duplicate]})
    assert all(o["text"] not in ("B", "7") for o in out["targets"])
    assert not stream.feed(np.zeros_like(image), {**state, "seq": 2, "ms": 44})["targets"]


def test_stale_missing_or_unlabelled_targets_never_inherit_an_old_name():
    for failure in ("expired", "ambiguous", "missing", "unknown"):
        stream = CrossingStream(label_ttl_ms=112 if failure == "expired" else 8000)
        rows = []
        for i in range(14):
            image, state = screen(i, [(98, 70 + 9 * i)] if i else ())
            if i >= 6 and failure in ("ambiguous", "missing"):
                state["objects"][1]["status"] = failure
            if i >= 6 and failure == "unknown":
                state["objects"][1]["text"] = ""
            rows.append(stream.feed(image, state))
        assert [e["kind"] for e in events(rows)] == ["approaching"]
        assert all(not row["predictions"] for row in rows[6:])


def test_unverified_velocity_in_packet_is_never_sufficient():
    stream = CrossingStream()
    for i in range(8):
        image, state = screen(i)
        state["objects"].append(dict(id=700, status="moved", box=[88, i * 14, 104, i * 14 + 15], velocity=[0, 700]))
        out = stream.feed(image, state)
        assert not out["events"] and not out["tracks"]


def test_actual_timebase_and_supplied_outlines():
    stream = CrossingStream()
    controls = dict(controls=[dict(box=[x - 22, 152, x + 22, 186]) for x in (40, 98, 156)])
    rows = []
    for i, ms in enumerate((0, 21, 46, 81, 116, 151, 191, 226, 276)):
        image, state = screen(i, [(98, 79 + round(0.35 * ms))] if i else ())
        rows.append(stream.feed(image, {**state, "ms": ms}, controls))
    first = events(rows)[0]
    assert first["target_box"] == [76, 152, 120, 186]
    assert first["velocity"][1] == pytest.approx(350, abs=15)
    assert first["window_ms"][0] <= (152 - 85) / 0.35 <= first["window_ms"][1]
    assert any(e["kind"] == "arrived" for e in events(rows))


@pytest.mark.parametrize(
    "override,reason",
    [
        (dict(seq=8), "missing_frame"),
        (dict(ms=400), "time_gap"),
        (dict(epoch=5), "source"),
        (dict(stream="new"), "source"),
    ],
)
def test_gaps_invalidate_predictions(override, reason):
    stream = CrossingStream()
    for i in range(5):
        out = stream.feed(*screen(i, [(98, 70 + i * 9)] if i else ()))
    assert out["predictions"]
    image, state = screen(5, [(98, 115)])
    reset = stream.feed(image, {**state, **override})
    assert reset["reset"] == reason
    assert not any(reset[k] for k in ("predictions", "events", "tracks"))


def test_reject_invalid_or_wrongly_paired_frames():
    stream = CrossingStream()
    image, state = screen(0)
    with pytest.raises(ValueError):
        stream.feed(image, {**state, "height": 45})
    stream.feed(image, state)
    with pytest.raises(ValueError):
        stream.feed(image, state)
    with pytest.raises(ValueError):
        CrossingStream(max_gap_ms=0)


def test_wide_shape_over_two_sites_is_not_routed_to_either():
    stream = CrossingStream()
    for i in range(12):
        image, state = screen(i)
        if i:
            y = 65 + i * 10
            cv.rectangle(image, (26, y - 6), (113, y + 5), (195, 92, 228), -1)
        out = stream.feed(image, state)
        assert not out["events"] and not out["predictions"]
        if i == 5:
            assert out["tracks"]


def test_growing_shape_does_not_count_as_translation():
    stream = CrossingStream()
    for i in range(6):
        image, state = screen(i)
        if i:
            cv.rectangle(image, (91, 97), (104, 105 + i * 4), (173, 92, 216), -1)
        out = stream.feed(image, state)
        assert not out["events"] and not out["predictions"]


def test_slowly_drifting_target_array_does_not_supply_stationary_geometry():
    stream = CrossingStream()
    for i in range(12):
        image, state = screen(i, [(98, 70 + 9 * i)] if i else ())
        image = np.roll(image, i, axis=0)
        for o in state["objects"]:
            o["box"][1] += i
            o["box"][3] += i
        out = stream.feed(image, state)
        assert not out["predictions"] and not out["events"]


def test_unresolved_shapes_fall_back_to_actual_text_geometry():
    stream = CrossingStream()
    rows = []
    for i in range(16):
        image, state = screen(i, [(98, 70 + 9 * i)] if i else ())
        rows.append(stream.feed(image, state, controls=[]))
    assert all(site["source"] == "text" for site in rows[0]["targets"])
    assert [e["kind"] for e in events(rows)] == ["approaching", "arrived", "departed"]
    assert events(rows)[0]["target_box"] == rows[0]["targets"][1]["label_box"]
