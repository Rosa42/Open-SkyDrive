"""Generated scenes only. No task-specific reference data."""

import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.surfaces import SurfaceStream, observe


def scene(dx=0, dy=0, markers=False, middle=False):
    im = np.full((280, 420, 3), 172, np.uint8)
    im[150 + dy : 250 + dy, 24 + dx : 121 + dx] = (50, 97, 120)
    im[169 + dy : 261 + dy, 280 + dx : 380 + dx] = (60, 78, 46)
    if middle:
        im[153 + dy : 251 + dy, 169 + dx : 238 + dx] = (75, 80, 66)
    if markers:
        for x, y in ((106, 150), (297, 169)):
            cv.circle(im, (x + dx, y + dy), 5, (255, 255, 255), -1)
            cv.circle(im, (x + dx, y + dy), 4, (10, 10, 10), -1)
    for x in (156, 169, 182):
        cv.circle(im, (x + dx, 80 + dy), 4, (10, 218, 19), -1)
    return im


@pytest.mark.parametrize("invert", [False, True])
def test_edges_and_cluster_have_source_geometry(invert):
    image = scene()
    out = observe(255 - image if invert else image)
    assert len(out["surfaces"]) == 2
    (gap,) = out["gaps"]
    assert gap["width"] == 159 and gap["dy"] == 19
    assert gap["start"] == [120, 150] and gap["end"] == [280, 169]
    assert not gap["start_markers"] and not gap["end_markers"]
    assert gap["uncertain"] == []
    assert 0.5 < gap["confidence"] <= 1
    (group,) = out["groups"]
    assert group["center"] == [169, 80]
    assert group["member_sizes"] == [[9, 9]] * 3
    assert sorted(group["members"]) == [[152, 76, 161, 85], [165, 76, 174, 85], [178, 76, 187, 85]]
    assert group["box"] == [152, 76, 187, 85]
    json.dumps(out, allow_nan=False)


def test_left_right_and_signed_height_depend_on_observation():
    (gap,) = observe(scene()[:, ::-1])["gaps"]
    assert gap["dy"] == -19
    assert gap["start"] == [139, 169] and gap["end"] == [299, 150]


def test_gap_never_skips_a_supported_neighbour():
    out = observe(scene(middle=True))
    assert sorted(g["width"] for g in out["gaps"]) == [42, 48]
    visible = {s["id"] for s in out["surfaces"]}
    assert all({g["left_id"], g["right_id"]} <= visible for g in out["gaps"])


def test_facing_markers_are_localized_separately_from_edge_endpoints():
    out = observe(scene(markers=True))
    (gap,) = out["gaps"]
    assert gap["start_markers"][0]["center"] == [106, 150]
    assert gap["end_markers"][0]["center"] == [297, 169]
    assert gap["start"] == [120, 150]
    assert gap["end"] == [280, 169]


def test_connected_features_are_allowed_to_form_one_aggregate():
    image = scene()
    image[:110] = 172
    cv.rectangle(image, (130, 61), (166, 69), (8, 226, 94), -1)
    out = observe(image)
    assert any(x <= 130 and y <= 61 and r >= 167 and b >= 70 for x, y, r, b in (g["box"] for g in out["groups"]))


def test_scale_restoration():
    image = cv.resize(scene(), (1000, 666))
    out = observe(image)
    (gap,) = out["gaps"]
    assert gap["start"] == pytest.approx([286, 357], abs=3)
    assert gap["end"] == pytest.approx([667, 402], abs=3)
    (group,) = out["groups"]
    assert group["center"] == pytest.approx([403, 191], abs=3)
    for (l, t, r, b), size in zip(group["members"], group["member_sizes"], strict=True):
        assert size == [r - l, b - t]


@pytest.mark.parametrize("shape", [(24, 20), (80, 320), (100, 2600)])
def test_no_candidates_can_create_features_on_a_flat_frame(shape):
    boxes = [{}, {"box": [56, 22, 70, 36]}, {"box": [16, 38, 23, 19]}, None, {"box": 42}]
    result = observe(np.zeros((*shape, 3), np.uint8), objects=boxes)
    assert result == dict(surfaces=[], groups=[], gaps=[], translations=[])


def test_an_isolated_line_has_no_supporting_area():
    im = np.full_like(scene(), 97)
    cv.line(im, (35, 46), (320, 46), (231, 231, 231), 2)
    data = observe(im)
    assert data["surfaces"] == [] and data["gaps"] == []


def test_motion_requires_two_non_overlapping_sources():
    stream = SurfaceStream()
    x = stream.feed(scene(), 13, seq=17)
    assert x["reset"] == "initial" and x["translations"] == []
    y = stream.feed(scene(8, -4), 55, seq=18)
    (motion,) = y["translations"]
    assert y["reset"] is None
    assert motion["delta"] == [8, -4]
    assert motion["support"] == len(set(motion["refs"])) == 3
    assert 0 < motion["confidence"] <= 1
    assert all(row["shift"] == [8, -4] for row in y["surfaces"] + y["groups"])
    json.dumps(y, allow_nan=False)
    single = SurfaceStream()
    for t in (0, 4):
        frame = scene(t, 0)
        frame[:120] = 172
        frame[:, 240:] = 172
        assert single.feed(frame, t)["translations"] == []


def test_object_independent_of_shared_translation():
    stream = SurfaceStream()
    first = scene()
    stream.feed(first, 0)
    second = scene(12, 0)
    second[:100] = first[:100]
    out = stream.feed(second, 46)
    (common,) = out["translations"]
    assert common["refs"] == [s["id"] for s in out["surfaces"]]
    assert common["delta"] == [12, 0]
    assert out["groups"][0]["shift"] == [0, 0]


@pytest.mark.parametrize(
    "ms,seq,epoch,reason",
    [(2, 0, 3, "epoch"), (77, 7, 2, "missing_frame"), (99, 6, 2, "time_gap"), (76, 6, 2, "resize")],
)
def test_discontinuity_invalidates_motion_but_allows_fresh_measurements(ms, seq, epoch, reason):
    stream = SurfaceStream(max_gap_ms=40)
    stream.feed(scene(), 50, seq=5, epoch=2)
    image = scene(5, 5)
    if reason == "resize":
        image = image[:270]
    out = stream.feed(image, ms, seq=seq, epoch=epoch)
    assert out["reset"] == reason and out["translations"] == []
    assert len(out["surfaces"]) == 2
    assert not any("shift" in row for row in out["surfaces"] + out["groups"])


def test_out_of_order_rejected_without_losing_last_good_sample():
    stream = SurfaceStream()
    stream.feed(scene(), 50, seq=5, epoch=2)
    for ms, seq, epoch in ((40, 6, 2), (55, 4, 2), (59, 6, 1)):
        with pytest.raises(ValueError):
            stream.feed(scene(8, 9), ms, seq=seq, epoch=epoch)
    assert stream.feed(scene(6, 0), 61, seq=6, epoch=2)["translations"][0]["delta"] == [6, 0]
