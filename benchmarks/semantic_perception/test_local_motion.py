"""Synthetic motion and ambiguity tests over caller-supplied crops."""

import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.local_motion import LocalMotion

VIEW = (37, 31, 357, 241)


def scene(*centers, rect=False, invert=False):
    im = np.full((260, 385, 3), 34, np.uint8)
    for i, (x, y) in enumerate(centers):
        tone = (94, 190, 66) if i == 0 else (187, 53, 157)
        if rect:
            cv.rectangle(im, (x - 9, y - 6), (x + 9, y + 6), tone, -1)
        else:
            cv.circle(im, (x, y), 8, tone, -1)
    return 255 - im if invert else im


def feed(stream, frame, i, **overrides):
    args = dict(ms=i * 40, seq=i, epoch=1, box=VIEW)
    return stream.feed(frame, **{**args, **overrides})


@pytest.mark.parametrize(
    "dx,dy,rect,invert",
    [(4, 3, False, False), (-3, -1, True, True), (1, 0, False, True), (0, -9, False, False), (6, 0, True, False)],
)
def test_source_geometry_velocity_and_appearance(dx, dy, rect, invert):
    stream = LocalMotion()
    frames = [feed(stream, scene((146 + i * dx, 144 + i * dy), rect=rect, invert=invert), i) for i in range(5)]
    assert not frames[0]["tracks"] and not frames[1]["tracks"]
    assert len({f["tracks"][0]["id"] for f in frames[2:]}) == 1
    (track,) = frames[-1]["tracks"]
    target = (146 + 4 * dx, 144 + 4 * dy)
    assert track["center"] == pytest.approx(target, abs=1)
    x, y, r, b = track["box"]
    assert x < target[0] < r and y < target[1] < b
    assert track["velocity"] == pytest.approx([dx * 25, dy * 25])
    assert track["bgr"] == pytest.approx([161, 65, 189] if invert else [94, 190, 66], abs=3)
    assert track["samples"] == 4 and track["evidence"]["duration_ms"] == 120
    assert 0 < track["confidence"] <= 1
    json.dumps(frames, allow_nan=False)


def test_actual_elapsed_time_instead_of_frame_count():
    stream = LocalMotion()
    for i, t in enumerate((0, 25, 70, 125)):
        result = feed(stream, scene((127 + t // 5, 100)), i, ms=t)
    (t,) = result["tracks"]
    assert t["velocity"] == pytest.approx([200, 0], abs=0.1)


def test_two_independent_movers_and_static_islands():
    stream = LocalMotion()
    for i in range(4):
        out = feed(stream, scene((70 + 7 * i, 70 + 3 * i), (290 - 4 * i, 175 - 6 * i), (160, 109)), i)
    assert len(out["tracks"]) == 2
    assert sorted(o["velocity"] for o in out["tracks"]) == [[-100, -150], [175, 75]]
    assert len({o["id"] for o in out["tracks"]}) == 2


def test_disappearance_never_preserves_velocity_or_identity_across_occlusion():
    stream = LocalMotion()
    for i in range(4):
        seen = feed(stream, scene((110 + i * 4, 123)), i)
    old = seen["tracks"][0]["id"]
    for i in (4, 5):
        assert not feed(stream, scene(), i)["tracks"]
    again = [feed(stream, scene((110 + i * 4, 123)), i) for i in (6, 7, 8)]
    assert not again[0]["tracks"] and not again[1]["tracks"]
    assert again[-1]["tracks"][0]["id"] != old


def test_coalescing_same_appearance_is_not_an_observed_crossing():
    stream = LocalMotion()
    images = []
    for i in range(8):
        im = scene()
        for x in (110 + 8 * i, 212 - 8 * i):
            cv.circle(im, (x, 130), 9, (210, 70, 225), -1)
        images.append(feed(stream, im, i))
    assert len(images[3]["tracks"]) == 2
    assert not images[6]["tracks"] and not images[7]["tracks"]


def test_distant_motion_still_isolated_from_viewport():
    stream = LocalMotion()
    for i in range(5):
        image = scene((71, 88))
        image[:20, :] = i * 40
        image[:, 360:] = i * 50
        assert not feed(stream, image, i)["tracks"]


@pytest.mark.parametrize("mode", ["flash", "grow", "turn"])
def test_no_false_track_on_colour_or_size_or_direction_change(mode):
    stream = LocalMotion()
    for i in range(5):
        im = scene()
        if mode == "flash":
            cv.circle(im, (121, 122), 8, (95, 48 * i, 86), -1)
        elif mode == "grow":
            cv.rectangle(im, (90, 60), (120 + i * 5, 84), (176, 86, 45), -1)
        else:
            cv.circle(im, (140 + 8 * (i % 2), 103), 7, (33, 196, 240), -1)
        assert not feed(stream, im, i)["tracks"]


def test_global_pan_rejected_even_when_total_change_area_is_small():
    rng = np.random.default_rng(195)
    reference = scene()
    for x, y in rng.integers([45, 39], [337, 224], size=(46, 2)):
        cv.rectangle(reference, (x, y), (x + 6, y + 6), (100, 210, 165), -1)
    stream = LocalMotion()
    for i in range(4):
        out = feed(stream, np.roll(reference, (i, 3 * i), axis=(0, 1)), i)
        assert not out["tracks"]
        if i:
            assert out["reason"] == "global_motion"


def test_replacement_of_the_entire_background_invalidates_old_tracks():
    s = LocalMotion()
    for i in range(4):
        out = feed(s, scene((148 + 5 * i, 120)), i)
    assert out["tracks"]
    changed = feed(s, scene((168, 120), invert=True), 4)
    assert changed["reset"] == "global_motion" and not changed["tracks"]


@pytest.mark.parametrize(
    "opts,reason",
    [
        (dict(epoch=2), "epoch"),
        (dict(seq=8), "missing_frame"),
        (dict(ms=810), "time_gap"),
        (dict(box=(40, 36, 362, 240)), "viewport"),
    ],
)
def test_restart_on_source_or_time_discontinuities(opts, reason):
    s = LocalMotion()
    for i in range(3):
        out = feed(s, scene((110 + i * 4, 100)), i)
    assert out["tracks"]
    reset = feed(s, scene((122, 100)), 3, **opts)
    assert reset["reset"] == reason and not reset["tracks"]


def test_pixels_restored_after_downsampling_large_crop():
    s = LocalMotion()
    for i in range(5):
        image = cv.resize(scene((132 + i * 6, 157 - i * 4)), None, fx=2, fy=2, interpolation=cv.INTER_NEAREST)
        out = feed(s, image, i, box=tuple(2 * x for x in VIEW))
    (found,) = out["tracks"]
    assert found["center"] == pytest.approx([312, 282], abs=2)
    assert found["velocity"] == pytest.approx([300, -200], abs=18)


def test_nonmonotonic_and_out_of_bounds_input_rejected():
    s = LocalMotion()
    feed(s, scene(), 3)
    with pytest.raises(ValueError):
        feed(s, scene(), 2)
    with pytest.raises(ValueError):
        feed(s, scene(), 4, box=[-1, 3, 46, 130])
    with pytest.raises(ValueError):
        LocalMotion(max_gap_ms=0)
