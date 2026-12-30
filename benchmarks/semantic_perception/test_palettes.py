"""Synthetic, uncued geometry and colour relations."""

import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.palettes import observe, PaletteStream


def strip(image, coords, colors, radius, rect=False):
    for (x, y), color in zip(coords, colors, strict=True):
        if rect:
            cv.rectangle(image, (x - radius, y - radius), (x + radius, y + radius), color, -1)
        else:
            cv.circle(image, (x, y), radius, color, -1)


def panel(n=5, angle=0, rect=False, alter=(), shade=None, reflect=False):
    image = np.full((470, 560, 3), 32, np.uint8)
    colors = [(61, 174, 232), (214, 217, 204), (92, 232, 29), (238, 45, 119), (72, 72, 72), (40, 100, 131)][:n]
    seen = colors.copy()
    for i in alter:
        seen[i] = (221, 167, 40)
    if shade is not None:
        seen[0] = shade
    a = np.array([90.0, 80.0])
    b = np.array([80.0, 245.0])
    u = np.array([np.cos(angle), np.sin(angle)])
    small = [tuple(np.rint(a + i * 34 * u).astype(int)) for i in range(n)]
    large = [tuple(np.rint(b + i * 68 * u).astype(int)) for i in range(n)]
    strip(image, small, colors, 10, rect)
    strip(image, large, seen, 20, rect)
    if reflect:
        image = image[:, ::-1]
    return np.ascontiguousarray(image)


@pytest.mark.parametrize(
    "n,angle,rect,alter", [(2, 0.0, False, [0]), (3, 0.0, True, [1]), (5, 0.43, True, [0, 4]), (6, 0.37, False, [1, 4])]
)
def test_scale_shape_count_and_angle(n, angle, rect, alter):
    out = observe(panel(n, angle, rect, alter))
    assert out["status"] == "observed"
    assert out["mismatches"] == alter
    assert not out["unknown"]
    assert 0 < out["confidence"] <= 1
    for i, row in enumerate(out["comparisons"]):
        assert row["status"] == ("mismatch" if i in alter else "match")
        assert row["index"] == row["candidate_index"] == i
        x, y = row["point"]
        l, t, r, b = row["box"]
        assert l < x < r and t < y < b
        assert x == pytest.approx(80 + i * 68 * np.cos(angle), abs=2)
        assert y == pytest.approx(245 + i * 68 * np.sin(angle), abs=2)
        assert 0 <= row["similarity"] <= 1
    json.dumps(out, allow_nan=False)


def test_same_direction_screen_order_without_colour_assignment():
    original = panel(alter=[0, 1])
    mirrored = observe(original[:, ::-1])
    assert mirrored["mismatches"] == [3, 4]
    vertical = observe(original.transpose(1, 0, 2))
    assert vertical["mismatches"] == [0, 1]
    assert vertical["comparisons"][0]["point"] == pytest.approx([245, 80], abs=1)
    assert observe(255 - original)["mismatches"] == [0, 1]


def test_smaller_reference_is_found_regardless_of_location():
    image = panel(alter=[3])
    out = observe(np.ascontiguousarray(image[::-1]))
    assert out["mismatches"] == [3]
    assert out["reference"]["box"][1] > out["candidate"]["box"][1]
    assert out["comparisons"][3]["point"] == pytest.approx([284, 224], abs=1)


def test_specular_center_does_not_override_dominant_colour():
    image = panel()
    cv.circle(image, (80, 245), 6, (255, 255, 255), -1)
    out = observe(image)
    assert not out["mismatches"] and not out["unknown"]
    assert out["comparisons"][0]["bgr"] == [61, 174, 232]
    assert out["comparisons"][0]["status"] == "match"


def test_intermediate_shade_is_unresolved_even_when_geometry_is_clear():
    out = observe(panel(shade=(87, 200, 255)))
    assert out["status"] == "observed" and out["unknown"] == [0]
    assert out["comparisons"][0]["status"] == "unknown"
    assert not out["mismatches"]


def rotated(asymmetric):
    image = np.full((400, 460, 3), 18, np.uint8)
    colors = [(226, 81, 123), (155, 175, 75), (197, 52, 247)]
    small = [(60, 65), (98, 65), (152 if asymmetric else 136, 65)]
    large = [(310, 65), (310, 173 if asymmetric else 141), (310, 249 if asymmetric else 217)]
    strip(image, small, colors, 10)
    strip(image, large, colors[::-1], 20)
    return image


def test_non_parallel_reflection_requires_spacing_evidence():
    ambiguous = observe(rotated(False))
    assert ambiguous["status"] == "ambiguous" and ambiguous["reason"] == "orientation"
    assert not ambiguous["comparisons"]
    resolved = observe(rotated(True))
    assert resolved["reason"] == "spacing"
    assert not resolved["mismatches"]
    assert [r["candidate_index"] for r in resolved["comparisons"]] == [2, 1, 0]


def test_two_equally_plausible_large_groups_are_not_disambiguated_by_colour():
    image = panel(n=3)
    strip(image, [(80, 400), (148, 400), (216, 400)], [(97, 211, 242), (224, 125, 67), (97, 84, 154)], 20)
    out = observe(image)
    assert out["status"] == "ambiguous"
    assert out["candidate"] is None and out["mismatches"] == []


def test_no_mapping_for_missing_or_similarly_sized_shapes():
    image = panel()
    image[210:283, 107:180] = 32
    assert observe(image)["status"] == "unknown"
    image = panel(n=3)
    image[170:] = 32
    strip(image, [(79, 330), (113, 330), (147, 330)], [(120, 170, 220)] * 3, 10)
    assert observe(image)["status"] == "unknown"
    assert observe(np.zeros((96, 128, 3), np.uint8))["status"] == "unknown"


def test_each_change_has_a_visible_side_and_local_stability():
    stream = PaletteStream()
    initial = stream.feed(panel(), 0)
    assert initial["stable_frames"] == 1 and initial["reset"] == "initial"
    repeat = stream.feed(panel(), 32)
    assert repeat["stable_frames"] == 2 and repeat["stable_ms"] == 32
    changed = stream.feed(panel(alter=[1]), 77)
    assert changed["stable_frames"] == 1 and changed["layout_frames"] == 3
    assert changed["comparisons"][3]["stable_frames"] == 3
    assert [(c["side"], c["index"]) for c in changed["changes"]] == [("candidate", 1)]
    image = panel(alter=[1])
    cv.circle(image, (90, 80), 10, (141, 50, 155), -1)
    new_ref = stream.feed(image, 101)
    assert [(c["side"], c["index"]) for c in new_ref["changes"]] == [("reference", 0)]
    json.dumps(new_ref, allow_nan=False)


@pytest.mark.parametrize(
    "ms,seq,epoch,reason",
    [(51, 10, 2, "missing_frame"), (401, 9, 2, "time_gap"), (5, 0, 3, "epoch"), (70, 9, 2, "resize")],
)
def test_source_discontinuity_does_not_create_changes(ms, seq, epoch, reason):
    stream = PaletteStream()
    stream.feed(panel(), 20, seq=8, epoch=2)
    image = panel(alter=[1])
    if reason == "resize":
        image = image[:-10]
    out = stream.feed(image, ms, seq=seq, epoch=epoch)
    assert not out["changes"] and out["reset"] == reason
    assert out["stable_frames"] == 1 and out["stable_ms"] == 0


def test_visibility_loss_requires_fresh_stability():
    stream = PaletteStream()
    stream.feed(panel(), 0)
    lost = stream.feed(np.zeros_like(panel()), 31)
    assert lost["reset"] == "unresolved" and lost["stable_frames"] == 0
    after = stream.feed(panel(alter=[2]), 42)
    assert after["stable_frames"] == 1 and not after["changes"]
    with pytest.raises(ValueError):
        stream.feed(panel(), 40)


def test_cumulative_motion_does_not_keep_old_stability():
    stream = PaletteStream()
    data = [stream.feed(np.roll(panel(), i, axis=1), i * 20) for i in range(6)]
    assert any(row["reset"] == "layout" for row in data)
    assert data[-1]["stable_frames"] < len(data)


def test_gradual_colour_drift_is_measured_against_initial_support():
    stream = PaletteStream()
    for i in range(4):
        out = stream.feed(panel(shade=(200 + i * 8, 111 + i * 8, 72 + i * 8)), i * 25)
    assert out["layout_frames"] == 4
    assert out["stable_frames"] == 1
