import cv2 as cv
import numpy as np
import pytest

from freefall.perception.occlusion import Tracker


def rectangle(x=110, y=95):
    return [x, y, x + 144, y + 80]


def scene(x=110, y=95, *, covered=False, variant="texture"):
    image = np.full((260, 400, 3), 31, np.uint8)
    l, t, r, b = rectangle(x, y)
    tile = image[t:b, l:r]
    if variant == "texture":
        tile[:] = np.random.default_rng(23).integers(0, 255, tile.shape, dtype=np.uint8)
    elif variant == "solid":
        tile[:] = [132, 60, 230]
    elif variant == "panels":
        tile[:] = [168, 178, 212]
        tile[:, :7] = tile[:, -7:] = [52, 120, 180]
        cv.putText(tile, "6xF", (38, 21), cv.FONT_HERSHEY_SIMPLEX, 0.7, (12, 12, 12), 2)
        tile[32:69, 12:-12] = 239
    if covered:
        tile[21:64, 20:-20] = 13
    return image


@pytest.mark.parametrize("variant", ["texture", "solid", "panels"])
def test_center_disappears_while_perimeter_moves(variant):
    tr = Tracker(scene(variant=variant), rectangle(), 0, 2, 0)
    for seq in range(1, 8):
        x, y = 110 + seq * 14, 95 - seq * 3
        assert tr.update(scene(x, y, covered=True, variant=variant), 60 * seq, 2, seq) == rectangle(x, y), tr.reason
        assert tr.support >= 2


def test_occlusion_changes_sides_and_movement_reverses():
    tr = Tracker(scene(), rectangle(), 0, 2, 0)
    for seq, x in enumerate([121, 128, 129, 123, 110], 1):
        view = scene(x, covered=True)
        if seq % 2:
            view[:, x : x + 32] = 0
        else:
            view[:, x + 100 : x + 144] = 0
        assert tr.update(view, seq * 55, 2, seq) == rectangle(x), tr.reason


def test_no_blind_prediction_and_no_revival():
    tr = Tracker(scene(), rectangle(), 0, 2, 0)
    assert tr.update(scene(120), 50, 2, 1) == rectangle(120)
    assert tr.update(np.zeros_like(scene()), 100, 2, 2) is None
    assert tr.update(scene(140), 150, 2, 3) is None
    assert not tr.support


def test_matching_single_corner_is_not_enough():
    ref = scene()
    tr = Tracker(ref, rectangle(), 0, 2, 0)
    masked = np.full_like(ref, 55)
    masked[90:117, 103:148] = ref[90:117, 103:148]
    assert tr.update(masked, 50, 2, 1) is None


def test_identical_distant_peaks_are_ambiguous():
    tile = np.random.default_rng(7).integers(0, 255, (10, 8, 3), dtype=np.uint8)
    image = np.tile(tile, (26, 50, 1))
    tr = Tracker(image, rectangle(), 0, 2, 0)
    assert tr.update(image, 55, 2, 1) is None
    assert tr.reason == "ambiguous"


def test_no_perimeter_features():
    ref = np.zeros_like(scene())
    tr = Tracker(ref, rectangle(), 0, 2, 0)
    assert tr.update(ref, 40, 2, 1) is None
    assert tr.reason == "insufficient_texture"


@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("damaged", [True, False])
def test_only_narrow_silhouette_remains(vertical, damaged):
    w, h = (68, 212) if vertical else (212, 68)

    def panel(x, y, cover=False):
        image = np.full((380, 420, 3), 31, np.uint8)
        tile = image[y : y + h, x : x + w]
        tile[:] = (172, 212, 190)
        if cover:
            tile[10:-10, 10:-10] = 0
            if damaged:
                tile[:25, :25] = 0
        return image, [x, y, x + w, y + h]

    tr = Tracker(*panel(95, 90), 0, 0, 0)
    assert len(tr.corners) == 4
    view, box = panel(115, 77, True)
    assert tr.update(view, 85, 0, 1) == box
    assert tr.support == 3


@pytest.mark.parametrize("ms,epoch,seq", [(0, 2, 1), (251, 2, 1), (42, 2, 2), (42, 3, 1), (float("nan"), 2, 1)])
def test_discontinuity_invalidates_even_perfect_reference(ms, epoch, seq):
    ref = scene()
    tr = Tracker(ref, rectangle(), 0, 2, 0)
    assert tr.update(ref, ms, epoch, seq) is None
    assert tr.update(ref, 80, 2, 1) is None


def test_hard_expiry_is_relative_to_original_reference():
    ref = scene()
    tr = Tracker(ref, rectangle(), 0, 2, 0, ttl_ms=150)
    assert tr.update(ref, 80, 2, 1) == rectangle()
    assert tr.update(ref, 150, 2, 2) is None
    assert tr.reason == "expired"


def test_invalid_size_or_reference_box():
    ref = scene()
    assert Tracker(ref, [-4, 10, 25, 50], 0, 1, 0).update(ref, 55, 1, 1) is None
    assert Tracker(ref, rectangle(), 0, 1, 0).update(ref[:-1], 55, 1, 1) is None
    with pytest.raises(ValueError):
        Tracker(ref, rectangle(), 0, 1, 0, ttl_ms=0)
