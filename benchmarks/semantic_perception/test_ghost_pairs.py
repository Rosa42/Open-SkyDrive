"""Synthetic, procedurally drawn cards. No saved frames or task data."""

from copy import deepcopy
import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.ghost_pairs import ghost_pairs


def test_fast_path_keeps_rivals_truncation_and_group_checks():
    from freefall.perception.ghost_pairs import Measurements

    image = canvas()
    a = draw(image, 12, 15)
    b = draw(image, 137, 25, faded=True)
    c = draw(image, 254, 42, faded=True)
    d = draw(image, 405, 66, version=1)
    cache = Measurements()
    for candidates, limit in [
        ([a, d], 32),
        ([b, c], 32),
        ([a, b], 32),
        ([a, b, c], 32),
        ([a, b, c], 2),
        ([d, a, b, c], 32),
        ([dict(box=a, group=1), dict(box=b, group=2)], 32),
        ([dict(box=a, group=1), dict(box=b, group=1)], 32),
        ([a, [-1, 0, 32, 48], dict(box=b, status="missing")], 32),
        ([b, a, a], 32),
        ([], 32),
    ]:
        report = ghost_pairs(image, candidates, limit=limit)
        fast = ghost_pairs(image, candidates, limit=limit, cache=cache, matches_only=True)
        assert fast == {k: v for k, v in report.items() if k != "regions"}
        assert ghost_pairs(image, candidates, limit=limit, cache=cache) == report


def test_no_foreground_work_for_incompatible_edges_and_no_negative_cache(monkeypatch):
    from freefall.perception import ghost_pairs as gp

    frame = canvas()
    a = draw(frame, 15, 15)
    b = draw(frame, 204, 15)
    c = draw(frame, 364, 15, faded=True)
    calls = []
    original = gp._foreground

    def count(roi):
        calls.append(roi.shape)
        return original(roi)

    monkeypatch.setattr(gp, "_foreground", count)
    cache = gp.Measurements()
    assert not ghost_pairs(frame, [a, b], cache=cache, matches_only=True)["matches"]
    assert not ghost_pairs(frame, [dict(box=a, group=0), dict(box=c, group=1)], cache=cache, matches_only=True)[
        "matches"
    ]
    assert not calls
    assert len(ghost_pairs(frame, [a, c], cache=cache, matches_only=True)["matches"]) == 1
    assert len(calls) == 2
    assert not ghost_pairs(frame, [a, b, c], cache=cache, matches_only=True)["matches"]
    assert len(calls) == 3
    frame[18, 14] ^= 6
    assert not ghost_pairs(frame, [a, b, c], cache=cache, matches_only=True)["matches"]
    assert len(calls) == 4


def test_short_integer_quantiles_match_linear_interpolation_including_endpoints():
    from freefall.perception.ghost_pairs import _percentiles

    random = np.random.default_rng(27)
    for n in range(1, 194):
        values = random.integers(0, 256, n, dtype=np.uint8)
        assert np.array_equal(_percentiles(values), np.percentile(values.astype(np.int16), [20, 80]))


def test_opposite_rims_keep_every_unrounded_profile_sample():
    from freefall.perception.ghost_pairs import _profiles

    rng = np.random.default_rng(970)
    for h, w in ((28, 35), (54, 49), (158, 195), (208, 61)):
        pad = round(0.08 * min(h, w))
        frame = rng.integers(0, 256, (h + 2 * pad, w + 2 * pad, 3), dtype=np.uint8)
        for image in (frame, frame[::-1, ::-1], frame.transpose(1, 0, 2)):
            expected = []
            for view in (image, image.swapaxes(0, 1)):
                cut = pad + round(0.13 * (view.shape[1] - 2 * pad))
                for side in (view, view[::-1]):
                    band = side[: 2 * pad + 1, cut:-cut]
                    expected.append(cv.absdiff(band[3:], band[:-3]).max(axis=(0, 2)))
            actual = list(_profiles(image, pad))
            assert len(actual) == len(expected)
            for a, b in zip(actual, expected):
                assert a.dtype == b.dtype and np.array_equal(a, b)


def test_component_lookup_preserves_every_retained_and_discarded_label():
    from freefall.perception.ghost_pairs import _component_mask

    rng = np.random.default_rng(33)
    for count in (2, 7, 99, 100):
        ids = np.arange(143 * 55, dtype=np.int32).reshape(143, 55) % count
        keep = rng.random(count) > 0.45
        for labels in (ids, ids[::-1, ::2], ids.T):
            result = _component_mask(labels, keep)
            assert result.dtype == np.uint8 and np.array_equal(result, keep[labels].astype(np.uint8))


def test_border_roles_match_padded_profile_edges_in_both_orientations():
    from freefall.perception.ghost_pairs import _border

    def reference(patch, pad):
        broken = continuous = 0
        for view in (patch, patch.swapaxes(0, 1)):
            cut = pad + round(0.13 * (view.shape[1] - 2 * pad))
            for side in (view, view[::-1]):
                stripe = side[: 2 * pad + 1, cut:-cut].astype(np.int16)
                edge = np.abs(stripe[3:] - stripe[:-3]).max(axis=(0, 2))
                low, high = np.percentile(edge, [20, 80])
                if high < 12:
                    continue
                mask = edge > (low + high) / 2
                starts = np.flatnonzero(np.diff(np.pad(mask.astype(np.int8), 1)) == 1)
                spacing = np.diff(starts)
                if (
                    high - low >= 10
                    and low <= 0.6 * high
                    and len(spacing) >= 2
                    and 0.2 <= mask.mean() <= 0.8
                    and spacing.std() <= 0.35 * spacing.mean()
                ):
                    broken += 1
                elif low >= 10:
                    continuous += 1
        return broken, continuous

    rng = np.random.default_rng(32)
    for n in [28, 53, 84, 129, 146]:
        pad = round(0.08 * n)
        patch = rng.integers(0, 256, (n + 2 * pad, n + 2 * pad + 7, 3), dtype=np.uint8)
        for profile in (None, (0, 11), (10, 12), (10, 20), (20, 30), (18, 57)):
            if profile:
                patch[:] = 0
                edge = np.where(np.arange(patch.shape[1]) % 7 < 3, *profile)
                patch[pad : pad + 2] = edge[:, None]
                patch[-pad - 1 :] = profile[-1]
            for current in (patch, patch[::-1], patch.transpose(1, 0, 2)):
                assert _border(current, pad) == reference(current, pad)


def test_foreground_contrast_is_bit_identical_on_strided_gradient_and_noise():
    from freefall.perception.ghost_pairs import _contrast

    rng = np.random.default_rng(219)
    for h, w in [(9, 20), (25, 19), (78, 101), (75, 80), (149, 172)]:
        image = rng.integers(0, 256, size=(h + 4, w + 6, 3), dtype=np.uint8)
        for patch in (image[2:-2, 3:-3], image[::-1, ::-1], image.transpose(1, 0, 2)):
            data = patch.astype(np.float32)
            u = np.linspace(0, 1, patch.shape[1], dtype=np.float32)[None, :, None]
            v = np.linspace(0, 1, patch.shape[0], dtype=np.float32)[:, None, None]
            base = data[:, :4].mean(axis=1, keepdims=True) * (1 - u) + data[:, -4:].mean(axis=1, keepdims=True) * u
            rest = data - base
            base += rest[:4].mean(axis=0, keepdims=True) * (1 - v) + rest[-4:].mean(axis=0, keepdims=True) * v
            expected = np.max(np.abs(data - base), axis=2).clip(0, 255).astype(np.uint8)
            assert np.array_equal(_contrast(patch), expected)


def test_only_identical_padded_pixels_can_skip_measurement(monkeypatch):
    from freefall.perception import ghost_pairs as gp

    frame = canvas()
    boxes = [draw(frame, 15, 15, faded=True), draw(frame, 320, 162)]
    report = ghost_pairs(frame, boxes)
    original = gp._measure
    calls = []

    def count(image, box):
        calls.append(tuple(box))
        return original(image, box)

    monkeypatch.setattr(gp, "_measure", count)
    cache = gp.Measurements()
    first = ghost_pairs(frame, boxes, cache=cache)
    assert first == report
    first["regions"][0]["glyph_box"][0] += 1
    assert ghost_pairs(frame.copy(), boxes, cache=cache) == report
    assert len(calls) == 2
    frame[22, 14] ^= 64
    ghost_pairs(frame, boxes, cache=cache)
    assert calls[2:] == [tuple(boxes[0])]
    ghost_pairs(frame, [], cache=cache)
    calls.clear()
    ghost_pairs(frame, boxes[::-1], cache=cache)
    assert calls == list(map(tuple, boxes[::-1]))


def canvas():
    return np.full((354, 536, 3), 22, np.uint8)


def draw(image, x, y, *, size=96, faded=False, broken=None, version=0, blank=False):
    w, h = size, round(size * 1.28)
    patch = image[y : y + h, x : x + w]
    if broken is None:
        broken = faded
    if not broken:
        p = np.linspace(0, 1, h)[:, None, None]
        q = np.linspace(0, 1, w)[None, :, None]
        patch[:] = np.uint8((1 - p) * np.array([67, 119, 164]) + p * np.array([91, 48, 47]) + q * np.array([8, 17, 9]))
    else:
        patch[:] = np.linspace(23, 33, h)[:, None, None]
        for n in (0, w - 1):
            for j in range(0, h, 11):
                cv.line(patch, (n, j), (n, j + 5), (107, 117, 118), 2)
        for n in (0, h - 1):
            for i in range(0, w, 11):
                cv.line(patch, (i, n), (i + 5, n), (107, 117, 118), 2)
    if not blank:
        color = (114, 118, 117) if faded else (233, 199, 19)
        points = np.array([[-3, -3], [0, -3], [0, -1], [3, -1], [3, 1], [0, 1], [0, 3], [-3, 3]])
        if version:
            points = points[:, ::-1] * [1, -1]
        points = np.rint(points * size / 12 + np.array([w // 2, h // 2])).astype(np.int32)
        cv.fillPoly(patch, [points], color, lineType=cv.LINE_AA)
    return [x, y, x + w, y + h]


def test_reciprocal_pairs_with_gradient_and_shuffled_positions_and_sizes():
    image = canvas()
    boxes = [
        draw(image, 14, 18, faded=True),
        draw(image, 343, 159, version=1),
        draw(image, 200, 40, faded=True, version=1, size=117),
        draw(image, 67, 194, size=82),
    ]
    layout = dict(controls=[dict(box=b, group=123, id=None) for b in boxes])
    original, old = image.copy(), deepcopy(layout)
    report = ghost_pairs(image, layout)
    assert np.array_equal(original, image) and old == layout
    assert not report["unknown"] and not report["ambiguous"]
    assert {(p["source_index"], p["destination_index"]) for p in report["matches"]} == {(1, 2), (3, 0)}
    for pair in report["matches"]:
        assert pair["source"] == boxes[pair["source_index"]]
        assert pair["destination"] == boxes[pair["destination_index"]]
        assert pair["evidence"]["dashed_sides"] >= 2 and pair["reason"] == "reciprocal"
        assert "action" not in pair
    json.dumps(report, allow_nan=False)


def test_two_equivalent_outlines_remain_ambiguous_and_truncation_does_not_resolve_them():
    image = canvas()
    boxes = [draw(image, 84, 30), draw(image, 213, 117, faded=True), draw(image, 347, 168, faded=True)]
    report = ghost_pairs(image, boxes)
    assert not report["matches"] and report["ambiguous"]
    limited = ghost_pairs(image, boxes, limit=2)
    assert not limited["matches"] and limited["dropped"] == 1
    assert limited["ambiguous"][0]["reason"] == "truncated"


def test_rotating_the_entire_scene_preserves_roles_and_duplicate_source_does_not_win():
    image = canvas()
    a = draw(image, 43, 75)
    b = draw(image, 341, 72, faded=True, size=114)
    rotated = cv.rotate(image, cv.ROTATE_90_CLOCKWISE)
    boxes = [[image.shape[0] - d, x, image.shape[0] - y, r] for x, y, r, d in (b, a)]
    (pair,) = ghost_pairs(rotated, boxes)["matches"]
    assert pair["source_index"] == 1 and pair["destination_index"] == 0
    repeated = ghost_pairs(rotated, [*boxes, boxes[1]])
    assert not repeated["matches"] and repeated["ambiguous"]


@pytest.mark.parametrize("variant", ["shape", "solid", "empty", "same_strength", "different_group", "missing"])
def test_no_inference_from_layout_or_border_alone(variant):
    image = canvas()
    a = draw(image, 27, 135)
    b = draw(
        image,
        322,
        40,
        version=int(variant == "shape"),
        blank=variant == "empty",
        faded=variant != "same_strength",
        broken=variant != "solid",
    )
    controls = [
        dict(box=a, group=0),
        dict(box=b, group=int(variant == "different_group"), status="missing" if variant == "missing" else "observed"),
    ]
    report = ghost_pairs(image, controls)
    assert not report["matches"] and not report["ambiguous"]
    assert report["unknown"] == [0, 1]


def test_input_validation_and_automatic_empty_discovery():
    image = canvas()
    assert not ghost_pairs(image)["matches"]
    report = ghost_pairs(image, [[0, 0, 5, 5], [-1, 0, 55, 66]])
    assert report["unknown"] == [0, 1]
    with pytest.raises(ValueError):
        ghost_pairs(image, limit=0)
    with pytest.raises(ValueError):
        ghost_pairs(image[:, :, 0])


def test_neutral_glyph_requires_independent_edges_and_uncontested_correspondence():
    image = canvas()
    a = draw(image, 27, 135)
    b = draw(image, 322, 40, faded=True)

    def patch(box, pad=0):
        x, y, r, d = box
        return image[y + pad : d - pad, x + pad : r - pad]

    source = patch(a)
    source[source[:, :, 0] > 160] = 236
    target = patch(b, 10)
    target[target[:, :, 0] > 70] = (103, 118, 101)
    (hit,) = ghost_pairs(image, [a, b])["matches"]
    assert hit["evidence"]["edge_correlation"] > 0.9
    assert not ghost_pairs(image, [dict(box=a, group=1), dict(box=b, group=2)])["matches"]
    # A duplicate source with a competing shape must block a choice.
    c = draw(image, 158, 65)
    patch(c)[:] = source
    result = ghost_pairs(image, [a, b, c])
    assert not result["matches"] and result["ambiguous"]
    # Preserve the silhouette but change the internal structure.
    for y in range(0, len(target), 4):
        stripe = target[y : y + 2]
        stripe[stripe[:, :, 0] > 70] = (62, 73, 65)
    assert not ghost_pairs(image, [a, b])["matches"]
