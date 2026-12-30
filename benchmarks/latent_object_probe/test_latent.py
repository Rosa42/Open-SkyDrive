"""Check scoring, split and artifact invariants without ONNX inference or any capture files."""

import json

import numpy as np
import pytest
from annotations import BOXES, QUERIES, CROSS
from discover import density, match, nms
from grounding import TRAIN as A2_TRAIN, TEST as A2_TEST
from lab import HERE, MAPS, coverage, grid, regions, pixels, digest
from localize import build
from measure import ap, cell, scoremap, target, visible
from probes import ridge, apply
from refine import fit_threshold
from scenes_probe import TRAIN, DEV, TEST, draw

RESULTS = HERE / "results"
XY = np.float32([0.75, 0.75, 0, 36])
FAKE = np.zeros((42, 60, 1))


def read(n):
    return json.loads((RESULTS / (n + ".json")).read_bytes())


def test_ties_are_scored_at_one_threshold():
    assert ap([0, 1, 1], [3, 3, 2]) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert ap([1, 0, 1], [3, 3, 2]) == ap([0, 1, 1], [3, 3, 2])
    assert ap([0, 0], [2, 1]) is None
    assert fit_threshold(np.array([3.0, 3.0, 1.0]), np.array([1, 0, 1])) == 1
    with pytest.raises(ValueError):
        ap([True], [np.nan])


def test_grid_matches_flattening_and_padding():
    rgb = np.zeros((32, 48, 3), np.uint8)
    rgb[16, 32] = [255, 0, 255]
    x = pixels(rgb)
    np.testing.assert_array_equal(x[0, 5, :3], [1, 0, 1])
    assert x.sum() == 2
    assert cell(FAKE, XY, (1021, 495)) == (25, 47)
    c = grid(FAKE.shape, XY)
    np.testing.assert_allclose(c[25, 47], [(47 * 16 + 8) / 0.75, (25 * 16 + 8 - 36) / 0.75])
    assert visible(FAKE, XY).sum() == 2280
    assert cell(FAKE[::3, ::3], XY, (1021, 495)) == (8, 15)
    assert target(FAKE, XY, [[1, 2, 2, 3]]).sum() == 1
    with pytest.raises(ValueError):
        target(FAKE, XY, [[1500, 0, 1510, 30]])
    with pytest.raises(ValueError):
        regions(FAKE, XY, [[1500, 0, 1510, 30]])


def test_exclusion_and_overlapping_targets():
    boxes = BOXES["R-0"]["fish"]
    own = coverage(FAKE.shape, XY, boxes[:1])[0] > 0
    a = target(FAKE, XY, boxes[1:]).any(0)
    scores = a.astype(float)
    scores[own] = 2.0
    rec = scoremap(FAKE, XY, scores, boxes[1:], own)
    assert rec["top"] and rec["ap"] == 1 and rec["n"] == 2280 - own.sum()
    y = build(FAKE, BOXES["R-523"])
    assert ((y[..., 2] > 0) & (y[..., 3] > 0)).any()
    assert {k.split("-")[0] for k in A2_TRAIN}.isdisjoint(k.split("-")[0] for k in A2_TEST)


def test_matching_capacity_and_empty_inputs():
    a = [0, 0, 16, 16]
    assert len(match([a, a], [a])) == 1
    assert len(match([a], [[0, 0, 8, 16]])) == 1
    assert not match([], [a]) and not match([a], [])
    assert nms([(1, a), (2, a)]) == [a]
    p = density(np.eye(3), 0.5, 2)
    assert p.tolist() == [-1, -1, -1]


@pytest.mark.parametrize("shape", [(3, 5), (5, 3)])
def test_closed_form_with_unpenalized_bias(shape):
    rng = np.random.default_rng(7)
    x = rng.normal(size=shape)
    y = rng.normal(size=(len(x), 2))
    model = ridge(x, y)
    np.testing.assert_allclose(apply(x, model).mean(0), y.mean(0))
    z = np.c_[x, np.ones(len(x))]
    ref = np.linalg.solve(z.T @ z + np.diag([1] * x.shape[1] + [0]), z.T @ y)
    np.testing.assert_allclose(apply(x, model), z @ ref)


def test_frozen_arms_have_identical_scenes_and_distinct_initializations():
    groups = [*TRAIN, *DEV, *TEST]
    assert groups == list(range(32))
    digests = {f"S{i}": digest(draw(i)[0]) for i in groups}
    assert len(set(digests.values())) == 32
    for arm in ("syn", "rand", "rand2", "rand3", "dinosyn"):
        batch = read(arm)
        assert {k: v["sha256"] for k, v in batch["rows"].items()} == digests
        assert batch["weights"]["matched"] == 1291
    assert len({read(arm)["control_sha"] for arm in ("rand", "rand2", "rand3")}) == 3
    pp = read("probes")
    k = max([f"L{i}" for i in range(1, 17)], key=lambda k: pp["syn"][k]["dev"]["fg_miou"])
    assert k == read("choice")["layer"]
    for arm in ("syn", "rand", "rand2", "rand3"):
        assert pp[arm][k]["params"] == 3845
        assert len(pp[arm][k]["by_scene"]) == 10
        assert np.sum(pp[arm][k]["test"]["confusion"]) == 3600


def test_depth_and_raw_tensors():
    raw = read("real")
    assert len(raw["rows"]) == 16
    assert set(raw["shapes"]) == set(MAPS) | {"Global", "xy"}
    err = np.max([v["max_errors"] for v in raw["rows"].values()], axis=0)
    assert np.all(err < np.array([1e-4, 1e-4, 0.003, 1e-4]))
    d = read("depth")["rows"]
    assert len(d) == 17
    assert all(v["max_error"] < 1e-4 and len(v["run_ms"]) == 16 for v in d.values())
    assert len({v["bgr_sha256"] for v in d.values()}) == 1
    assert read("weights")["matched_full_tensors"] == 1285


def test_discovery_has_one_to_one_hits_and_separate_holdout():
    for m in read("discovery").values():
        t = m["totals"]
        assert np.array_equal(np.add(t["dev"], t["B1"]), t["all"])
        assert t["B1"][1] == 20 and t["dev"][1] == 108
        for row in m["frames"].values():
            assert row["proposals"] <= 32
            hits = row["hits"]
            assert all(len({pair[j] for pair in hits}) == len(hits) for j in (0, 1))
            assert all(pair[2] >= 0.5 for pair in hits)
    assert read("alternatives")["summary"]["union"] == [117, 128, 864, 81]


def test_offline_viewer_complete_and_consistent():
    html = (RESULTS / "explore.html").read_text(encoding="utf8")
    data, _ = json.JSONDecoder().raw_decode(html.split("const d=", 1)[1])
    assert len(data["cases"]) == len(QUERIES + CROSS)
    assert len(data["cmap"]) == 256
    q = read("query")
    for i, case in enumerate(data["cases"]):
        assert set(case["maps"]) == set(MAPS) | {"DINO"}
        for layer in MAPS:
            assert case["maps"][layer]["ap"] == pytest.approx(q[i]["layers"][layer]["ap"])
