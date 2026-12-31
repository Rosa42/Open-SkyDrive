import numpy as np

import tiles


def test_coordinates_round_robin_and_deduplication():
    image = np.zeros((31, 62, 3), dtype=np.uint8)

    def detector(crop, limit):
        h, w = crop.shape[:2]
        return [dict(box=[0, 0, 2, 2]), dict(box=[0, 0, 2, 2]), dict(box=[0, 0, w, h])]

    result = tiles.centers(image, 3, detector)
    assert result[:9] == [(x, y) for y in (1, 11, 21) for x in (1, 21, 42)]
    assert len(result) == 18
    assert result[-1] == (51, 25)
    assert tiles.centers(image, 1, detector) == [(1, 1), (31, 15)]


def test_budget_with_sparse_tile():
    a = [(i, i) for i in range(20)]
    b = a[:4]
    assert {len(v) for v in tiles.equal(55, 40, 32, a, b).values()} == {4}
    assert {len(v) for v in tiles.equal(55, 40, 32, [], b).values()} == {0}
    assert {len(v) for v in tiles.equal(55, 40, 2, b, b).values()} == {2}


def test_center_coverage_is_not_a_click():
    case = dict(box_type="bbox", box_coordinates=[1, 1, 1, 1])
    ref = dict(raw=False, covered=False, success=False)
    counts = tiles.measure(case, ref, dict(full=[(0, 0)], tiles=[(1, 1)], grid=[(2, 2)]))
    assert counts["raw_missing"] == counts["tiles_new"] == counts["grid_new"] == 1
    assert counts["full"] == 0
    assert tiles.measure(dict(box_type="refusal"), ref, dict(tiles=[(3, 2)])) == {}
