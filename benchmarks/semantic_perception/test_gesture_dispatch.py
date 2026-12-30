"""Transport tests using a recorder, without a connected input device."""

from types import SimpleNamespace

import pytest

from run_local import dispatch


def moves(source, points, *, fail=False):
    out = []

    def move(x, y):
        if fail and out:
            raise ValueError("outside")
        out.append([x, y])

    host = SimpleNamespace(move=move, down=lambda: out.append("down"), up=lambda: out.append("up"))
    try:
        dispatch(host, dict(op="drag", source=source, points=points))
    finally:
        assert out[-1] == "up"
    return out


@pytest.mark.parametrize("source", ["edit", "comparison"])
def test_direct_placement_has_one_intermediate_point(source):
    assert moves(source, [[50, 90], [850, 410]]) == [[50, 90], "down", [450, 250], [850, 410], "up"]
    with pytest.raises(ValueError, match="outside"):
        moves(source, [[10, 50], [510, 160]], fail=True)


def test_freehand_and_multi_segment_routes_preserve_sample_density():
    assert len(moves("connection", [[50, 90], [850, 410]])) > 10
    points = [[45, 25], [645, 310], [821, 106]]
    for source in ["edit", "comparison", "connection", "other"]:
        sent = moves(source, points)
        assert all(point in sent for point in points) and len(sent) > 10
