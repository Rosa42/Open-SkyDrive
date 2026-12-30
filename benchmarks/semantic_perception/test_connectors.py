import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

if __package__:
    from .connectors import Paths, _sample, parse, paths, select
else:
    from connectors import Paths, _sample, parse, paths, select


def instruction(direction="right"):
    return dict(
        connect="Drag from panel to panel",
        direction="Move " + direction,
        straight="Flat links allowed",
        curve="Curve below the symbols",
    )


def observation():
    a = dict(id=14, box=[40, 230, 300, 260])
    b = dict(id=5, box=[450, 230, 700, 260])
    gap = dict(left_id=14, right_id=5, start=[299, 230], end=[450, 230], width=150, dy=0, confidence=0.95)
    group = dict(center=[375, 168], box=[333, 158, 417, 178], confidence=0.93, members=[[333, 158, 417, 178]])
    return dict(surfaces=[a, b], gaps=[gap], groups=[group])


def test_grounded_link_and_optional_waypoint():
    request = instruction()
    text = ". ".join(request.values())
    assert not parse(request, "Never " + text)
    assert not parse(instruction("left"), text)
    assert not parse({**request, "connect": "Drag from panel to box"}, text)
    geometry = observation()
    for direction in ("left", "right"):
        request = instruction(direction)
        plan = parse(request, ". ".join(request.values()))
        p = paths(geometry, geometry["gaps"][0], plan)
        assert len(p) == 2
        curve = p["curve"][1]
        assert curve[0] == p["line"][1][0]
        assert curve[-1] == p["line"][1][-1]
        assert (curve[-1][0] - curve[0][0]) * plan["sign"] > 0
        assert 178 < curve[len(curve) // 2][1] < 200
    geometry["groups"] *= 2
    assert list(paths(geometry, geometry["gaps"][0], plan)) == ["line"]
    geometry["gaps"][0]["uncertain"] = [1]
    assert not paths(geometry, geometry["gaps"][0], plan)


def test_receipt_and_fresh_observations():
    p = instruction()
    c = Paths(parse(p, ". ".join(p.values())), lambda **kw: None)
    geo = observation()
    c.stream = SimpleNamespace(feed=lambda *a, **kw: geo)

    def frame(seq, epoch=0):
        return c.observe(None, dict(ms=seq * 90, seq=seq, epoch=epoch, phase="changing", regions=[]))

    assert not frame(1)
    ident, gap, choices = frame(2)
    assert frame(3)[0] == ident
    c.receipt(ident, gap, 270)
    assert not frame(4)
    assert not frame(5, 1)
    assert not frame(6, 1)
    model = Mock()
    model.choose.return_value = SimpleNamespace(
        choice="wait", needs_review=False, confidence=0.9, route="fake", latency_ms=0
    )
    assert select(model, c.plan, {k: v[0] for k, v in choices.items()})["selection"] == "wait"


def sequence():
    request = instruction()
    c = Paths(parse(request, ". ".join(request.values())), lambda **kw: None)

    def step(seq, geo):
        return c.observe(None, dict(ms=seq * 60, seq=seq, epoch=0, phase="changing"), geometry=geo)

    return step


def test_ambiguous_anchors_do_not_revert_to_an_estimated_endpoint():
    step = sequence()
    scene = observation()
    markers = [dict(center=[x, 230], confidence=0.9) for x in (240, 270)]
    scene["gaps"][0].update(start_markers=markers)
    assert not step(1, scene)
    assert not step(2, scene)
    assert not step(3, observation())
    assert step(4, observation())


def test_unpaired_marker_or_visible_stroke_cannot_license_another_drag():
    step = sequence()
    scene = observation()
    scene["gaps"][0].update(start_markers=[dict(center=[250, 230], confidence=0.9)])
    assert not step(1, scene)
    assert not step(2, scene)
    occupied = observation()
    occupied["gaps"][0].update(ridge_span=0.95)
    assert not step(3, occupied)
    assert not step(4, occupied)
    assert not step(5, observation())
    assert step(6, observation())


def test_line_consumes_only_local_overlap_and_uses_visible_markers():
    scene = observation()
    gap = scene["gaps"][0]
    request = dict(instruction(), curve="")
    plan = parse(request, ". ".join(request.values()))
    start, end = paths(scene, gap, plan)["line"][1]
    assert 0 < gap["start"][0] - start[0] < gap["width"] / 4
    assert 0 < end[0] - gap["end"][0] < gap["width"] / 4
    for key, x in (("start_markers", 230), ("end_markers", 516)):
        gap[key] = [dict(center=[x, 230], confidence=0.95)]
    assert paths(scene, gap, plan)["line"][1] == [[230, 230], [516, 230]]


@pytest.mark.parametrize(
    "start,mid,end",
    [
        ([17, 70], [36, 65], [55, 60]),
        ([12, 250], [123, 178], [268, 248]),
        ([25, 68], [350, 195], [867, 61]),
        ([40, 530], [455, 175], [992, 450]),
    ],
)
def test_adaptive_interpolation_stays_within_two_pixels(start, mid, end):
    points = _sample(start, mid, end)
    assert points[0] == start and points[-1] == end
    x, y = start
    width = end[0] - x
    dy = end[1] - y
    s = (mid[0] - x) / width
    amplitude = (mid[1] - y - dy * s) / (s * (1 - s))
    if math.isclose(amplitude, 0):
        assert len(points) == 2
    else:
        assert len(points) <= math.ceil(math.sqrt(abs(amplitude) / 6)) + 2
    for (l, t), (r, b) in zip(points, points[1:]):
        assert r > l
        for column in range(l, r + 1):
            u = (column - x) / width
            actual = t + (b - t) * (column - l) / (r - l)
            assert abs(actual - (y + u * dy + amplitude * u * (1 - u))) <= 2


def test_options_need_two_qualifying_frames():
    step = sequence()
    weak = observation()
    weak["gaps"][0]["confidence"] = 0.3
    assert not step(1, weak)
    assert not step(2, observation())
    assert step(3, observation())
    assert not step(5, observation())
    assert step(6, observation())
    assert not step(7, dict(observation(), reset="time_gap"))
    assert step(8, observation())


def test_no_arbitrary_choice_if_one_prior_gap_has_two_current_matches():
    step = sequence()
    assert not step(1, observation())
    geo = observation()
    geo["gaps"] *= 2
    assert not step(2, geo)
    assert not step(3, observation())
    assert step(4, observation())


def test_waypoint_motion_must_agree_with_the_surfaces():
    step = sequence()
    assert not step(1, observation())
    geo = observation()
    geo["groups"][0].update(center=[375, 115], box=[333, 105, 417, 125])
    assert not step(2, geo)
    assert step(3, geo)
    moved = observation()
    for surface in moved["surfaces"]:
        surface["box"][0] += 37
        surface["box"][2] += 37
    for key in ("start", "end"):
        moved["gaps"][0][key][0] += 37
    moved["groups"][0].update(center=[412, 115], box=[370, 105, 454, 125])
    assert "curve" in step(4, moved)[2]
