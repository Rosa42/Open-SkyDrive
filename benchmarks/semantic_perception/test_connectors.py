import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

if __package__:
    from .connectors import Paths, _sample, parse, paths, select
    from .path_continuity import same_route
else:
    from connectors import Paths, _sample, parse, paths, select
    from path_continuity import same_route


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


def _pieces(boxes):
    bounds = [fn(box[i] for box in boxes) for i, fn in enumerate((min, min, max, max))]
    x, y, r, b = bounds
    return dict(box=bounds, center=[(x + r - 1) // 2, (y + b - 1) // 2], members=boxes, confidence=0.78)


def _split_scene(dx, count, cut):
    scene = observation()
    a, b = scene["surfaces"]
    a["box"] = [40 + dx, 230, 300 + dx, 276]
    b["box"] = [600 + dx, 180, 840 + dx, 226]
    scene["gaps"][0].update(start=[299 + dx, 230], end=[600 + dx, 180], width=300, dy=-50)
    spacing = 60 if count == 3 else 48
    xs = [435 + dx + round((i - (count - 1) / 2) * spacing) for i in range(count)]
    items = [[x, 72, x + 30, 86] for x in xs]
    scene["groups"] = [_pieces(items)] if cut is None else [_pieces(items[:cut]), _pieces(items[cut:])]
    return scene


@pytest.mark.parametrize("direction,dx,count,first,last", [
    ("left", -13, 4, 1, -1),
    ("right", 16, 3, 1, -1),
    ("right", 13, 4, 1, None),
    ("left", -22, 3, None, 1),
])
def test_changed_partition_only_replans_the_current_complete_member_set(direction, dx, count, first, last):
    request = instruction(direction)
    c = Paths(parse(request, ". ".join(request.values())), lambda **kw: None)
    before, after = _split_scene(0, count, first), _split_scene(dx, count, last)
    complete = _split_scene(dx, count, None)
    proposals = [paths(g, g["gaps"][0], c.plan) for g in (before, after, complete)]
    assert len(proposals[0]["curve"][1]) != len(proposals[1]["curve"][1])
    state = dict(ms=100, seq=1, epoch=0, phase="changing")
    assert c.observe(None, state, geometry=before) is None
    offer = c.observe(None, dict(state, seq=2, ms=180), geometry=after)
    assert offer and offer[1] == after["gaps"][0] and offer[2] == proposals[2]
    c.receipt(offer[0], offer[1], 181)
    assert c.observe(None, dict(state, seq=3, ms=265), geometry=before) is None


@pytest.mark.parametrize("fault", [
    "missing", "extra", "duplicate_before", "duplicate_after", "weak", "independent", "competing",
    "opposite_edge", "marker", "reset", "skipped", "epoch", "source", "late", "second_opening",
])
def test_repartition_cannot_supply_missing_or_ambiguous_evidence(fault):
    request = instruction()
    c = Paths(parse(request, ". ".join(request.values())), lambda **kw: None)
    before, after = _split_scene(0, 3, 1), _split_scene(16, 3, -1)
    state = dict(ms=100, seq=1, epoch=0, phase="changing", stream="one")
    new = dict(state, seq=2, ms=180)
    if fault == "missing":
        after["groups"].pop()
    elif fault == "extra":
        after["groups"][-1]["members"].append([529, 72, 540, 86])
    elif fault.startswith("duplicate"):
        scene = before if fault == "duplicate_before" else after
        scene["groups"].append(_pieces(scene["groups"][0]["members"][:1]))
    elif fault == "weak":
        before["groups"][0]["confidence"] = 0.3
    elif fault == "independent":
        before["groups"][0] = _pieces([[358, 72, 388, 86]])
    elif fault == "competing":
        after["groups"].append(_pieces([[422, 110, 496, 128]]))
    elif fault == "opposite_edge":
        after["gaps"][0].update(end=[636, 180], width=320)
    elif fault == "marker":
        after["gaps"][0]["start_markers"] = [dict(center=[274, 230], confidence=0.97)]
    elif fault == "second_opening":
        for scene in (before, after):
            # Both independent tracks would require repartition. Do not pick one.
            shift = 900
            for surface in list(scene["surfaces"]):
                x, y, r, b = surface["box"]
                scene["surfaces"].append(dict(id=surface["id"] + 100, box=[x + shift, y, r + shift, b]))
            for group in list(scene["groups"]):
                scene["groups"].append(_pieces([[x + shift, y, r + shift, b] for x, y, r, b in group["members"]]))
            gap = scene["gaps"][0]
            scene["gaps"].append(dict(
                gap, left_id=114, right_id=105, start=[gap["start"][0] + shift, 230], end=[gap["end"][0] + shift, 180]
            ))
    elif fault == "reset":
        after["reset"] = "time_gap"
    elif fault == "skipped":
        new["seq"] += 1
    elif fault == "epoch":
        new["epoch"] += 1
    elif fault == "source":
        new["stream"] = "two"
    elif fault == "late":
        new["ms"] = 800
    assert c.observe(None, state, geometry=before) is None
    assert c.observe(None, new, geometry=after) is None


@pytest.mark.parametrize("direction", [1, -1])
def test_different_samples_must_bound_the_error_at_every_vertex(direction):
    line = [[10, 80], [110, 80]][::direction]
    bent = [[10, 80], [45, 52], [110, 80]][::direction]
    more_samples = [[10, 80], [30, 64], [45, 52], [110, 80]][::direction]
    assert same_route(bent, more_samples, 100)
    assert not same_route(bent, line, 100)
    assert not same_route(line, bent, 100)
