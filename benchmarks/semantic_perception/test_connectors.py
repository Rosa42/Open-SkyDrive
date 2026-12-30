from unittest.mock import Mock
from types import SimpleNamespace

if __package__:
    from .connectors import Paths, parse, paths, select
else:
    from connectors import Paths, parse, paths, select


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
        assert 178 < curve[6][1] < 200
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
