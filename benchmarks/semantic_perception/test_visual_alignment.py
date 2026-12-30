import pytest

if __package__:
    from . import visual_alignment as aim
else:
    import visual_alignment as aim


def test_quote_required():
    text = "Drag in the north or rear panel. Aim just ahead of the cursor. Look at the reticle."
    p = aim.extract(text)
    assert p["lead"] and p["views"] == ["north panel", "rear panel"]
    assert not aim.extract("Do not " + text)
    assert not aim.extract("Aim ahead of the cursor. Watch the reticle.")
    assert not aim.extract("Drag inside the center panel. Aim ahead of the cursor.")
    assert not aim.extract("Drag in the game panel. Never point at the reticle.")


def test_no_positional_fallback():
    plan = dict(views=["Rear panel"])
    view = dict(title="Rear panel / drag", labels=[])
    assert aim.select_view(dict(views=[view], ambiguous=False), plan) == view
    assert not aim.select_view(dict(views=[view, view], ambiguous=False), plan)
    assert not aim.select_view(dict(views=[view], ambiguous=True), plan)
    assert not aim.select_view(dict(views=[dict(title="Rear display", labels=[])], ambiguous=False), plan)


def test_next_drag_requires_actual_reticle_response_and_no_rival_motion():
    records = []
    a = aim.Alignment({}, dict(selection="align", review=False), lambda **e: records.append(e))
    data = dict(
        token=(2, 8),
        points=[[88, 71], [130, 71]],
        area=[115, 61, 135, 81],
        velocity=[30, 0],
        ms=400,
        view=(20, 20, 320, 240),
    )
    a.receipt(data)

    def repeat(origin, target, ms=800):
        return a.ready(dict(data, token=(2, 9), points=[origin, target], ms=ms))

    assert not repeat([88, 71], [144, 71])
    assert not repeat([87, 56], [144, 71])
    assert not repeat([98, 71], [42, 71])
    assert repeat([98, 71], [144, 71])
    assert not repeat([98, 71], [42, 71])
    assert not repeat([88, 71], [144, 71], ms=1400)
    assert not a.ready(dict(data, token=(3, 9), points=[[105, 71], [144, 71]], ms=800))


@pytest.mark.parametrize("velocity", [[55.0, 0.0], [-28.0, 0.0], [0.0, 34.0], [0.0, -33.0]])
def test_bounded_lead_and_competition(velocity):
    region = dict(box=[50, 30, 230, 180])
    anchor = dict(box=[81, 64, 95, 78], center=[88, 71], confidence=0.93)
    moving = dict(velocity=velocity, box=[125, 104, 145, 124], center=[135, 114], samples=4, id=8, confidence=0.8)

    def get(anchors, tracks, delay=60):
        return aim.displacement(region, anchors, tracks, True, delay)

    p = get([anchor], [moving])
    assert p["points"][0] == anchor["center"]
    assert sum((a - b) * v for a, b, v in zip(p["points"][1], moving["center"], velocity)) > 0
    assert not get([anchor, anchor], [moving])
    assert not get([anchor], [moving, moving])
    assert not get([anchor], [dict(moving, samples=2)])
    assert not get([anchor], [moving], 180)
    assert not get([anchor], [dict(moving, center=[15, 17])])
    assert not get([anchor], [dict(moving, velocity=[0, 0])])
    assert not get([anchor], [dict(moving, velocity=[1500, 0])])
