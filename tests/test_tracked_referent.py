"""The product observer binds a relation. It has no input or model transport."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from freefall.perception import referent


def plan_for(entity, marker):
    return dict(
        entity=entity,
        marker=marker,
        relation=f"Remember which {entity} conceals a {marker}",
        selection=f"Pick the {entity} after the signal",
    )


@pytest.mark.parametrize("entity,marker", [("parcel", "seal"), ("panel", "badge"), ("violet tile", "glyph")])
def test_instruction_completion_is_injected_and_rechecked(entity, marker):
    plan = plan_for(entity, marker)
    text = f"{plan['relation']}. Track it. {plan['selection']}."
    complete = Mock(return_value=plan)
    assert referent.extract_referent(text, complete) == plan
    context, schema, prompt = complete.call_args.args
    assert context["instructions"] == text
    assert context["selection_clauses"] == [plan["selection"]]
    assert context["relation_clauses"] == [plan["relation"]]
    assert schema["properties"]["relation"]["enum"] == [plan["relation"], ""]
    assert schema["additionalProperties"] is False and entity not in prompt
    for result in (dict(plan, marker="unmentioned"), dict(plan, x=17), "not decoded", None):
        assert referent.extract_referent(text, Mock(return_value=result)) is None
    complete.reset_mock()
    for negative in (text.replace("Pick", "Never pick"), text.replace("Pick", "Pick only if not"), "Pick it."):
        assert referent.extract_referent(negative, complete) is None
    complete.assert_not_called()


def test_no_implicit_approval_when_selector_requests_review():
    answer = SimpleNamespace(choice="select", route="local", confidence=0.97, needs_review=True, latency_ms=8.1)
    decider = Mock()
    decider.choose.return_value = answer
    plan = plan_for("parcel", "seal")
    result = referent.select(decider, plan, "Pick the parcel")
    prompt, menu = decider.choose.call_args.args
    assert set(menu) == {"select", "wait"}
    assert all(part in prompt for part in (plan["relation"], plan["selection"], "Pick the parcel"))
    assert result["review"] is True and result["selection"] == "select"
    assert not {"op", "x", "y", "box"} & result.keys()


@pytest.mark.parametrize(
    "text,relation,selection",
    [
        (
            "Never track the panel. A panel conceals a badge. Pick the panel.",
            "A panel conceals a badge",
            "Pick the panel",
        ),
        ("{rel}. Track it. Pick the badge beside the panel.", "{rel}", "Pick the badge beside the panel"),
        ("{rel}. Track it. Pick the panel only if green.", "{rel}", "Pick the panel"),
        ("{rel}. Track it. Pick the panel only if green.", "{rel}", "Pick the panel only if green"),
        ("Pick the panel. {rel}. Track it.", "{rel}", "Pick the panel"),
        ("{rel}. Track it. Pick the panel. Never click the panel.", "{rel}", "Pick the panel"),
        ("{rel}. Track it. Pick the panel by the other panel.", "{rel}", "Pick the panel"),
        ("{rel}. Track it. Pick the panel.", "which panel conceals", "Pick the panel"),
    ],
)
def test_incomplete_or_conflicting_instructions_cannot_start(text, relation, selection):
    plan = plan_for("panel", "badge")
    rel = plan["relation"]
    result = dict(plan, relation=relation.format(rel=rel), selection=selection)
    assert referent.extract_referent(text.format(rel=rel), Mock(return_value=result)) is None


@pytest.mark.parametrize("message", ["Choose a badge beside the panel", "Select the panel if green"])
def test_cue_must_request_the_same_object_without_unverified_conditions(message):
    row = dict(text=message, evidence={"text": {"ms": 80}})
    assert referent.cue({"objects": [row], "ms": 100}, "panel") is None


@pytest.mark.parametrize(
    "status,age", [("ambiguous", 0), ("lost", 0), ("reappeared", 0), ("tracked", 1601), ("tracked", -1)]
)
def test_stale_or_unresolved_cues_are_unknown(status, age):
    row = dict(status=status, text="Choose the parcel", evidence={"text": {"ms": 2000 - age}})
    assert referent.cue({"objects": [row], "ms": 2000}, "parcel") is None


@pytest.mark.parametrize("vertical,selected", [(False, 0), (True, 1), (False, 2)])
def test_visible_relation_requires_continuity_and_is_single_use(vertical, selected):
    cv = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from freefall.perception.regions_fast import discover
    from freefall.perception.semantic import SemanticStream

    points = [(95, 190), (210, 190), (325, 190)]
    if vertical:
        points = [(y, x) for x, y in points]
    stream = SemanticStream("surface", max_gap_ms=250, detector=discover)
    plan = plan_for("panel", "badge")
    ref = referent.Reference(plan, lambda **kw: None)

    def sample(seq, lift=0, show=False):
        image = np.zeros((420, 420, 3), dtype=np.uint8)
        cv.circle(image, points[selected], 9, (222, 176, 77), -1)
        for i, (x, y) in enumerate(points):
            if i == selected:
                x, y = (x + lift, y) if vertical else (x, y - lift)
            cv.rectangle(image, (x - 26, y - 22), (x + 26, y + 22), (165, 79, 215), -1)
        state = stream.feed(image, seq * 50, seq=seq)
        if show:
            state["objects"].append(dict(text="Pick the panel", evidence={"text": {"ms": state["ms"]}}))
        return ref.observe(image, state)

    for seq, lift in enumerate([0, 0, 17, 32, 53, 53, 53, 32, 17, 0, 0, 0, 0, 0, 0]):
        assert sample(seq, lift) is None
    found = sample(15, show=True)
    assert found and found["confidence"] >= 0.65
    x, y, r, b = found["box"]
    assert ((x + r) / 2, (y + b) / 2) == pytest.approx(points[selected], abs=3)
    assert x <= points[selected][0] - 18 and ref.plan == plan
    ref.consumed = found["token"]
    assert sample(16, show=True) is None
    assert sample(18, show=True) is None
    assert not ref.armed
