"""Permission checks on synthetic instructions and observed facts only."""

from copy import deepcopy
import json

import pytest

if __package__:
    from . import axis_control as axis
else:
    import axis_control as axis


GUIDE = (
    "Hold J to descend. Tap K to rise. Press U when the status ring becomes striped. "
    "Lower above the receiving area and tap U to release."
)


def facts(**changes):
    supplied = dict(
        fresh=True,
        controllable=True,
        aligned=True,
        within_bounds=True,
        holding=False,
        lowered=True,
        indicator=dict(name="Status ring", value="striped", changed=True),
        destination=dict(name="receiving area", verified=True),
    )
    return dict(supplied, **changes)


def test_quoted_scope_and_opaque_keys_are_json_serializable():
    guide = "1. Watch the display.\n2. " + GUIDE + "\n3. Keep the window open."
    plan = json.loads(json.dumps(axis.extract(guide)))
    assert plan["lower"]["key"] == "J" and plan["lower"]["mode"] == "hold"
    assert plan["raise"]["key"] == "K" and plan["raise"]["mode"] == "press"
    assert plan["acquire"]["key"] == plan["release"]["key"] == "U"
    assert plan["acquire"]["indicator"] == "status ring"
    assert plan["acquire"]["required"] == "striped"
    assert plan["release"]["destination"] == "receiving area"
    for op in ("lower", "raise", "acquire", "release"):
        assert plan[op]["quote"] in guide
    assert axis.permitted(plan, "lower", facts(lowered=False))
    assert axis.permitted(plan, "raise", facts(holding=True))
    assert axis.permitted(plan, "acquire", facts())
    assert axis.permitted(plan, "release", facts(holding=True))


def test_bare_binding_cannot_authorize_a_press_or_hold():
    guide = (
        "Press and hold Alt to lower. V lifts. Press Tab when the pointer turns bright. "
        "Lower over the tray and press Tab to release."
    )
    plan = axis.extract(guide)
    assert plan["lower"]["mode"] == "hold" and plan["lower"]["key"] == "Alt"
    assert plan["raise"]["mode"] == "unknown" and plan["raise"]["key"] == "V"
    assert not axis.permitted(plan, "raise", facts())
    assert axis.permitted(plan, "acquire", facts(indicator=dict(name="pointer", value="Bright", changed=True)))
    assert axis.permitted(plan, "release", facts(holding=True, destination=dict(name="tray", verified=True)))
    plan["raise"]["mode"] = "press"
    assert not axis.permitted(plan, "raise", facts())


def test_static_indicator_is_distinct_from_a_transition_and_keys_may_differ_when_explicit():
    guide = (
        "Press N to lower. Hold M to raise. When the beacon is solid, press F4 to pick up. "
        "Press F8 to release when lowered over the destination."
    )
    plan = axis.extract(guide)
    assert plan["lower"]["mode"] == "press" and plan["raise"]["mode"] == "hold"
    assert axis.permitted(plan, "acquire", facts(indicator=dict(name="beacon", value="solid")))
    assert not axis.permitted(plan, "release", facts(holding=True))


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "Press a key to move.",
        GUIDE.replace("Hold J", "Never hold J"),
        GUIDE.replace("Hold J", "If ready, hold J"),
        GUIDE.replace("Hold J", "Hold a key"),
        GUIDE.replace("Hold J", "Hold the key"),
        GUIDE.replace("Hold J", "Hold anything"),
        GUIDE.replace("Tap K", "Tap J"),
        GUIDE.replace("Tap K", "Tap K or H"),
        GUIDE.replace("Tap K to rise.", ""),
        GUIDE.replace("Press U", "Do not press U"),
        GUIDE.replace("Press U", "Hold U"),
        GUIDE.replace("Press U", "Press X"),
        GUIDE.replace("striped", "striped or dotted"),
        GUIDE.replace("striped", "striped and stationary"),
        GUIDE.replace("striped", "not striped"),
        GUIDE.replace("striped", "striped unless late"),
        GUIDE.replace("striped.", "striped?"),
        GUIDE.replace("the receiving area", "anywhere"),
        GUIDE.replace("the receiving area", "the receiving area or shelf"),
        GUIDE.replace("Lower above", "Fly above"),
        GUIDE.replace("to release", "to change state"),
        GUIDE + " Never press U.",
        GUIDE + " Use J to rotate.",
        GUIDE + " Use j to rotate.",
        GUIDE + " Press U after the tone.",
        GUIDE + " Do not use any of those controls.",
        GUIDE + " Only hold J while the door is open.",
        GUIDE + " Hold P to rise.",
    ],
)
def test_conflicts_negatives_and_partial_protocols_never_authorize(text):
    assert axis.extract(text) is None
    assert not axis.permitted(axis.extract(text), "lower", facts())


@pytest.mark.parametrize(
    "change",
    [
        dict(fresh=False),
        dict(fresh=1),
        dict(holding=True),
        dict(holding=0),
        dict(controllable=False),
        dict(aligned=False),
        dict(lowered=None),
        dict(indicator=None),
        dict(indicator=dict(name="status ring", value="striped")),
        dict(indicator=dict(name="status ring", value="striped", changed=False)),
        dict(indicator=dict(name="status ring", value="not striped", changed=True)),
        dict(indicator=dict(name="ring", value="striped", changed=True)),
        dict(indicator=dict(name="status ring", value="striped", changed=True, ambiguous=True)),
        dict(ambiguous=True),
        dict(interrupted=True),
    ],
)
def test_acquire_requires_a_current_unique_positive_transition(change):
    assert not axis.permitted(axis.extract(GUIDE), "acquire", facts(**change))


def test_holding_needs_a_verified_destination_before_descent_or_release():
    plan = axis.extract(GUIDE)
    for op in ("lower", "release"):
        required = op == "release"
        assert axis.permitted(plan, op, facts(holding=True, lowered=required))
        for bad in [None, {}, dict(name="different", verified=True), dict(name="receiving area", verified=False)]:
            assert not axis.permitted(plan, op, facts(holding=True, lowered=required, destination=bad))
        assert not axis.permitted(plan, op, facts(holding=True, lowered=required, aligned=False))
    assert not axis.permitted(plan, "lower", facts(lowered=False, within_bounds=False))
    assert not axis.permitted(plan, "raise", facts(within_bounds=False))
    assert not axis.permitted(plan, "release", facts())
    assert not axis.permitted(plan, "release", facts(holding=True, lowered=False))
    assert not axis.permitted(plan, "lower", facts(lowered=True))


def test_external_restrictions_require_explicit_clearance_for_every_quote():
    guide = (
        GUIDE
        + " On “Change”, wait for new instructions. Only this entry changes. When several appear, wait for a pulse."
    )
    plan = axis.extract(guide)
    assert len(plan["guards"]) == 3 and all(q in guide for q in plan["guards"])
    evidence = facts()
    assert not axis.permitted(plan, "acquire", evidence)
    evidence["clearances"] = {q: True for q in plan["guards"]}
    old = deepcopy(evidence)
    assert axis.permitted(plan, "acquire", evidence) and evidence == old
    evidence["clearances"][plan["guards"][-1]] = None
    assert not axis.permitted(plan, "acquire", evidence)


def test_article_in_an_unrelated_clause_is_not_a_second_binding():
    plan = axis.extract("Choose a direction. " + GUIDE.replace("Hold J", "hold A"))
    assert plan["lower"]["key"] == "A"
    assert axis.permitted(plan, "lower", facts(lowered=False))


def test_no_permission_on_incomplete_or_tampered_input():
    plan = axis.extract(GUIDE)
    for operation in ("raise", "lower", "acquire", "release", "move", None):
        assert not axis.permitted(plan, operation, {})
        assert not axis.permitted(None, operation, facts())
    plan["acquire"]["key"] = "X"
    assert not axis.permitted(plan, "acquire", facts())
