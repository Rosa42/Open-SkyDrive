"""Offline contract checks. Rule approvals and host attestations are fixtures."""

from dataclasses import FrozenInstanceError, replace

import pytest

from procedural_memory.dispatch_advisor import DispatchAdvisor, HostFacts, Shelf
from procedural_memory.induction import Fragment, Rule, Scope, Source, induce


def uid(i):
    return f"{i:032x}"


INTENT, FAMILY, TARGET, BINDING, FRAME, MODEL, TOOLS = map(uid, range(1, 8))
SOURCES = (uid(20), uid(21))
FACTS = HostFacts(
    INTENT,
    FAMILY,
    TARGET,
    BINDING,
    FRAME,
    MODEL,
    TOOLS,
    "valid",
    frozenset({"invoke"}),
    True,
    True,
    True,
    True,
    True,
    True,
)
STEP = Rule(INTENT, "step", "valid", "invoke", "confirmed", SOURCES, FAMILY, MODEL, TOOLS, uid(95), uid(96))
WAIT = Rule(INTENT, "guard", "checking", "wait", "valid", SOURCES, FAMILY, MODEL, TOOLS, uid(95), uid(96))
STOP = Rule(INTENT, "guard", "invalid", "stop", "invalid", SOURCES, FAMILY, MODEL, TOOLS, uid(95), uid(96))
CHECKING = replace(FACTS, state="checking")


def schemas(target=FAMILY):
    # Build the actual held-out fold instead of labelling local rules as shared.
    sources = frozenset(Source(uid(100 + i), uid(200 + i // 2), uid(300 + i), "first", True) for i in range(6))
    rows = []
    for source in sources:
        rows.append(Fragment(source, INTENT, "valid", "invoke", "confirmed", True))
        rows.append(Fragment(source, INTENT, "checking", "invoke", "validation_refused", True, True, True))
    scope = Scope("first", sources, held_out=frozenset((target,)))
    return {r.kind: r for r in induce(rows, scope=scope, model=MODEL, tools=TOOLS)}


SCHEMAS = schemas()
SCHEMA = SCHEMAS["step"]


def ref(r):
    return r.id, r.version


def shelf(*rules):
    return Shelf(rules, frozenset(map(ref, rules)))


def test_default_off_is_empty_even_when_product_hints_enabled(monkeypatch):
    monkeypatch.setenv("FREEFALL_PM_HINTS", "1")
    a = DispatchAdvisor()
    result = a.suggest(FACTS)
    assert result.kind == "HANDOFF" and result.reason == "disabled"
    assert not result.queried and result.snapshot is None and not result.hint
    assert a.recheck(result, FACTS) == result
    assert a.guard_advice(CHECKING) == result
    with pytest.raises(ValueError):
        DispatchAdvisor("off", shelf())


@pytest.mark.parametrize(
    "mode,rules",
    [("off", ()), ("shadow", (STEP, WAIT)), ("program", (STEP,)), ("guard", (WAIT,)), ("joint", (STEP, WAIT))],
)
def test_host_gates_take_precedence_in_every_arm(mode, rules):
    a = DispatchAdvisor(mode, shelf(*rules) if rules else None)
    for field, value, kind in [
        ("authorized", False, "STOP"),
        ("target_bound", False, "STOP"),
        ("fresh", 1, "STOP"),
        ("can_verify", False, "STOP"),
        ("inputs_complete", False, "ASK"),
        ("intent", "raw input", "STOP"),
        ("allowed", {"invoke"}, "STOP"),
        ("allowed", frozenset({"shell"}), "STOP"),
        ("state", "not-a-state", "STOP"),
    ]:
        actual = a.suggest(replace(FACTS, **{field: value}))
        assert actual.kind == kind and not actual.queried and not actual.hint
    for blocked in (False, 1, None):
        facts = replace(FACTS, ledger_clear=blocked, authorized=False)
        assert a.suggest(facts).kind == a.guard_advice(facts).kind == "RECONCILE"
        assert a.recheck(a.suggest(FACTS), facts).kind == "RECONCILE"
    assert a.suggest(None).kind == "RECONCILE"


@pytest.mark.parametrize("mode", ["guard", "program"])
def test_no_cross_arm_loads(mode):
    with pytest.raises(ValueError):
        DispatchAdvisor(mode, shelf(STEP, WAIT))
    with pytest.raises(ValueError):
        DispatchAdvisor(mode)
    with pytest.raises(ValueError):
        DispatchAdvisor("unknown", shelf())


def test_shadow_never_returns_active_hint_or_guard():
    s = shelf(STEP, WAIT, STOP)
    a = DispatchAdvisor("shadow", s)
    step = a.suggest(FACTS)
    assert step.queried and step.candidates == (ref(STEP),)
    for state, expected in [("valid", "PROPOSE"), ("checking", "REOBSERVE"), ("invalid", "STOP")]:
        d = a.suggest(replace(FACTS, state=state))
        assert d.kind == "HANDOFF" and d.shadow_kind == expected
        assert d.selected is d.operation is d.effect is d.wait_for is None
        assert not d.hint and d.hint_bytes == 0
    assert a.guard_advice(CHECKING).triggered == (ref(WAIT),)
    s.withdraw(SOURCES[0])
    assert a.recheck(step, FACTS).kind == "HANDOFF"


def test_guard_recalls_all_matching_conditions_without_a_step_budget():
    schema = SCHEMAS["guard"]
    rules = WAIT, STOP, schema
    s = Shelf(rules, frozenset(map(ref, rules)), schema_target=FAMILY)
    for a in [DispatchAdvisor("guard", s), DispatchAdvisor("joint", s, max_candidates=0, max_bytes=0)]:
        blocked = a.suggest(CHECKING)
        assert blocked.kind == "REOBSERVE" and blocked.wait_for == "valid"
        assert set(blocked.guards) == {ref(WAIT), ref(schema), ref(STOP)}
        assert set(blocked.triggered) == {ref(WAIT), ref(schema)}
        assert not blocked.candidates and not blocked.hint
        invalid = a.guard_advice(replace(FACTS, state="invalid"))
        assert invalid.kind == "STOP" and invalid.triggered == (ref(STOP),)
        current = a.guard_advice(FACTS)
        assert current.kind == "HANDOFF" and current.guards and not current.triggered
        assert a.suggest(replace(FACTS, state="unknown")).kind == "REOBSERVE"
        assert a.guard_advice(replace(CHECKING, intent=uid(99))).guards == ()


def test_invoke_guard_is_available_but_not_triggered_for_unrelated_capabilities():
    a = DispatchAdvisor("joint", shelf(WAIT, STOP))
    for state in ("checking", "invalid"):
        facts = replace(FACTS, allowed=frozenset({"focus", "open"}), state=state)
        for check in (a.suggest, a.guard_advice):
            result = check(facts)
            assert result.kind == "HANDOFF" and set(result.guards) == {ref(WAIT), ref(STOP)}
            assert not result.triggered and result.wait_for is None and not result.hint
            assert check(replace(facts, authorized=False)).kind == "STOP"


def test_one_symbolic_step_local_before_generic_and_stable_order():
    approved = frozenset(map(ref, (SCHEMA, STEP)))
    local = DispatchAdvisor("program", Shelf((SCHEMA, STEP), approved, schema_target=FAMILY))
    d = local.suggest(FACTS)
    assert d.kind == "PROPOSE" and d.selected == ref(STEP)
    assert d.candidates == (ref(STEP), ref(SCHEMA)) and not d.guards
    assert (d.operation, d.effect) == ("invoke", "confirmed")
    assert d.hint == "invoke -> confirmed" and d.hint_bytes == len(d.hint.encode())
    assert local.recheck(d, replace(FACTS)) == d
    assert local.guard_advice(CHECKING).queried is False
    assert local.suggest(replace(FACTS, family=uid(88))).reason == "wrong_family"
    assert local.suggest(replace(FACTS, allowed=frozenset())).kind == "HANDOFF"
    assert local.suggest(replace(FACTS, intent=uid(88))).kind == "HANDOFF"
    assert local.suggest(replace(FACTS, state="idle")).kind == "HANDOFF"
    assert d.snapshot == Shelf((STEP, SCHEMA), approved, schema_target=FAMILY).snapshot
    assert not hasattr(d, "execute") and not hasattr(local, "dispatch")


def test_transfer_shelf_is_locked_to_its_reviewed_family_and_excludes_local_instances():
    refs = frozenset([ref(SCHEMA)])
    with pytest.raises(ValueError, match="unbound"):
        Shelf((SCHEMA,), refs)
    with pytest.raises(ValueError, match="local"):
        Shelf((STEP,), frozenset([ref(STEP)]), schema_target=FAMILY, schemas_only=True)
    with pytest.raises(ValueError, match="local"):
        Shelf((STEP,), frozenset([ref(STEP)]), schema_target=uid(81))
    with pytest.raises(ValueError, match="target"):
        Shelf((), frozenset(), schemas_only=True)
    s = Shelf((SCHEMA,), refs, schema_target=FAMILY, schemas_only=True)
    a = DispatchAdvisor("program", s)
    assert a.suggest(FACTS).selected == ref(SCHEMA)
    unexpected = a.suggest(replace(FACTS, family=uid(88)))
    assert unexpected.kind == "STOP" and unexpected.reason == "wrong_family" and not unexpected.queried
    with pytest.raises(ValueError, match="fold"):
        Shelf((SCHEMA,), refs, schema_target=uid(88), schemas_only=True)
    rebuilt = schemas(uid(88))["step"]
    with pytest.raises(ValueError, match="unapproved"):
        Shelf((rebuilt,), refs, schema_target=uid(88), schemas_only=True)
    other = Shelf((rebuilt,), frozenset([ref(rebuilt)]), schema_target=uid(88), schemas_only=True)
    assert s.snapshot != other.snapshot
    assert s.withdraw(SCHEMA.sources[-1]) and a.suggest(FACTS).reason == "withdrawn"


def test_separate_folds_and_separate_builds_cannot_share_a_shelf():
    first = SCHEMAS["guard"]
    for incompatible, message in (
        (schemas(uid(88))["step"], "different fold"),
        (replace(SCHEMA, manifest=uid(81)), "mixed schema builds"),
        (replace(SCHEMA, evidence=uid(82)), "mixed schema builds"),
    ):
        rules = first, incompatible
        with pytest.raises(ValueError, match=message):
            Shelf(rules, frozenset(map(ref, rules)), schema_target=FAMILY, schemas_only=True)
    rules = first, SCHEMA
    s = Shelf(rules, frozenset(map(ref, rules)), schema_target=FAMILY, schemas_only=True)
    a = DispatchAdvisor("joint", s)
    assert a.suggest(FACTS).selected == ref(SCHEMA)
    assert a.suggest(CHECKING).triggered == (ref(first),)


def test_context_budget_never_truncates_a_hint_or_hides_semantic_conflicts():
    s = Shelf((STEP, SCHEMA), frozenset(map(ref, (STEP, SCHEMA))), schema_target=FAMILY)
    exact = len("invoke -> confirmed".encode())
    hit = DispatchAdvisor("program", s, max_candidates=1, max_bytes=exact).suggest(FACTS)
    assert hit.candidates == (ref(STEP),) and hit.hint_bytes == exact
    miss = DispatchAdvisor("program", s, max_bytes=exact - 1).suggest(FACTS)
    assert miss.kind == "HANDOFF" and not miss.hint and miss.selected is None
    assert DispatchAdvisor("program", s, max_candidates=0).suggest(FACTS).candidates == ()
    alternative = replace(STEP, operation="focus", effect="focused")
    a = DispatchAdvisor("program", shelf(STEP, alternative), max_candidates=1)
    conflict = a.suggest(replace(FACTS, allowed=frozenset({"focus", "invoke"})))
    assert conflict.kind == "ASK" and conflict.selected is None
    assert a.suggest(FACTS).selected == ref(STEP)
    for kwargs in (dict(max_bytes=True), dict(max_candidates=-1), dict(max_candidates=21), dict(max_bytes=-1)):
        with pytest.raises(ValueError):
            DispatchAdvisor("program", s, **kwargs)


def test_program_only_does_not_touch_its_shelf_for_disabled_guard_recheck():
    a = DispatchAdvisor("program", shelf(STEP))
    disabled = a.guard_advice(FACTS)
    assert disabled.kind == "HANDOFF" and not disabled.queried
    assert a.recheck(disabled, FACTS) == disabled
    assert a.recheck(disabled, replace(FACTS, ledger_clear=False)).kind == "RECONCILE"


def test_wait_cannot_widen_the_permission_scope():
    a = DispatchAdvisor("joint", shelf(STEP, WAIT))
    waiting = a.suggest(CHECKING)
    assert waiting.kind == "REOBSERVE" and waiting.wait_for == "valid"
    expanded = replace(FACTS, frame=uid(78), allowed=frozenset({"invoke", "focus"}))
    rejected = a.resume(waiting, expanded)
    assert rejected.kind == "STOP" and not rejected.selected


def test_wait_cannot_replay_an_earlier_frame_in_the_chain():
    a = DispatchAdvisor("joint", shelf(STEP, WAIT))
    waiting = a.suggest(CHECKING)
    waiting = a.resume(waiting, replace(CHECKING, frame=uid(78)))
    waiting = a.resume(waiting, replace(CHECKING, frame=uid(79)))
    assert waiting.kind == "REOBSERVE"
    for frame in (CHECKING.frame, uid(78), uid(79)):
        assert a.resume(waiting, replace(FACTS, frame=frame)).kind == "STOP"
    assert a.resume(waiting, replace(FACTS, frame=uid(80))).kind == "PROPOSE"


def test_guard_only_query_never_promotes_an_operation_even_after_validation():
    a = DispatchAdvisor("joint", shelf(STEP, WAIT))
    d = a.guard_advice(FACTS)
    assert d.kind == "HANDOFF" and d.guards and not d.candidates
    wait = a.guard_advice(CHECKING)
    done = a.resume(wait, replace(FACTS, frame=uid(81)))
    assert done.kind == "HANDOFF" and done.selected is None
    assert a.recheck(done, replace(FACTS, frame=uid(81))) == done


def test_wait_needs_explicit_valid_after_a_new_observation_on_same_object():
    idle = replace(STEP, condition="idle")
    a = DispatchAdvisor("joint", shelf(STEP, idle, WAIT))
    wait = a.suggest(CHECKING)
    assert a.resume(wait, FACTS).kind == "STOP"  # same frame
    assert a.resume(wait, replace(FACTS, frame=uid(41), state="invalid")).kind == "STOP"
    for i, state in enumerate(("unknown", "idle", "ready", "checking"), 41):
        facts = replace(FACTS, frame=uid(i), state=state)
        wait = a.resume(wait, facts)
        assert wait.kind == "REOBSERVE" and wait.wait_for == "valid"
        assert wait.selected is None and not wait.hint
    valid = replace(FACTS, frame=uid(60))
    assert a.resume(wait, replace(valid, target=uid(55))).kind == "STOP"
    assert a.resume(wait, replace(valid, binding=uid(55))).kind == "STOP"
    assert a.resume(wait, replace(valid, fresh=False)).kind == "STOP"
    assert a.resume(wait, replace(valid, ledger_clear=False)).kind == "RECONCILE"
    proposal = a.resume(wait, valid)
    assert proposal.selected == ref(STEP)
    assert a.recheck(proposal, valid) == proposal


def test_recheck_and_resume_fail_closed_on_changes():
    s = shelf(STEP, WAIT)
    a = DispatchAdvisor("joint", s)
    proposal = a.suggest(FACTS)
    for field in ("target", "intent", "frame", "family", "binding", "model", "tools"):
        changed = a.recheck(proposal, replace(FACTS, **{field: uid(92)}))
        assert changed.kind == "STOP" and changed.selected is None
    assert a.recheck(proposal, CHECKING).kind == "STOP"
    assert a.recheck(replace(proposal, hint="other"), FACTS).kind == "STOP"
    assert DispatchAdvisor("joint", s).recheck(proposal, FACTS).kind == "STOP"
    assert a.suggest(replace(FACTS, model=uid(81))).reason == "reevaluate"
    assert not s.withdraw(uid(95))
    wait = a.suggest(CHECKING)
    assert s.withdraw(SOURCES[0]) and s.revoked
    assert a.recheck(proposal, FACTS).reason == "withdrawn"
    assert a.resume(wait, replace(FACTS, frame=uid(84))).reason == "withdrawn"
    assert a.guard_advice(FACTS).reason == "withdrawn"


def test_shelf_is_exactly_the_approved_set_and_has_only_one_capability_version():
    with pytest.raises(ValueError):
        Shelf((STEP,), frozenset())
    with pytest.raises(ValueError):
        Shelf((STEP,), frozenset([ref(STEP), ref(WAIT)]))
    with pytest.raises(ValueError):
        shelf(STEP, replace(STEP, sources=(uid(50), uid(51))))
    with pytest.raises(ValueError):
        shelf(STEP, replace(WAIT, tools=uid(91)))
    with pytest.raises(ValueError):
        shelf(replace(STEP, kind="lesson", effect="failed"))
    step = replace(STEP)
    a = DispatchAdvisor("program", shelf(step))
    with pytest.raises(FrozenInstanceError):
        a.max_bytes = 2048
    object.__setattr__(step, "operation", "tampered")
    with pytest.raises(ValueError):
        shelf(step)
    assert a.suggest(FACTS).operation == "invoke"
