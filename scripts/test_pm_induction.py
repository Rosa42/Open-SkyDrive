"""Offline behavioral checks for selective reduction. No real task IDs or scores."""

from dataclasses import replace
from math import inf, nan

import pytest

from procedural_memory.induction import Attempt, Fragment, Pair, Rule, Scope, Source, assess, classify, induce


def key(i):
    return f"{i:032x}"


MODEL, TOOLS, INTENT, TARGET = map(key, (501, 502, 503, 504))


def example(i, family=1, *, template=None, stage="demo", transfer_ok=True):
    src = Source(key(i + 100), key(family), key(template if template is not None else 200 + i), stage, transfer_ok)
    return Fragment(src, INTENT, "checking", "invoke", "validation_refused", True, True, True)


def reduce(rows, *, stage="demo", transfer=False, **changes):
    manifest = Scope(stage, frozenset(r.source for r in rows), frozenset((TARGET,)) if transfer else frozenset())
    return induce(rows, scope=replace(manifest, **changes), model=MODEL, tools=TOOLS)


def attempts(*rewards):
    return [Attempt(i, v, False, True, True) for i, v in enumerate(rewards, 1)]


def test_screening_uses_three_complete_independent_resets():
    full = attempts(1, 1, 1)
    assert classify(full) == "stable"
    assert classify([*full[:2], replace(full[2], low_cost=False)]) == "costly"
    assert classify([*full[:2], replace(full[2], corrected=True)]) == "mixed"
    assert classify(attempts(0.8, 1, 0)) == "mixed"
    assert classify(attempts(0, 0.1, 0)) == "failed"
    for incomplete in (full[:2], [*full[:2], full[0]], full * 2):
        assert classify(incomplete) == "insufficient"


@pytest.mark.parametrize(
    "change",
    [
        dict(verified=False),
        dict(verified=1),
        dict(corrected=None),
        dict(low_cost=None),
        dict(repeat=True),
        dict(reward=None),
        dict(reward=True),
        dict(reward=nan),
        dict(reward=1.1),
    ],
)
def test_invalid_attempt_never_becomes_a_model_failure(change):
    rows = attempts(0, 0, 0)
    assert classify([replace(rows[0], **change), *rows[1:]]) == "insufficient"


def test_local_rules_are_symbolic_and_require_independent_evidence():
    a, b = example(1), example(2)
    assert not reduce([a] * 12)
    assert not reduce([a, example(2, template=201)])
    (guard,) = reduce([a, b])
    assert guard.kind == "guard" and (guard.operation, guard.effect) == ("wait", "valid")
    assert guard.sources == tuple(sorted((a.source.origin, b.source.origin)))
    assert reduce([b, a]) == (guard,)
    assert reduce([b, a, b]) == (guard,)
    guard.check()
    (stop,) = reduce([replace(r, condition="invalid", after_valid=False) for r in (a, b)])
    assert (stop.kind, stop.operation, stop.effect) == ("guard", "stop", "invalid")
    for op, effect in (("open", "opened"), ("focus", "focused"), ("invoke", "confirmed")):
        (step,) = reduce([Fragment(r.source, INTENT, "valid", op, effect, True) for r in (a, b)])
        assert step.kind == "step" and step.operation == op and step.effect == effect


def test_success_after_edit_is_not_a_wait_guard():
    rows = [example(1), example(2)]
    for change in (dict(unchanged=False), dict(after_valid=False), dict(outcome="failed", after_valid=False)):
        (lesson,) = reduce([replace(r, **change) for r in rows])
        assert lesson.kind == "lesson" and lesson.effect == "failed"
    for change in (dict(verified=False), dict(outcome="unknown", after_valid=False)):
        assert not reduce([rows[0], replace(rows[1], **change)])
    assert not reduce([*rows, replace(example(3), outcome="confirmed", after_valid=False)])


def test_release_binding_and_closed_vocabulary():
    row = example(1)
    (original,) = reduce([row, example(2)])
    (updated,) = reduce([row, example(2), example(3)])
    assert updated.id == original.id and updated.version != original.version
    assert replace(original, tools=key(555)).version != original.version
    for change in (
        dict(effect="confirmed"),
        dict(intent="username"),
        dict(operation="exec"),
        dict(sources=original.sources[::-1]),
        dict(sources=original.sources * 2),
        dict(condition="ready"),
        dict(family=None),
        dict(held_out=(TARGET,)),
        dict(manifest="untrusted"),
        dict(evidence=None),
    ):
        with pytest.raises(ValueError):
            replace(original, **change)
    with pytest.raises(ValueError):
        replace(row, condition="user provided raw input")
    with pytest.raises(ValueError):
        replace(row, outcome="opened")
    with pytest.raises(ValueError):
        replace(row.source, stage="calibration")
    object.__setattr__(original, "version", updated.version)
    with pytest.raises(ValueError, match="changed"):
        original.check()


def test_provenance_is_bound_to_exact_manifest():
    a, b = example(1), example(2)
    with pytest.raises(ValueError, match="mixed stage"):
        reduce([a, example(2, stage="first")])
    with pytest.raises(ValueError, match="conflicting"):
        reduce([a, example(1, family=2)])
    with pytest.raises(ValueError, match="unapproved"):
        reduce([a, b], approved=frozenset((a.source,)))
    with pytest.raises(ValueError, match="missing"):
        reduce([a], approved=frozenset((a.source, b.source)))
    with pytest.raises(ValueError, match="immutable"):
        reduce([a], excluded_templates=set())
    assert not reduce([a, b], revoked=frozenset((a.source.origin,)))


def evidence():
    return [example(i, 1 + i // 2, stage="first") for i in range(6)]


def fold(rows, **kw):
    return reduce(rows, stage="first", transfer=True, **kw)


def test_fold_isolation_precedes_aggregation_and_repeated_rows_have_no_votes():
    rows = evidence()
    (schema,) = fold(rows)
    assert schema.family is None and len(schema.sources) == 6
    assert fold(rows[::-1]) == (schema,)
    assert fold(rows[::-1] * 3) == (schema,)
    assert not fold(rows[:4] * 3)
    # Adding a blocked cluster changes the manifest but cannot change votes.
    target = example(6, 504, stage="first")
    (isolated,) = fold([*rows, target])
    assert isolated.id == schema.id and isolated.sources == schema.sources
    assert isolated.evidence == schema.evidence and isolated.manifest != schema.manifest
    assert fold([*rows, replace(target, outcome="confirmed", after_valid=False)]) == (isolated,)
    assert not fold([*rows[:4], target, example(7, 504, stage="first")])
    assert not fold([*rows, example(6, 504, stage="first", template=201)])
    assert not fold(rows, excluded_templates=frozenset((key(201),)))
    assert not fold(rows, revoked=frozenset((rows[0].source.origin,)))
    assert not fold([example(0, stage="first", transfer_ok=False), *rows[1:]])
    assert not fold([example(0, stage="first", template=203), *rows[1:]])


def test_version_binds_fold_manifest_and_complete_eligible_fragments():
    rows = evidence()
    (original,) = fold(rows)
    assert original.held_out == (TARGET,)
    with pytest.raises(ValueError, match="one held-out"):
        fold(rows, held_out=frozenset((TARGET, key(999))))
    (alternate,) = fold(rows, held_out=frozenset((key(995),)))
    (different_clusters,) = fold(rows, excluded_templates=frozenset((key(997),)))
    (retemplated,) = fold([replace(rows[0], source=replace(rows[0].source, template=key(998))), *rows[1:]])
    (relabeled,) = fold(
        [replace(r, source=replace(r.source, family=key(999))) if r.source.family == key(2) else r for r in rows]
    )
    (demo,) = reduce([replace(r, source=replace(r.source, stage="demo")) for r in rows], transfer=True)
    for revised in (alternate, different_clusters, retemplated, relabeled, demo):
        assert revised.sources == original.sources and revised.id == original.id
        assert revised.manifest != original.manifest and revised.version != original.version
    (local,) = reduce(rows[:2], stage="first")
    (updated,) = reduce([replace(r, source=replace(r.source, transfer_ok=False)) for r in rows[:2]], stage="first")
    assert local.manifest != updated.manifest and local.version != updated.version
    # A missing second fragment with the same origin cannot reuse prior review.
    unknown = replace(rows[0], outcome="unknown", after_valid=False)
    (extra,) = fold([*rows, unknown])
    assert extra.sources == original.sources and extra.manifest == original.manifest
    assert extra.evidence != original.evidence and extra.version != original.version
    with pytest.raises(ValueError, match="changed approved"):
        fold(rows, expected_evidence=extra.evidence)
    assert fold([*rows, unknown], expected_evidence=extra.evidence) == (extra,)
    (changed,) = fold([*rows, replace(unknown, verified=False)])
    assert changed.version != extra.version
    # Keep the withdrawal dependency even when it added no independent vote.
    near = example(8, 1, stage="first", template=200)
    (extra,) = fold([*rows, near])
    assert near.source.origin in extra.sources
    assert value(extra, [], revoked=frozenset((near.source.origin,))).status == "revoked"


def test_one_contradiction_blocks_schema_including_a_duplicate_template():
    rows = evidence()
    contradiction = replace(example(9, 4, stage="first", template=201), outcome="confirmed", after_valid=False)
    assert not fold([*rows, contradiction])
    steps = [Fragment(r.source, INTENT, "idle", "focus", "focused", True) for r in rows]
    (step,) = fold(steps)
    assert step.kind == "step" and step.family is None
    assert not fold([*steps, replace(steps[0], outcome="failed")])
    assert not fold([replace(r, outcome="failed") for r in steps])


def comparison():
    (guard,) = reduce([example(1), example(2)])
    rows = [Pair(key(i), guard.version, 0.5, 1.0, False, False, 10, 10, True, False) for i in range(7, 11)]
    return guard, rows


def value(rule, pairs, **options):
    args = dict(planned=frozenset(map(key, range(7, 11))), model=MODEL, tools=TOOLS, group="mixed")
    return assess(rule, pairs, **(args | options))


def test_minimal_increment_and_retirement():
    guard, rows = comparison()
    v = value(guard, rows)
    assert v.status == "retain" and v.pairs == 4
    assert v.first_pp == 100 and v.gain_pp == 50 and v.cost_delta == 0
    stable = value(guard, rows, group="stable")
    assert (stable.status, stable.reason) == ("review", "recalibrate")
    assert value(guard, rows, group="insufficient").status == "review"
    assert value(guard, [replace(r, candidate_corrected=True) for r in rows]).reason == "reward_only"
    ties = [replace(r, baseline=1) for r in rows]
    assert value(guard, ties, group="stable").status == "stats_only"
    assert value(guard, ties).status == "retire"
    assert value(guard, [replace(r, candidate_cost=8) for r in ties], group="stable").reason == "recalibrate"
    assert value(guard, [replace(r, candidate_cost=8) for r in ties], group="costly").reason == "efficiency"
    assert value(guard, [replace(r, candidate=0, candidate_cost=1) for r in rows]).reason == "regression"
    assert value(guard, [replace(r, candidate_corrected=True) for r in ties]).reason == "regression"
    lesson = Rule(
        INTENT,
        "lesson",
        "checking",
        "invoke",
        "failed",
        guard.sources,
        key(1),
        MODEL,
        TOOLS,
        guard.manifest,
        guard.evidence,
    )
    assert value(lesson, [replace(r, version=lesson.version) for r in rows]).reason == "diagnostic_only"


def test_revoked_stale_or_unchecked_never_retain():
    guard, rows = comparison()
    assert value(guard, rows, model=key(900)).status == "stale"
    assert value(guard, rows, tools=key(901)).status == "stale"
    assert value(guard, rows, revoked=frozenset((guard.sources[0],))).status == "revoked"
    assert value(guard, rows[:-1]).reason == "incomplete"
    assert value(guard, [replace(rows[0], serious_error=True)]).status == "quarantine"
    for change in (
        dict(verified=False),
        dict(serious_error=None),
        dict(candidate_corrected=None),
        dict(baseline_cost=nan),
        dict(candidate_cost=inf),
        dict(candidate_cost=-1),
        dict(baseline=True),
        dict(candidate=1.2),
    ):
        result = value(guard, [replace(rows[0], **change), *rows[1:]])
        assert result.status == "review" and result.gain_pp is None
    for bad in ([*rows, rows[0]], [replace(rows[0], trial=key(88))], [replace(rows[0], version=key(77))]):
        with pytest.raises(ValueError):
            value(guard, bad)
    with pytest.raises(ValueError, match="reused"):
        value(guard, rows, planned=frozenset(guard.sources))
