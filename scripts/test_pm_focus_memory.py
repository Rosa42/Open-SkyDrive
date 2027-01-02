"""Offline checks. Only synthetic provenance and categorical focus observations."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from procedural_memory.focus_memory import Episode, freeze
from procedural_memory.freefall_bridge import guard_advice
from procedural_memory.advice import Advice, Facts

A, B, C, D = (f"{i:032x}" for i in range(1, 5))
BOUND = dict(target_bound=True, vacant=True, ledger_clear=True)


def examples():
    return [
        Episode(f"{100 + 4 * i + j:032x}", family, "left", "label", "corrected" if j < 3 else "focused")
        for i, family in enumerate((A, B, C))
        for j in range(4)
    ]


def learn(rows):
    return freeze(rows, allowed_families=frozenset((A, B, C)), excluded_families=frozenset((D,)))


def test_frozen_role_without_raw_evidence():
    rows = examples()
    s = learn(rows)
    assert learn(rows[::-1]) == s == learn(rows * 3)
    hint = s.prefer(A, "left", **BOUND)
    assert hint.role == "field" and hint.support == 3 and hint.total == 4
    shared = s.schemas()
    assert not shared.local
    assert asdict(shared.prefer(D, "left", **BOUND)) == dict(layout="left", role="field", support=3, total=3)
    assert shared.prefer(D, "above", **BOUND) is None
    assert all(key not in str(asdict(shared)) for key in (A, B, C, D))
    assert not learn(rows[4:]).shared


def test_unknown_not_a_correction():
    rows = examples()
    rows[0] = replace(rows[0], outcome="unknown")
    s = learn(rows)
    assert s.prefer(A, "left", **BOUND) is None and not s.shared
    assert not learn([replace(r, outcome="neither") for r in rows]).shared
    assert not learn([rows[0]] * 100).shared


def test_conflict_vetoes_cross_family_rule():
    rows = examples()
    rows = [replace(r, outcome="focused") if r.family == C else r for r in rows]
    s = learn(rows)
    assert not s.shared and s.prefer(C, "left", **BOUND).role == "label"
    assert s.prefer(D, "left", **BOUND) is None


@pytest.mark.parametrize("field", tuple(BOUND))
def test_unknown_or_invalid_facts(field):
    s = learn(examples())
    for value in (False, None, 1):
        assert s.prefer(D, "left", **{**BOUND, field: value}) is None


def test_source_or_trial_contamination():
    rows = examples()
    with pytest.raises(ValueError):
        learn([*rows, replace(rows[0], family=D)])
    with pytest.raises(ValueError):
        learn([*rows, replace(rows[0], outcome="focused")])
    with pytest.raises(ValueError):
        freeze(rows, allowed_families=frozenset([A, B, C]), excluded_families=frozenset([C]))
    with pytest.raises(ValueError):
        replace(rows[0], first="raw text")


def test_guard_query_fails_closed_during_drift():
    frame = SimpleNamespace(t=1)
    session = SimpleNamespace(
        platform="windows",
        mode="guide",
        capture_mode="app",
        target_app="demo",
        stopping=False,
        closing=False,
        ring=SimpleNamespace(newest=lambda: frame),
        frame_hold=lambda f: None,
        fresh_after=None,
    )
    facts = Facts(A, True, True, True, False, True)

    def change(*args):
        session.target_app = "different"
        return Advice("HANDOFF", "no_guard")

    advisor = SimpleNamespace(guard_advice=change)
    assert guard_advice(session, advisor, "demo", facts).reason == "disabled"
    assert guard_advice(session, advisor, "demo", facts, enabled=True).reason == "session_changed"
    assert guard_advice(None, advisor, "demo", replace(facts, ledger_clear=None), enabled=True).kind == "RECONCILE"
