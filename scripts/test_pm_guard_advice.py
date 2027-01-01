"""Restrictions remain visible without a runnable program. Synthetic SQLite fixtures only."""

from contextlib import contextmanager
from dataclasses import replace
from uuid import uuid4

import pytest

from procedural_memory import advice
from procedural_memory.advice import Advisor, Binding, Facts
from procedural_memory.catalog import Catalog
from procedural_memory.contract import Profile, STATES
from procedural_memory.release import Proof, Release, Trial
from procedural_memory.selection import GuardCondition, ValidationRequired, select
from procedural_memory.trace import RETENTION_MS


APP = Profile("demo.exe/frame", "1", "lookup", ("Query",), ("Find", "Details"), {k: k.title() for k in STATES[:-1]})
FACTS = Facts(APP.key, True, True, True, True, True)
RULES = (Binding("find", APP, 0, 4), Binding("details", APP, 1, 3))


def setup(root):
    release = Release(root)
    return release, Advisor(root, library_id=release.catalog.identity(), bindings=RULES)


def publish(release, kind="guard", state="checking"):
    now = advice._now()
    store = release.store
    sid = store.start(APP, "correction" if kind == "guard" else "demo", consent=True, now=now)
    events = [("edit", 0, "idle"), ("state", -1, state), ("invoke", 0, state)]
    events.append(("state", -1, "invalid" if kind == "guard" else "ready"))
    for i, event in enumerate(events, 1):
        store.append(sid, i, *event, now=now)
    store.finish(sid, now=now)
    draft = next(d for d in release.drafts(now=now) if d.pattern.kind == kind and sid in d.sources)
    initial = "valid" if kind == "guard" else state
    trials = [(initial, "invoke", "ready", 1), (initial, "wait", initial, 0)]
    if draft.pattern.wait_for == "valid":
        trials.append(("checking", "wait", "valid", 0))
    if kind == "guard":
        trials.append((state, "invoke", "invalid", 0))
    proof = Proof.for_draft(draft, now=now, trials=tuple(Trial(uuid4().hex, *t) for t in trials))
    return sid, release.publish(draft, APP, proof, approved=True, now=now)


@pytest.mark.parametrize("unvalidated", [False, True])
def test_guard_survives_missing_eligible_program(tmp_path, unvalidated, monkeypatch):
    r, a = setup(tmp_path)
    _, mid = publish(r)
    if unvalidated:
        publish(r, "program", "idle")
        with pytest.raises(ValidationRequired):
            select(r.catalog, APP, 0, root=tmp_path, clock=advice._now, require_valid=True)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    epochs = []
    original = Catalog.planning

    @contextmanager
    def watch(self, profile, button):
        with original(self, profile, button) as current:
            epochs.append(current.epoch())
            yield current

    monkeypatch.setattr(Catalog, "planning", watch)
    hint = a.suggest("find", FACTS)
    assert epochs == [hint.catalog_epoch] and hint.binding_revision == 4
    assert hint.kind == "HANDOFF" and hint.reason == ("validation_required" if unvalidated else "no_program")
    assert hint.program is None and hint.version is None
    assert hint.guards == (mid,)
    assert hint.guard_conditions == (GuardCondition(mid, 1, "checking", "valid", "REOBSERVE"),)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert not (tmp_path / "effects.sqlite").exists()


def test_guards_only_never_select_program_even_after_filling(tmp_path, monkeypatch):
    r, a = setup(tmp_path)
    _, valid = publish(r)
    _, stop = publish(r, state="invalid")
    _, prog = publish(r, "program", "valid")
    proposal = a.suggest("find", FACTS)
    assert proposal.kind == "PROPOSE" and proposal.program == prog
    assert proposal.guard_conditions == (
        GuardCondition(valid, 1, "checking", "valid", "REOBSERVE"),
        GuardCondition(stop, 1, "invalid", "none", "STOP"),
    )
    monkeypatch.setattr(Catalog, "rank", lambda *a, **kw: pytest.fail("ranked during guard-only query"))
    hint = a.guard_advice("find", replace(FACTS, fields_empty=False))
    assert hint.kind == "HANDOFF" and hint.reason == "guards_only"
    assert hint.program is None and hint.version is None
    assert hint.guard_conditions == proposal.guard_conditions
    assert hint.guards == proposal.guards == (valid, stop)
    other = a.guard_advice("details", FACTS)
    assert other.reason == "no_guard" and not other.guards and not other.guard_conditions


@pytest.mark.parametrize("op", ["revoke", "delete"])
def test_guard_withdrawal_is_visible(tmp_path, op):
    r, a = setup(tmp_path)
    sid, mid = publish(r)
    _, other = publish(r, state="invalid")
    before = a.guard_advice("find", FACTS)
    if op == "revoke":
        r.catalog.revoke(mid)
    else:
        r.delete(sid, now=advice._now())
    hint = a.suggest("find", FACTS)
    assert before.catalog_epoch < hint.catalog_epoch
    assert before.guards == (mid, other) and hint.guards == (other,)
    assert hint.guard_conditions == (GuardCondition(other, 1, "invalid", "none", "STOP"),)
    r.catalog.revoke(other)
    assert a.guard_advice("find", FACTS).reason == "no_guard"
    assert a.suggest("find", FACTS).guard_conditions == ()


@pytest.mark.parametrize("fault", ["expired", "missing_review", "wrong_review", "wrong_catalog"])
def test_guard_proof_fails_closed(tmp_path, monkeypatch, fault):
    r, a = setup(tmp_path)
    publish(r)
    now = advice._now()
    if fault == "expired":
        monkeypatch.setattr(advice, "_now", lambda: now + RETENTION_MS)
    elif fault == "missing_review":
        (tmp_path / "reviews.sqlite").unlink()
    else:
        foreign = tmp_path / "other"
        foreign.mkdir()
        Release(foreign)
        name = "reviews.sqlite" if fault == "wrong_review" else "catalog.sqlite"
        (foreign / name).replace(tmp_path / name)
    for query in (a.guard_advice, a.suggest):
        hint = query("find", FACTS)
        assert (hint.kind, hint.reason) == ("STOP", "unavailable")
        assert not hint.guards and not hint.guard_conditions and hint.program is None


@pytest.mark.parametrize(
    "change,kind",
    [
        ({"ledger_clear": None, "target_bound": False}, "RECONCILE"),
        ({"target_bound": False}, "STOP"),
        ({"can_verify": False}, "HANDOFF"),
        ({"profile_key": uuid4().hex}, "HANDOFF"),
        ({"inputs_complete": False}, "ASK"),
    ],
)
def test_guard_only_requires_current_host_facts(tmp_path, change, kind):
    r, a = setup(tmp_path)
    publish(r)
    hint = a.guard_advice("find", replace(FACTS, **change))
    assert hint.kind == kind and not hint.guards and not hint.guard_conditions
