"""Offline checks for the adapter boundary. No frame pixels, desktop or model."""

from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from procedural_memory import advice
from procedural_memory.advice import Advisor, Binding, Facts
from procedural_memory.contract import Profile, STATES
from procedural_memory.freefall_bridge import session_ready, suggest
from procedural_memory.online import Planner
from procedural_memory.release import Proof, Release, Trial
from procedural_memory.selection import select
from procedural_memory.trace import RETENTION_MS

APP = Profile("demo.exe/frame", "1", "plan", ("Route",), ("Preview", "Send"), {s: s.title() for s in STATES[:-1]})
RULE = Binding("preview", APP, 0, 1)
FACTS = Facts(APP.key, True, True, True, True, True)


def uid():
    return uuid4().hex


def setup_advisor(root, release, *rules):
    return Advisor(root, library_id=release.catalog.identity(), bindings=rules or (RULE,))


def publish(release, *, wait=True):
    start = advice._now()
    store = release.store

    def record(mode, events):
        sid = store.start(APP, mode, consent=True, now=start)
        for i, event in enumerate(events, 1):
            kind, sep, state = event.partition(" ")
            store.append(sid, i, kind if sep else "state", 0 if sep else -1, state if sep else kind, now=start)
        store.finish(sid, now=start)
        return sid

    if wait:
        record("correction", ["edit idle", "checking", "invoke checking", "invalid", "valid", "invoke valid", "ready"])
        sid = record("demo", ["edit idle", "checking", "valid", "invoke valid", "ready"])
    else:
        sid = record("demo", ["edit idle", "invoke idle", "ready"])
    mids = {}
    for d in release.drafts(now=start):
        if d.pattern.kind in ("program", "semantic") and (d.pattern.wait_for == "valid") != wait:
            continue
        state = "valid" if wait else "idle"
        trials = [(state, "invoke", "ready", 1), (state, "wait", state, 0)]
        if wait:
            trials.append(("checking", "wait", "valid", 0))
        if d.pattern.kind in ("guard", "recovery"):
            trials.append(("checking", "invoke", "invalid", 0))
        proof = Proof.for_draft(d, now=start, trials=tuple(Trial(uid(), *t) for t in trials))
        mids[d.pattern.kind] = release.publish(d, APP, proof, approved=True, now=start)
    return sid, mids


def test_shared_selector_and_no_side_effects(tmp_path):
    r = Release(tmp_path)
    sid, mids = publish(r)
    a = setup_advisor(tmp_path, r)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    hint = a.suggest("preview", FACTS)
    assert hint.kind == "PROPOSE" and hint.guards == (mids["guard"],)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert not (tmp_path / "effects.sqlite").exists()
    choice = select(r.catalog, APP, 0, root=tmp_path, clock=advice._now)
    assert (hint.program, hint.version, hint.guards) == (choice.program, choice.version, choice.rules)
    legacy = Planner(tmp_path).plan(APP, 0)
    assert (hint.program, hint.version, hint.guards) == (legacy.program, legacy.version, legacy.rules)
    r.delete(sid, now=advice._now())
    assert a.suggest("preview", FACTS).kind == "HANDOFF"


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"target_bound": False}, "STOP"),
        ({"target_bound": 1}, "STOP"),
        ({"fields_empty": False}, "HANDOFF"),
        ({"can_verify": False}, "HANDOFF"),
        ({"inputs_complete": False}, "ASK"),
        ({"ledger_clear": None, "target_bound": False}, "RECONCILE"),
        ({"profile_key": uid()}, "HANDOFF"),
    ],
)
def test_preconditions(tmp_path, change, expected):
    r = Release(tmp_path)
    assert setup_advisor(tmp_path, r).suggest("preview", replace(FACTS, **change)).kind == expected


def test_effect_mapping_and_no_fallback(tmp_path):
    r = Release(tmp_path)
    publish(r, wait=False)
    a = setup_advisor(tmp_path, r, RULE, Binding("send", APP, 1, 1))
    assert a.suggest("preview", FACTS).reason == "validation_required"
    assert a.suggest("send", FACTS).reason == "no_program"
    assert a.suggest("other", FACTS).reason == "unbound"
    assert setup_advisor(tmp_path, r, RULE, RULE).suggest("preview", FACTS).kind == "ASK"
    assert setup_advisor(tmp_path, r, replace(RULE, require_valid=False)).suggest("preview", FACTS).kind == "PROPOSE"
    with pytest.raises(ValueError):
        replace(RULE, button=True)
    with pytest.raises(ValueError):
        replace(RULE, button=2)


def test_eligibility_precedes_winner_selection(tmp_path):
    r = Release(tmp_path)
    _, first = publish(r, wait=False)
    _, valid = publish(r)
    assert select(r.catalog, APP, 0, root=tmp_path, clock=advice._now).program == first["program"]
    assert Planner(tmp_path).plan(APP, 0).program == first["program"]
    a = setup_advisor(tmp_path, r)
    assert a.suggest("preview", FACTS).program == valid["program"]


def test_revalidation_and_expiry(tmp_path, monkeypatch):
    r = Release(tmp_path)
    _, mids = publish(r)
    a = setup_advisor(tmp_path, r)
    now = advice._now()
    with monkeypatch.context() as m:
        m.setattr(advice, "_now", lambda: now + RETENTION_MS)
        assert a.suggest("preview", FACTS).kind == "STOP"
    for _ in range(6):
        r.catalog.record(mids["program"], uid(), "unknown", now=now)
    assert a.suggest("preview", FACTS).reason == "revalidate"


def test_wrong_library_and_missing_review(tmp_path):
    r = Release(tmp_path)
    publish(r)
    with pytest.raises(ValueError):
        Advisor(tmp_path, library_id=uid(), bindings=(RULE,))
    a = setup_advisor(tmp_path, r)
    (tmp_path / "reviews.sqlite").unlink()
    assert a.suggest("preview", FACTS).kind == "STOP"
    assert not (tmp_path / "reviews.sqlite").exists()


def test_session_drift_and_default_off(tmp_path):
    r = Release(tmp_path)
    publish(r)
    a = setup_advisor(tmp_path, r)
    session = SimpleNamespace(
        mode="guide",
        stopping=False,
        closing=False,
        fresh_after=None,
        platform="windows",
        capture_mode="app",
        target_app="fixture",
        ring=SimpleNamespace(newest=object),
        frame_hold=lambda frame: None,
    )
    assert not session_ready(object())
    for flag in ("stopping", "closing"):
        setattr(session, flag, True)
        assert not session_ready(session)
        setattr(session, flag, False)
    assert suggest(session, a, "preview", FACTS).reason == "disabled"
    assert suggest(session, a, "preview", FACTS, enabled=True).reason == "session_changed"
    assert suggest(None, a, "preview", replace(FACTS, ledger_clear=False), enabled=True).kind == "RECONCILE"
