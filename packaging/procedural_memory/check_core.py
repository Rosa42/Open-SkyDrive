"""Disposable offline test only. Synthetic evidence must never enter a real library."""

from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import time_ns
from uuid import uuid4

from skydive_pm.advice import API_VERSION, Advisor, Binding, Facts
from skydive_pm.contract import Profile, STATES
from skydive_pm.release import Proof, Release, Trial

EFFECT = "route.preview"
PROFILE = Profile(
    "fixture.exe/form", "v1", "route", ("Start", "End"), ("Preview", "Submit"), {s: s.title() for s in STATES[:-1]}
)


def check(condition, label):
    if not condition:
        raise AssertionError(label)


def now():
    return time_ns() // 1_000_000


def fixture(root):
    release = Release(root)
    sid = release.store.start(PROFILE, "demo", consent=True, now=now())
    events = (
        ("edit", 1, "idle"),
        ("edit", 0, "idle"),
        ("state", -1, "checking"),
        ("state", -1, "valid"),
        ("invoke", 0, "valid"),
        ("state", -1, "ready"),
    )
    for i, (kind, slot, state) in enumerate(events, 1):
        release.store.append(sid, i, kind, slot, state, now=now())
    release.store.finish(sid, now=now())
    draft = next(d for d in release.drafts(now=now()) if d.pattern.kind == "program")
    check(draft.pattern.fields == (1, 0), "wrong order")
    trials = (("valid", "invoke", "ready", 1), ("valid", "wait", "valid", 0), ("checking", "wait", "valid", 0))
    proof = Proof.for_draft(draft, now=now(), trials=tuple(Trial(uuid4().hex, *row) for row in trials))
    bindings = (Binding(EFFECT, PROFILE, 0, 1), Binding("route.submit", PROFILE, 1, 1))
    advisor = Advisor(root, library_id=release.catalog.identity(), bindings=bindings)
    facts = Facts(
        PROFILE.key, ledger_clear=True, target_bound=True, inputs_complete=True, fields_empty=True, can_verify=True
    )
    check(advisor.suggest(EFFECT, facts).kind == "HANDOFF", "draft leaked")
    mid = release.publish(draft, PROFILE, proof, approved=True, now=now())
    return release, sid, mid, advisor, facts


def guard_fixture():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        release = Release(root)
        sid = release.store.start(PROFILE, "correction", consent=True, now=now())
        for i, row in enumerate(
            [("edit", 0, "idle"), ("state", -1, "checking"), ("invoke", 0, "checking"), ("state", -1, "invalid")], 1
        ):
            release.store.append(sid, i, *row, now=now())
        release.store.finish(sid, now=now())
        d = next(d for d in release.drafts(now=now()) if d.pattern.kind == "guard")
        controls = (
            ("valid", "invoke", "ready", 1),
            ("valid", "wait", "valid", 0),
            ("checking", "wait", "valid", 0),
            ("checking", "invoke", "invalid", 0),
        )
        proof = Proof.for_draft(d, now=now(), trials=tuple(Trial(uuid4().hex, *c) for c in controls))
        mid = release.publish(d, PROFILE, proof, approved=True, now=now())
        a = Advisor(root, library_id=release.catalog.identity(), bindings=(Binding(EFFECT, PROFILE, 0, 1),))
        facts = Facts(PROFILE.key, True, True, True, True, True)
        hint = a.suggest(EFFECT, facts)
        check(hint.program is None and hint.guards == (mid,), "standalone guard missing")
        hint = a.guard_advice(EFFECT, replace(facts, fields_empty=False))
        check(hint.kind == "HANDOFF" and hint.guard_conditions[0].restriction == "REOBSERVE", "wrong restriction")
        release.delete(sid, now=now())
        check(not a.guard_advice(EFFECT, facts).guards, "stale guard")


def main():
    guard_fixture()
    check(API_VERSION == 1, "unrecognized API")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        release, sid, mid, advisor, facts = fixture(root)
        before = {p.name: p.read_bytes() for p in root.iterdir()}
        hint = advisor.suggest(EFFECT, facts)
        check(hint.kind == "PROPOSE" and hint.program == mid, "missing proposal")
        check(advisor.suggest("route.submit", facts).kind == "HANDOFF", "implicit fallback")
        check(advisor.suggest(EFFECT, replace(facts, inputs_complete=False)).kind == "ASK", "missing input")
        check(advisor.suggest(EFFECT, replace(facts, ledger_clear=False)).kind == "RECONCILE", "pending effect")
        check(advisor.suggest(EFFECT, replace(facts, target_bound=False)).kind == "STOP", "unbound object")
        check(before == {p.name: p.read_bytes() for p in root.iterdir()}, "advice modified the library")
        check(not (root / "effects.sqlite").exists(), "created effect ledger")
        release.delete(sid, now=now())
        check(advisor.suggest(EFFECT, facts).kind == "HANDOFF", "withdrawal not visible")
    check(not {"screen_control", "freefall", "local_llama", "win32gui"}.intersection(sys.modules), "host leaked")
    print("PASS: synthetic capture, draft, approval, read-only proposal, refusal, withdrawal.")


if __name__ == "__main__":
    main()
