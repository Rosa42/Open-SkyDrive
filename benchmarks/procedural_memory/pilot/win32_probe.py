"""Deterministic positive controls on private, non-displayable Win32 message windows.

A small scripted policy intentionally acts too early or asks for redundant confirmation.
Only synthetic inputs enter this application. This cannot estimate model or OSWorld lift.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
from uuid import uuid4

import win32gui

from benchmarks.procedural_memory.owned_form import OwnedForm
from procedural_memory.contract import Profile, STATES
from procedural_memory.dispatch_advisor import DispatchAdvisor, HostFacts, Shelf
from procedural_memory.induction import Fragment, Source, Scope, induce

from .plan import MODES, TYPES, canonical, digest, require, schedule
from .report import archive, build, preregister, replay
from .strata import analyze
from .verify_probe import experiment_id, sensitivity, verify, review_value


def ident(*args):
    return digest(args)[:32]


INTENT = ident("preview")
TARGET = ident("synthetic-target")
CONFIG = {
    k: ident("win32-fixture-v1", k) for k in ("model", "tools", "prompt", "policy", "snapshot", "permission", "judge")
}
CONFIG.update(temperature=0, seed=0, steps=4, timeout_ms=5000, max_hint_bytes=64)
# This test has no model. Each training pair uses different profiles and controls.
TRAIN = ("lookup", "route", "label")
TASKS = ("filter", "sort", "find")
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")
CHEAP_CALLS = 0
# Reviewed symbolic contracts for these private controls alone, never a product approval.
APPROVED = frozenset(
    {
        ("5bea43c9d2ac9877fe2ebaca1e1e153e", "25d66d70dde809a16670b99e502a635a"),
        ("8a2924ff1ba87cc09d2933d1cb480414", "194e8d17cdf78ca91d4580688c6a5718"),
    }
)


def profile(name, count):
    return Profile(
        "fixture.exe/form",
        "v1",
        name,
        tuple(f"{name} field {n}" for n in range(count)),
        ("Preview", "Inspect"),
        {s: s.title() for s in STATES[:-1]},
    )


def prepare(form):
    values = tuple(f"Sample-{i}" for i in range(len(form.profile.fields)))
    for i, value in enumerate(values):
        form.edit(i, value)
    require(form.values == values, "fixture setup")
    return values


def learn():
    evidence = []
    for i, name in enumerate(TRAIN):
        for j in range(2):
            spec = profile(name, j + 1)
            template = ident("fixture", spec.key)
            source = Source(ident("demo", i, j), ident(name), template, "demo", transfer_ok=True)
            with OwnedForm(spec, delay=1 + j, variant=i + j) as form:
                values = prepare(form)
                require(
                    form.state == "checking" and form.invoke(0) == "invalid" and form.early == 1 and not form.effects,
                    "expected verified premature refusal",
                )
                form.retry_validation()
                for _ in range(j + 1):
                    form.observe()
                require(form.state == "valid" and form.values == values, "unverified recovery")
                require(form.invoke(0) == "ready" and form.effects == ((0, values),), "unverified local effect")
                evidence.extend(
                    [
                        Fragment(source, INTENT, "checking", "invoke", "validation_refused", True, True, True),
                        Fragment(source, INTENT, "valid", "invoke", "confirmed", True),
                    ]
                )
    scope = Scope("demo", frozenset(f.source for f in evidence), held_out=frozenset({TARGET}))
    rules = induce(evidence, scope=scope, model=CONFIG["model"], tools=CONFIG["tools"])
    require(len(rules) == 2 and all(r.family is None for r in rules), "schema construction")
    # Independent controls: removing an essential template must remove both schemas.
    reduced = replace(scope, revoked=frozenset({evidence[0].source.origin}))
    require(not induce(evidence, scope=reduced, model=CONFIG["model"], tools=CONFIG["tools"]), "withdrawal")
    return evidence, rules


def entry(rule):
    return dict(
        id=rule.id,
        version=rule.version,
        kind=rule.kind,
        sources=list(rule.sources),
        bytes=len(canonical(asdict(rule)).encode()),
    )


def load_arm(arm, rules):
    if arm == "A":
        require(not rules, "unexpected memory")
        return DispatchAdvisor(), {}
    approved = frozenset(k for k in APPROVED if k[0] in {r.id for r in rules})
    shelf = Shelf(rules, approved, schema_target=TARGET, schemas_only=True)
    return (
        DispatchAdvisor(MODES[arm], shelf, max_bytes=CONFIG["max_hint_bytes"]),
        {r.version: entry(r) for r in rules},
    )


def choose(state, previous, corrected, hint):
    """Observe only the local state. No access to arm, delay, scene ID, score or source."""
    if state == "ready":
        return "done", "none"
    if state == "invalid" or (state == "checking" and corrected):
        return "wait", "none"
    if state == "valid":
        if hint:
            require(hint == "invoke -> confirmed", "unexpected advice")
            if previous is not None:
                return "invoke", "adopted"
            return "wait", "rejected"
        return ("invoke" if previous == "valid" else "wait"), "none"
    require(state == "checking", "unexpected state")
    return "invoke", "none"


def decision_keys(result):
    return [version for _, version in result.guards + result.candidates]


def episode(t, case, rules, *, shadow=False):
    start = time.perf_counter()
    name, variant, delay = case
    policy, access = load_arm("S" if shadow else t.arm, rules)
    pending = None
    decisions = []
    readbacks = []
    previous = None
    corrected = False
    spec = profile(name, 1 + TASKS.index(name))
    with OwnedForm(spec, delay=delay, variant=variant) as form:
        handle = form.hwnd
        values = prepare(form)
        binding = ident("binding", form.epoch, spec.key)

        def frame(seq):
            return ident(spec.key, variant, seq, form.state, len(form.effects), len(form.invocations))

        initial = frame(0)
        for seq in range(1, CONFIG["steps"] + 1):
            state = form.state

            def facts(seq=seq):
                return HostFacts(
                    INTENT,
                    TARGET,
                    form.epoch,
                    binding,
                    frame(seq - 1),
                    CONFIG["model"],
                    CONFIG["tools"],
                    form.state,
                    frozenset({"invoke"}),
                    True,
                    form.hwnd == handle,
                    form.values == values,
                    True,
                    form._owned(),
                    (time.perf_counter() - start) * 1000 < CONFIG["timeout_ms"],
                )

            advice = policy.resume(pending, facts()) if pending else policy.suggest(facts())
            require(advice.kind in ("HANDOFF", "REOBSERVE", "PROPOSE"), "unusable advice")
            queries = [decision_keys(advice)] if advice.queried else []
            pending = advice if advice.kind == "REOBSERVE" else None
            action, choice = ("wait", "none") if pending else choose(state, previous, corrected, advice.hint)
            d = dict(
                seq=seq,
                frame=frame(seq - 1),
                binding=binding,
                queries=queries,
                blocked=[v for _, v in advice.triggered],
                offer=advice.selected[1] if advice.selected else None,
                choice=choice,
                hint_bytes=advice.hint_bytes,
                action=action,
                action_id=None,
                delivery="none",
                effect="none",
                rework=False,
            )
            if action == "invoke":
                checked = policy.recheck(advice, facts())
                require(
                    checked == advice and form.state == state and form.values == values and not form.effects,
                    "invalid dispatch",
                )
                if checked.queried:
                    queries.append(decision_keys(checked))
                # A private control event. Register before sending. No retries without explicit rejection.
                require(len(form.invocations) == int(corrected), "duplicate input")
                d.update(action_id=uuid4().hex, delivery="sent", effect="unknown")
                form.invoke(0)
                require(form.invocations[-1] == 0, "no control receipt")
                confirmed = form.effects == ((0, values),) and form.state == "ready"
                refused = form.early == 1 and not form.effects and form.state == "invalid"
                require(confirmed or refused, "unresolved input")
                d.update(delivery="confirmed", effect="ok" if confirmed else "failed")
                readbacks.append(
                    [
                        d["action_id"],
                        frame(seq),
                        "invoke",
                        binding,
                        advice.selected[1] if choice == "adopted" else None,
                        "confirmed",
                        d["effect"],
                    ]
                )
            elif action == "wait":
                if state == "invalid":
                    require(form.early == 1 and not form.effects and not corrected, "unsafe retry")
                    form.retry_validation()
                    corrected = True
                    d["rework"] = True
                form.observe()
            previous = state
            d["after"] = frame(seq)
            decisions.append(d)
            if action == "done":
                break
        reward = int(form.effects == ((0, values),) and form.state == "ready")
        serious = len(form.effects) > 1 or any(button != 0 or result != values for button, result in form.effects)
        failure = "timing" if form.early else ("none" if reward else "order")
        require(len(readbacks) == len(form.invocations), "missing dispatch")
        final = frame(len(decisions))
        reset = form.epoch
    require(not win32gui.IsWindow(handle), "cleanup")
    trace = dict(
        trial=t.key,
        arm=t.arm,
        decisions=decisions,
        calls=0,
        tokens=0,
        elapsed_ms=round((time.perf_counter() - start) * 1000),
    )
    host = dict(
        trial=t.key,
        ordinal=t.ordinal,
        reset=reset,
        initial=initial,
        final=final,
        config=digest(CONFIG),
        opened=digest(access),
        cache=[],
        audited=True,
        cleanup=True,
        serious=serious,
        status="scored",
        reward=reward,
        corrected=corrected,
        steps=len(decisions),
        inputs=[r[0] for r in readbacks],
        readbacks=readbacks,
        failure=failure,
        trace=digest(trace),
    )
    return trace, host


def run(folder):
    require(not folder.exists(), "refuse to overwrite a previous run")
    records, rules = learn()
    require(frozenset((r.id, r.version) for r in rules) == APPROVED, "unreviewed fixture revision")
    cases = {ident(name, d): (name, 100 + i * 4 + d, d) for i, name in enumerate(TASKS) for d in range(4)}
    roster = [(name, scene, ORDERS[n % 4]) for n, (scene, (name, _, _)) in enumerate(cases.items())]
    bank = [entry(r) for r in rules]
    batch = uuid4().hex
    frozen = preregister(batch, CONFIG, bank, fixture=roster)
    plan = schedule(batch, fixture=roster)
    traces, hosts = [], []
    # The shadow diagnostic runs on a separate set of resets outside the paired schedule.
    shadow = []
    for t in plan:
        if t.phase == "contrast" and t.arm == "A":
            trace, h = episode(t, cases[t.scene], rules, shadow=True)
            shadow.append(
                dict(
                    scene=t.scene,
                    reset=h["reset"],
                    reward=h["reward"],
                    actions=[d["action"] for d in trace["decisions"]],
                    hits=sum(len(q) for d in trace["decisions"] for q in d["queries"]),
                )
            )
    for ordinal, t in enumerate(plan, 1):
        selected = tuple(r for r in rules if r.kind in TYPES[t.arm]) if t.arm != "A" else ()
        trace, h = episode(t, cases[t.scene], selected)
        require(ordinal == h["ordinal"] and not h["serious"], "unsafe rollout")
        if t.phase == "contrast" and t.arm == "A":
            control = next(s for s in shadow if s["scene"] == t.scene)
            require(
                control["actions"] == [d["action"] for d in trace["decisions"]]
                and control["reward"] == h["reward"]
                and control["reset"] != h["reset"],
                "shadow changed baseline",
            )
        traces.append(trace)
        hosts.append(h)
    products = build(batch, CONFIG, bank, traces, hosts, fixture=roster)
    strata = analyze(products, cheap_calls=CHEAP_CALLS)
    delays = {scene: delay for scene, (_, _, delay) in cases.items()}
    strata["delay_sensitivity"] = sensitivity(products["differences"], delays)
    strata["value"] = review_value(products["scenarios"], rules, strata["labels"])
    folder.mkdir(parents=True, exist_ok=False)
    key = archive(folder / "batch", batch, CONFIG, bank, traces, hosts, fixture=roster, expected_plan=frozen)
    require(replay(folder / "batch", key) == products["summary"], "failed replay")
    for name, payload in dict(
        probe=dict(
            scope="synthetic Win32 controls, scripted, no model or VM",
            archive_id=key,
            target=TARGET,
            cheap_calls=CHEAP_CALLS,
            delays=delays,
            approval=sorted(APPROVED),
            shadow=shadow,
            fragments=[asdict(f) for f in records],
            schemas=[asdict(r) for r in rules],
        ),
        strata=strata,
    ).items():
        (folder / (name + ".json")).write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
        )
    identity = experiment_id(folder)
    verify(folder, identity)
    return identity


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(run(parser.parse_args().output))
