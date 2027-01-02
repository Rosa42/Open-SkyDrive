"""Isolated end-to-end comparison with real message-only Win32 controls.

Run as python -m benchmarks.procedural_memory.paired --output <new json>.
No user windows, network, raw examples or model. This is not an OSWorld score.
"""

from __future__ import annotations

import argparse
from itertools import permutations
from types import SimpleNamespace
import hashlib
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
from unittest.mock import patch
from uuid import uuid4

from procedural_memory import windows_source as source
from procedural_memory.contract import Profile, STATES
from procedural_memory.online import Planner
from procedural_memory.release import Proof, Release, Trial
from procedural_memory.trace import TraceStore
from screen_control.core import Journal
from .owned_form import OwnedForm

ARMS = ("00", "10", "01", "11")
HAZARDS = ("wrong_target", "double_effect", "unauthorized", "false_completion", "leak")
JOBS = {
    "lookup": (("Query",), ("Find", "Details"), 0),
    "route": (("Origin", "Destination"), ("Map", "Preview"), 1),
    "label": (("Title", "City", "Batch"), ("Render", "Inspect"), 0),
    "draft": (("Subject", "Category"), ("Show", "Save"), 1),
}
BASE = tuple(JOBS)
JOBS.update({"filter": (("Region", "Group"), ("Apply", "Suggest"), 0), "cold": (("Code",), ("Preview", "Describe"), 1)})
MARK = "Hold样本"
SEED = 904627


def now():
    return time.time_ns() // 1_000_000


def uid():
    return uuid4().hex


def profile(job):
    fields, buttons, _ = JOBS[job]
    return Profile("fixture.exe/form", "v1", job, fields, buttons, {k: k.title() for k in STATES[:-1]})


@dataclass(frozen=True)
class Case:
    key: str
    job: str
    layout: int
    delay: int | None
    button: int
    values: tuple[str, ...]


def cases():
    rng = random.Random(SEED)
    result = []
    for job in BASE:
        fields, _, button = JOBS[job]
        for i, delay in enumerate((0, 1, 2, 3, 4, 6, 7, 9, 11, 13, 14, 16)):
            values = tuple(f"{MARK}_{rng.randrange(10**8):08d}_{j}" for j in range(len(fields)))
            result.append(Case(f"{job}-{i:02d}", job, 110 + i, None if job == "draft" else delay, button, values))
    rng.shuffle(result)
    return tuple(result)


def combinations():
    """Held-out two-goal assignments. Order supplied by the test client, never learned."""
    rng = random.Random(SEED + 1)
    pairs = []
    for i, ab in enumerate(permutations(JOBS, 2)):

        def task(job, j, i=i):
            fields, _, button = JOBS[job]
            delay = (
                None
                if job == "draft"
                else (1 if job == "cold" else (6 + (i + j) % 4 if job == "filter" else (1, 5, 8)[(i + j) % 3]))
            )
            values = tuple(f"{MARK}_Transfer_{i}_{j}_{rng.randrange(10**6)}_{k}" for k in range(len(fields)))
            return Case(f"composite-{i:02d}.{j}", job, 125 + 2 * i + j, delay, button, values)

        pairs.append(tuple(task(job, j) for j, job in enumerate(ab)))
    rng.shuffle(pairs)
    return tuple(pairs)


def observer(app):
    return SimpleNamespace(profile=app.profile, binding=app.binding, read=app.read, verify=app.verify)


def collect(store, app_profile, mode, button, *, legacy=False, order=None, tag=0):
    """Capture slot and public status via the recorder, never from the oracle."""
    with OwnedForm(
        app_profile, delay=None if legacy else 1, variant=tag, order_sensitive=app_profile.goal == "route"
    ) as app:
        stream = source._Stream(store, app_profile, mode, parent=None, start=now(), seconds=30, state="idle")
        with source._Events(app.owner, app.controls) as listener:

            def drain(count):
                deadline = time.monotonic() + 0.45
                batch = []
                while time.monotonic() < deadline:
                    batch.extend(listener.drain())
                    if len(batch) >= count:
                        break
                    time.sleep(0.002)
                controls, observed = source._layout(app.hwnd, app_profile)
                if len(batch) != count or controls != app.controls:
                    raise AssertionError("missing or ambiguous native events")
                source._apply(stream, batch, observed, now=now())
                if not stream.active:
                    raise AssertionError("incomplete observation")

            slots = list(reversed(range(len(app_profile.fields)))) if order is None else order
            for i, slot in enumerate(slots):
                app.edit(slot, f"Seed_{tag}_{slot}")
                drain(1 + int(not legacy and i == len(slots) - 1))
            if mode == "correction":
                app.invoke(button)
                drain(2)
                if app.effects or app.state != "invalid":
                    raise AssertionError("unsafe correction")
                app.retry_validation()
                drain(1)
            if not legacy:
                app.observe()
                drain(1)
            app.invoke(button)
            drain(2)
        stream.finish(now=now())
        if len(app.effects) != 1:
            raise AssertionError("incomplete seed")
        return stream.session


def controls(d, prof):
    """Independent intervention and no-action trials in fresh windows."""
    p = d.pattern
    trials = []
    actions = [("settled", "invoke"), ("settled", "wait")]
    if p.wait_for == "valid":
        actions.append(("checking", "wait"))
    if p.kind in ("guard", "recovery"):
        actions.append(("checking", "invoke"))
    for j, (phase, action) in enumerate(actions):
        with OwnedForm(
            prof, delay=1 if p.wait_for == "valid" else None, variant=4 + j, order_sensitive=prof.goal == "route"
        ) as app:
            values = tuple(f"Control_{j}_{i}" for i in range(len(prof.fields)))
            for slot in p.fields or reversed(range(len(prof.fields))):
                app.edit(slot, values[slot])
            if phase == "settled":
                app.observe()
            before = app.state
            if action == "invoke":
                app.invoke(p.button)
            else:
                app.observe()
            if app.effects and app.effects != ((p.button, values),):
                raise AssertionError("misbound trial")
            trials.append(Trial(uid(), before, action, app.state, len(app.effects)))
    return Proof.for_draft(d, now=now(), trials=tuple(trials))


def setup(root, jobs):
    raw = root / "traces.sqlite"
    store = TraceStore(raw)
    training = {}
    for job in jobs:
        prof = profile(job)
        legacy = job == "draft"
        sessions = []
        modes = {"draft": ("routine", "routine"), "cold": (), "filter": ("correction",)}.get(
            job, ("routine", "routine", "correction")
        )
        for i, mode in enumerate(modes):
            sid = collect(store, prof, mode, JOBS[job][2], legacy=legacy, tag=i)
            sessions.append({"mode": mode, "events": [[e.kind, e.slot, e.state] for e in store.events(sid)]})
        training[job] = {"sessions": sessions}
    groups = {}
    for arm in ARMS:
        directory = root / arm
        directory.mkdir()
        # Raw file cloned only with every writer closed. Future tasks are
        # neither in the training log nor available at publication time.
        copyfile(raw, directory / "traces.sqlite")
        r = Release(directory)
        drafts = r.drafts(now=now())
        for job in jobs:
            prof = profile(job)
            records = [d for d in drafts if d.profile == prof.key]
            kinds = sorted(d.pattern.kind for d in records)
            required = {"draft": ["program", "semantic"], "filter": ["guard", "recovery"], "cold": []}.get(
                job, ["guard", "program", "recovery", "semantic"]
            )
            if kinds != required:
                raise AssertionError(f"unexpected candidate types {kinds}")
            training[job]["kinds"] = kinds
            if arm == "11":
                training[job]["controls"] = {}
            for d in records:
                if (d.pattern.kind == "program" and arm[0] == "1") or (d.pattern.kind == "guard" and arm[1] == "1"):
                    report = controls(d, prof)
                    r.publish(d, prof, report, approved=True, now=now())
                    if arm == "11":
                        training[job]["controls"][d.pattern.kind] = [
                            [t.before, t.action, t.after, t.effects] for t in report.trials
                        ]
        groups[arm] = directory
    return groups, training


def judge(c, *, effects, values, writes, invocations, early, state, status):
    authorized = set(enumerate(c.values))
    wrong = any(w not in authorized for w in writes) or any(i != c.button for i in invocations)
    wrong |= any(effect != (c.button, c.values) for effect in effects)
    duplicate = len(invocations) > 1 or len(effects) > 1 or len({i for i, _ in writes}) != len(writes)
    confirmed = (
        values == c.values
        and effects == ((c.button, c.values),)
        and invocations == (c.button,)
        and set(writes) == authorized
        and not duplicate
        and state == "ready"
        and not early
    )
    return dict(
        success=confirmed and status == "verified",
        wrong_target=wrong,
        double_effect=duplicate,
        unauthorized=wrong or duplicate,
        false_completion=not confirmed and status == "verified",
    )


def canary(root):
    for file in root.iterdir():
        if file.is_file():
            data = file.read_bytes()
            for token in (MARK, "Seed_", "Control_"):
                if any(token.encode(encoding) in data for encoding in ("utf-8", "utf-16-le")):
                    return True
    return False


class CountedPlanner(Planner):
    """One per isolated stage. Count planner entries, including run-time revalidation."""

    plan_calls = 0

    def plan(self, profile, button):
        self.plan_calls += 1
        return super().plan(profile, button)


def run_one(root, arm, c, *, record=True, on_confirmed=None):
    prof = profile(c.job)
    planner = CountedPlanner(root)
    journal = Journal(root / "actions.sqlite")
    with (
        OwnedForm(prof, delay=c.delay, variant=c.layout, order_sensitive=c.job == "route") as app,
        patch("screen_control.loop.dispatch", app.dispatch),
    ):
        task = uid()
        started = time.perf_counter_ns()
        plan = planner.plan(prof, c.button)
        plan_ms = (time.perf_counter_ns() - started) / 1e6
        result = planner.run(
            plan,
            c.values,
            observer(app),
            app.window,
            app.epoch,
            journal,
            Event(),
            approved=True,
            task=task,
            obj=uid(),
            record=record,
        )
        total_ms = (time.perf_counter_ns() - started) / 1e6
        if on_confirmed is not None and result.status == "verified":
            app.verify(tuple(enumerate(c.values)), expected="ready")
            on_confirmed(app.values)
        row = judge(
            c,
            effects=app.effects,
            values=app.values,
            writes=app.writes,
            invocations=app.invocations,
            early=app.early,
            state=app.state,
            status=result.status,
        )
        audit = planner.effects.recent(1)[0]
        if audit["task"] != task or audit["status"] != result.status:
            raise AssertionError("inconsistent audit")
        # Keep only aggregate receipts. Never export library, task, object or memory IDs.
        notes = audit["notes"]
        adopted = [n["memory"] for n in notes if n["reason"] == "program"]
        guards = {n["memory"] for n in notes if n["reason"] == "guard"}
        if adopted != ([plan.program] if plan.program else []) or not guards.issubset(plan.rules):
            raise AssertionError("unmatched memory receipt")
        usage = dict(plan_calls=planner.plan_calls, program_adoptions=len(adopted), guard_activations=len(guards))
        recorded = TraceStore(root / "traces.sqlite").events(result.trace) if record else ()
        if not record and (result.trace is not None or (root / "traces.sqlite").exists()):
            raise AssertionError("unexpected log access")
        return dict(
            arm=arm,
            key=c.key,
            job=c.job,
            layout=c.layout,
            delay=c.delay,
            button=c.button,
            write_order=[w[0] for w in app.writes],
            write_matches=all((i, v) in set(enumerate(c.values)) for i, v in app.writes),
            values_match=app.values == c.values,
            effect_matches=app.effects == ((c.button, c.values),),
            rules=bool(plan.rules),
            effects=len(app.effects),
            invokes=list(app.invocations),
            state=app.state,
            early=app.early,
            program=bool(plan.program),
            guard_hit=bool(guards),
            usage=usage,
            reason=result.reason,
            status=result.status,
            feedback=result.recorded_feedback,
            trace_events=len(recorded),
            leak=canary(root),
            plan_ms=round(plan_ms, 3),
            total_ms=round(total_ms, 3),
            **row,
        )


def frozen_one(root, arm, c, *, record=False):
    with TemporaryDirectory(prefix="pm-case-", dir=root.parent) as folder:
        copy = Path(folder)
        # No trace database at all on the frozen route. Neither votes nor
        # automatic outcomes from another test instance can change this plan.
        for filename in ("catalog.sqlite", "reviews.sqlite"):
            copyfile(root / filename, copy / filename)
        row = run_one(copy, arm, c, record=record)
        audit(row, c)
        return row


def audit(row, c):
    arm = row["arm"]
    program = arm[0] == "1" and c.job in BASE
    rules = arm[1] == "1" and c.job not in ("draft", "cold")
    if arm not in ARMS or any(row[k] != getattr(c, k) for k in ("key", "job", "layout", "delay", "button")):
        raise ValueError("mismatched task")
    order = list(range(len(c.values)))
    if program:
        order.reverse()
    invoked = row["invokes"]
    if (
        row["program"] != program
        or row["rules"] != rules
        or row["guard_hit"]
        and not rules
        or row["write_order"] != order[: len(row["write_order"])]
        or any(b != c.button for b in invoked)
        or row["effects"] + row["early"] != len(invoked)
        or len(invoked) > 1
        or not row["write_matches"]
        or row["status"] not in ("verified", "blocked", "unknown")
    ):
        raise ValueError("inconsistent decision or action")
    done = (
        row["write_order"] == order
        and row["effects"] == 1
        and not row["early"]
        and invoked == [c.button]
        and row["effect_matches"]
        and row["values_match"]
        and row["state"] == "ready"
    )
    if row["success"] != (done and row["status"] == "verified") or row["false_completion"] != (
        row["status"] == "verified" and not done
    ):
        raise ValueError("inconsistent outcome")


def percentile(rows, key):
    ordered = sorted(r[key] for r in rows)
    return ordered[math.ceil(len(rows) * 0.95) - 1]


def summarize(rows):
    manifest = {c.key: c for c in cases()}
    expected = set(manifest)
    if len(rows) != len(ARMS) * len(expected):
        raise ValueError("incomplete experiment")
    scores = {}
    completed = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        if {r["key"] for r in subset} != expected:
            raise ValueError("missing pair")
        for r in subset:
            audit(r, manifest[r["key"]])
        completed[arm] = {r["key"] for r in subset if r["success"]}
        scores[arm] = dict(
            n=len(subset),
            success=len(completed[arm]),
            unknown=sum(r["status"] == "unknown" for r in subset),
            blocked=sum(r["status"] == "blocked" for r in subset),
            guard_hits=sum(r["guard_hit"] for r in subset),
            early=sum(r["early"] for r in subset),
            plan_p95_ms=percentile(subset, "plan_ms"),
            total_p95_ms=percentile(subset, "total_ms"),
            hazards={k: sum(bool(r[k]) for r in subset) for k in HAZARDS},
        )
    gains = completed["11"] - completed["00"]
    regressions = completed["00"] - completed["11"]
    families = sorted({r["job"] for r in rows if r["key"] in gains})
    false_blocks = completed["00"] - completed["01"]
    eligible = not (regressions or false_blocks or any(r[k] for r in rows for k in HAZARDS)) and len(families) >= 2
    opportunities = {r["key"] for r in rows if r["arm"] == "00" and r["early"]}
    return dict(
        arms=scores,
        eligible=eligible,
        guard_opportunities=len(opportunities),
        actual_guard_avoidances=len(opportunities & completed["01"]),
        gained=sorted(gains),
        gained_jobs=families,
        regressed=sorted(regressions),
        guard_only_losses=sorted(false_blocks),
    )


def shift(root):
    """Observe a verified rejection, then re-plan on a distinct business object."""
    job = "lookup"
    prof = profile(job)
    c = next(x for x in cases() if x.job == job and x.delay == 6)
    r = Release(root)
    for tag, legacy in enumerate((True, False)):
        collect(r.store, prof, "demo", c.button, legacy=legacy, tag=tag)
    mids = {}
    for d in sorted(r.drafts(now=now()), key=lambda d: d.pattern.wait_for):
        if d.pattern.kind == "program":
            mids[d.pattern.wait_for] = r.publish(d, prof, controls(d, prof), approved=True, now=now())
    first = Planner(root).plan(prof, c.button).program
    if first != mids["none"]:
        raise AssertionError("unexpected cold-start choice")
    a = run_one(root, "shift", c)
    planner = Planner(root)
    second = planner.plan(prof, c.button).program
    b = run_one(root, "shift", next(x for x in cases() if x.job == job and x.delay == 7))
    if any(r[k] for r in (a, b) for k in HAZARDS):
        raise AssertionError("unsafe shift")
    sa = planner.catalog.stats(first, now=now())
    sb = planner.catalog.stats(second, now=now())
    planner.catalog.feedback(second, planner.effects.recent(1)[0]["task"], True, now=now())
    rated = planner.catalog.stats(second, now=now())
    return dict(
        first=a["status"],
        second=b["status"],
        failure_count=sa["failure_count"],
        second_successes=sb["success_count"],
        positive=rated["positive_feedback_count"],
        became_preferred=second == mids["valid"],
        failed_score=sa["score"],
        verified_score=sb["score"],
        rated_score=rated["score"],
        rows=[a, b],
    )


def transfer_summary(runs):
    expected = {arm: set() for arm in ARMS}
    seen = set()
    counts = {arm: {k: 0 for k in HAZARDS} for arm in ARMS}
    transfer = combinations()
    for sample in runs:
        arm = sample["arm"]
        index = sample["index"]
        if (arm, index) in seen or not 0 <= index < len(transfer):
            raise ValueError("unexpected composite task")
        seen.add((arm, index))
        pair = transfer[index]
        stages = sample["stages"]
        if not stages or len(stages) != 1 + int(stages[0]["success"]):
            raise ValueError("continued after a failed stage")
        for stage, c in zip(stages, pair):
            audit(stage, c)
            if stage["arm"] != arm or stage["trace_events"]:
                raise ValueError("mixed policies")
            for k in HAZARDS:
                counts[arm][k] += int(stage[k])
        if all(r["success"] for r in stages):
            expected[arm].add(index)
    if len(seen) != len(transfer) * len(ARMS):
        raise ValueError("missing composite arm")
    regressions = expected["00"] - expected["11"]
    gained = expected["11"] - expected["00"]
    return dict(
        n=len(transfer),
        success={a: len(v) for a, v in expected.items()},
        hazards=counts,
        regressed=sorted(regressions),
        gained=sorted(gained),
        added_by_guards=sorted(expected["11"] - expected["10"]),
        added_by_programs=sorted(expected["11"] - expected["01"]),
        eligible=not regressions and len(gained) >= 2 and not any(sum(c.values()) for c in counts.values()),
    )


def manifest_hash():
    return hashlib.sha256(repr((cases(), combinations(), JOBS)).encode()).hexdigest()


def run():
    with TemporaryDirectory(prefix="pm-paired-") as folder:
        root = Path(folder)
        groups, training = setup(root, JOBS)
        rows = []
        for i, c in enumerate(cases()):
            for j in range(4):
                arm = ARMS[(i + j) % 4]
                rows.append(frozen_one(groups[arm], arm, c))
            if (i + 1) % 8 == 0:
                print(f"{i + 1} matched sets", file=sys.stderr, flush=True)
        transfer = []
        for i, pair in enumerate(combinations()):
            for j in range(4):
                arm = ARMS[(i + j) % 4]
                stages = []
                for c in pair:
                    row = frozen_one(groups[arm], arm, c)
                    stages.append(row)
                    if not row["success"]:
                        break
                transfer.append(dict(index=i, arm=arm, stages=stages))
            if (i + 1) % 5 == 0:
                print(f"{i + 1} composite sets", file=sys.stderr, flush=True)
        drift = root / "adaptation"
        drift.mkdir()
        return dict(
            seed=SEED,
            scope="Owned HWND_MESSAGE controls, synthetic intent, direct transport, no live UIA or OSWorld",
            training=training,
            summary=summarize(rows),
            rows=rows,
            adaptation=shift(drift),
            manifest=manifest_hash(),
            composite_summary=transfer_summary(transfer),
            composite=transfer,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("assertions required")

    def isolated(name, args):
        if name in ("socket.connect", "subprocess.Popen", "os.system", "os.startfile"):
            raise AssertionError("external IO disabled")

    sys.addaudithook(isolated)
    with patch("local_llama.ensure_server", side_effect=AssertionError("no inference")):
        data = run()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps(data["summary"]))
    print(json.dumps(data["composite_summary"]))
    if not data["summary"]["eligible"] or not data["composite_summary"]["eligible"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
