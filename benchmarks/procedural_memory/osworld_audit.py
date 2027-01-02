"""Offline audit of the shipped kit, controlled fixtures and archived Lite trials.

Run against trusted local sources only. No desktop, model, guest or remote calls.
Use a new output path. IDs from the public schedule stay on the evaluator side.
"""

import argparse
import ast
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import time_ns
from types import SimpleNamespace
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ARMS = ("00", "10", "01", "11")
COHORTS = ("initial", "observation", "feedback", "route", "route2", "route3", "recover", "visible")


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def jobs():
    # Only read literal fixture definitions. Do not import the native benchmark.
    tree = ast.parse((HERE / "paired.py").read_text(encoding="utf-8"))
    data = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "JOBS":
            data = ast.literal_eval(node.value)
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "JOBS.update"
        ):
            data.update(ast.literal_eval(node.value.args[0]))
    check(len(data) == 6, "unknown fixture schema")
    return data


def replay(root, training):
    from skydive_pm.advice import Advisor, Binding, Facts
    from skydive_pm.contract import Profile, STATES
    from skydive_pm.release import Proof, Release, Trial

    release = Release(root)
    now = time_ns() // 1_000_000
    schema = jobs()
    profiles = {}
    for job, item in training.items():
        fields, buttons, _ = schema[job]
        profile = Profile("fixture.exe/form", "v1", job, fields, buttons, {s: s.title() for s in STATES[:-1]})
        profiles[job] = profile
        for session in item["sessions"]:
            sid = release.store.start(profile, session["mode"], consent=True, now=now)
            for seq, event in enumerate(session["events"], 1):
                release.store.append(sid, seq, *event, now=now)
            release.store.finish(sid, now=now)
    drafts = release.drafts(now=now)
    for job, item in training.items():
        profile = profiles[job]
        found = {d.pattern.kind: d for d in drafts if d.profile == profile.key}
        check(sorted(found) == item["kinds"], "fixture draft drift")
        # Rebind *synthetic* historical controls to temporary IDs, never to a live library.
        for kind, controls in item["controls"].items():
            draft = found[kind]
            proof = Proof.for_draft(draft, now=now, trials=tuple(Trial(uuid4().hex, *x) for x in controls))
            release.publish(draft, profile, proof, approved=True, now=now)
    bindings = tuple(Binding(j, p, schema[j][2], 1) for j, p in profiles.items())
    advisor = Advisor(root, library_id=release.catalog.identity(), bindings=bindings)
    result = {}
    facts = {}
    for job, profile in profiles.items():
        facts[job] = Facts(profile.key, True, True, True, True, True)
        hint = advisor.suggest(job, facts[job])
        result[job] = dict(
            kind=hint.kind,
            reason=hint.reason,
            guards_out=len(hint.guards),
            guards_in_catalog=len(release.catalog.guards(profile.key, schema[job][2])),
        )
    check(not (root / "effects.sqlite").exists(), "unexpected effects log")
    return result, advisor, facts["lookup"]


def protocol(advisor, facts):
    import test_verified_adapter as harness
    from skydive_pm.freefall_bridge import suggest

    frame = SimpleNamespace(t=1)
    session = SimpleNamespace(
        mode="dry-run",
        target_app="fixture",
        platform="windows",
        capture_mode="app",
        ring=SimpleNamespace(newest=lambda: frame),
        frame_hold=lambda f: None,
        closing=False,
        stopping=False,
        fresh_after=None,
    )
    proposal = suggest(session, advisor, "lookup", facts, enabled=True)
    check(proposal.kind == "PROPOSE", "positive control failed")
    session.platform = "ubuntu"
    stop = suggest(session, advisor, "lookup", facts, enabled=True)
    check(stop.kind == "STOP" and stop.reason == "session_unavailable", "platform gate drift")
    results = {}
    for name, action in (("advice", proposal), ("serialized", asdict(proposal)), ("control", harness.DONE)):
        env = harness.Fake()
        record = harness.run(env, action)
        results[name] = dict(status=record["status"], steps=record["steps"], evaluations=env.calls.count("evaluate"))
        expected = ("scored", 1, 1) if name == "control" else ("policy_error", 0, 0)
        check(tuple(results[name].values()) == expected, "protocol drift")
    return dict(synthetic_windows=proposal.kind, synthetic_ubuntu=stop.reason, mock_episode=results)


def compare(rows, length, profiles, expected):
    cases = {}
    for row in rows:
        key = row["key"] if length == 1 else row["index"]
        stages = [row] if length == 1 else row["stages"]
        arms = cases.setdefault(key, {})
        check(row["arm"] in ARMS and row["arm"] not in arms, "unpaired fixture")
        check(0 < len(stages) <= length and all(s["arm"] == row["arm"] for s in stages), "invalid stages")
        arms[row["arm"]] = stages
    counts = Counter()
    proposal_counts = Counter()
    misses = Counter()
    guard_only_used = 0
    for arms in cases.values():
        check(set(arms) == set(ARMS), "missing comparison")
        reference = arms["11"]
        check(len(reference) == length and all(s["success"] is True for s in reference), "incomplete reference")
        for stages in arms.values():
            check([s["key"] for s in stages] == [s["key"] for s in reference[: len(stages)]], "different tasks")
        outcome = "".join(str(int(len(arms[a]) == length and all(s["success"] is True for s in arms[a]))) for a in ARMS)
        counts[outcome] += 1
        proposal_counts[sum(profiles[s["job"]]["kind"] == "PROPOSE" for s in reference)] += 1
        misses.update(s["job"] for s in reference if profiles[s["job"]]["kind"] != "PROPOSE")
        guard_only_used += int(any(not s["program"] and s["guard_hit"] for s in reference))
    successes = {a: sum(n for mask, n in counts.items() if mask[i] == "1") for i, a in enumerate(ARMS)}
    check(successes == expected, "score summary drift")
    return dict(
        n=len(cases),
        successes=successes,
        masks=dict(sorted(counts.items())),
        all_stages_have_default_proposals=proposal_counts[length],
        some_but_not_all=len(cases) - proposal_counts[length] - proposal_counts[0],
        no_proposal=proposal_counts[0],
        proposals_per_case=dict(sorted(proposal_counts.items())),
        missing_stages_by_job=dict(sorted(misses.items())),
        chains_using_guard_without_program=guard_only_used,
    )


def lite(path):
    result = []
    identities = None
    types = []
    for label in COHORTS:
        folder = path / ("lite-evidence" if label == "initial" else f"contrast-evidence/{label}")
        summary = read(folder / "summary.json")
        raw = (folder / "trials.jsonl").read_bytes().replace(b"\r\n", b"\n")
        check(sha256(raw).hexdigest() == summary["trials_sha256"], "trial digest mismatch")
        check(
            summary["dataset"] == "lite.osworld" and summary["max_steps"] == 8 and summary["dry_run"] is False,
            "incompatible Lite evidence",
        )
        rows = list(map(json.loads, raw.splitlines()))
        ids = [r["id"] for r in rows]
        identities = identities or ids
        check(ids == identities and len(set(ids)) == len(rows) == 2, "cohort drift")
        for row in rows:
            episodes = row["episodes"]
            check([e["mode"] for e in episodes] == ["noop", "oracle", "agent"], "unexpected phases")
            check(
                [e["reward"] for e in episodes[:2]] == [0, 1]
                and all(e["status"] == "ok" and "cleanup_error" not in e for e in episodes[:2]),
                "calibration failed",
            )
            agent = episodes[-1]
            scored = row["status"] == "scored"
            check(scored == (row["reward"] is not None), "missing terminal flag")
            if scored:
                check(
                    agent["status"] == "ok" and "cleanup_error" not in agent and agent["reward"] == row["reward"],
                    "unverified score",
                )
            app = row["id"][len("osworld_") :].rsplit("_", 1)[0]
            steps = [a["kind"] for a in agent["actions"]]
            result.append(
                dict(
                    group=label,
                    app=app,
                    status=row["status"],
                    reward=row["reward"],
                    steps=len(steps),
                    clicks=steps.count("click"),
                    truncated=agent.get("truncated"),
                )
            )
            if scored and app == "vs_code":
                types.extend(
                    e["next_view"]["changed"]
                    for e in row.get("decisions", [])
                    if e["selected"] == "type" and e.get("next_view") is not None
                )
        if label == "visible":
            events = [e for row in rows for e in row["decisions"]]
            labels = Counter(e["readback"] for e in events)
            clicks = [e for e in events if e["selected"] == "left_click" and e["next_view"] is not None]
            visible = dict(
                readbacks=dict(labels),
                focus_signals=sum(e["focus"] for e in events),
                observable_clicks=len(clicks),
                unchanged_clicks=sum(e["next_view"]["changed"] == 0 for e in clicks),
            )
    return dict(episodes=result, visible=visible, typed_next_rgb_changes=types), identities


def pilot(schedule, identities, output):
    """Evaluator side only. Fixed per-domain sampling, no task answers, observations or outcomes."""
    orders = ("ABDC", "BCAD", "CDBA", "DACB")
    omit = [s[len("osworld_") :].rsplit("_", 1) for s in identities]
    rows = []
    for app, ids in sorted(schedule.items()):
        pool = [k for k in ids if not any(app == name and k.startswith(prefix) for name, prefix in omit)]

        def rank(task, app=app):
            return sha256(f"T015-v1/{app}/{task}".encode()).digest()

        for task in sorted(pool, key=rank)[:3]:
            rows.append((app, task, orders[len(rows) % 4]))
    check(len(rows) == 30 and len(set(r[1] for r in rows)) == 30, "invalid pilot")
    with output.open("x", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows([("domain", "task_id", "arm_order"), *rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=Path, required=True, help="trusted Open-SkyDrive checkout with decision_studies")
    parser.add_argument("--kit", type=Path, required=True, help="trusted skydive_pm source ZIP")
    parser.add_argument("--manifest", type=Path, required=True, help="pinned public test_nogdrive JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, help="optional new CSV for the evaluator only")
    args = parser.parse_args()
    studies = args.host.resolve() / "benchmarks/decision_studies"
    base = studies / "osworld-verified"
    sys.path[:0] = [str(args.kit.resolve()), str(base), str(studies / "osworld-perception")]
    import check_cards
    import skydive_pm

    check(str(args.kit.resolve()) in skydive_pm.__file__, "not running the shipped ZIP")
    schedule = read(args.manifest)
    check_cards.tasks(schedule)
    archive, identities = lite(base)
    overlap = {}
    for name in identities:
        app, prefix = name[len("osworld_") :].rsplit("_", 1)
        overlap[app] = sum(key.startswith(prefix) for key in schedule[app])
    paired = read(HERE / "results/paired.json")
    chains = read(HERE / "results/transfer.json")
    with TemporaryDirectory() as folder:
        profiles, advisor, facts = replay(Path(folder), paired["training"])
        probe = protocol(advisor, facts)
    controlled = [
        compare(paired["rows"], 1, profiles, {a: v["success"] for a, v in paired["summary"]["arms"].items()}),
        compare(paired["composite"], 2, profiles, paired["composite_summary"]["success"]),
        compare(chains["runs"], 3, profiles, chains["summary"]["success"]),
    ]
    report = dict(
        scope="archived outcomes, synthetic advice and mock protocol only; no new OSWorld rewards",
        kit_sha256=sha256(args.kit.read_bytes()).hexdigest(),
        manifest_revision=check_cards.REV,
        manifest_sha256=check_cards.TASK_SHA,
        domains={k: len(v) for k, v in sorted(schedule.items())},
        lite_id_prefix_matches=overlap,
        lite=archive,
        fixture_arm_order=ARMS,
        controlled=controlled,
        default_advice=profiles,
        protocol=probe,
    )
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    if args.pilot:
        pilot(schedule, identities, args.pilot)


if __name__ == "__main__":
    main()
