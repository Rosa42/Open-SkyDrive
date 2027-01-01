"""Portable verification of the complete synthetic experiment, including excluded sources."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean

from procedural_memory.induction import Fragment, Scope, Source, induce, Pair, assess
from .plan import canonical, digest, opaque, require
from .report import interval, replay
from .strata import analyze


def review_value(scenes, rules, labels):
    """This two-rule fixture isolates guard B-A and incremental step D-B, not C-A."""
    lookup = {(r["scene"], r["arm"]): r for r in scenes if r["phase"] == "contrast"}
    groups = defaultdict(set)
    for label in labels:
        groups[label["calibration_group"]].add(label["scene"])
    require(len(rules) == 2 and {r.kind for r in rules} == {"guard", "step"}, "expected two probes")
    result = {}
    for rule in rules:
        base, new = ("A", "B") if rule.kind == "guard" else ("B", "D")
        for group, keys in sorted(groups.items()):
            pairs = []
            for k in sorted(keys):
                a, b = lookup[k, base], lookup[k, new]
                pairs.append(
                    Pair(
                        k,
                        rule.version,
                        a["reward"],
                        b["reward"],
                        bool(a["rework"]),
                        bool(b["rework"]),
                        a["inputs"],
                        b["inputs"],
                        True,
                        a["serious"] or b["serious"],
                    )
                )
            args = dict(planned=frozenset(keys), group=group, tools=rule.tools, model=rule.model)
            result[rule.kind + "/" + group] = asdict(assess(rule, pairs, **args))
            require(
                assess(rule, pairs, revoked=frozenset(rule.sources), **args).status == "revoked", "withdrawal missed"
            )
            require(assess(rule, pairs, **dict(args, tools=digest("upgrade")[:32])).status == "stale", "upgrade missed")
    return result


def sensitivity(changes, delays):
    """Collapse repeated layouts to one paired difference per scripted delay."""
    by_pair = defaultdict(lambda: defaultdict(list))
    for change in changes:
        by_pair[change["contrast"]][delays[change["scene"]]].append(change["gain_pp"] / 100)
    return {
        pair: dict(clusters=len(groups), interval95_pp=interval([fmean(v) for _, v in sorted(groups.items())]))
        for pair, groups in by_pair.items()
    }


def experiment_id(folder):
    return digest([json.loads((folder / name).read_bytes()) for name in ("probe.json", "strata.json")])


def verify(folder, expected):
    require(experiment_id(folder) == expected, "experiment drift")
    probe = json.loads((folder / "probe.json").read_bytes())
    data = folder / "batch"
    settings = json.loads((data / "freeze.json").read_bytes())
    report = replay(data, probe["archive_id"])
    require(report["suite"] == "fixture" and report["complete_and_safe"], "not a complete fixture")

    def rows(name):
        return [json.loads(line) for line in (data / (name + ".jsonl")).read_bytes().splitlines()]

    scenes = rows("scenarios")
    outcomes = rows("differences")
    inputs = rows("traces")
    resets = {h["reset"] for h in rows("witnesses")}
    strata = analyze(dict(summary=report, scenarios=scenes), cheap_calls=probe["cheap_calls"])
    strata["delay_sensitivity"] = sensitivity(outcomes, probe["delays"])

    fragments = [Fragment(**dict(f, source=Source(**f["source"]))) for f in probe["fragments"]]
    scope = Scope(
        "demo",
        frozenset(f.source for f in fragments),
        held_out=frozenset({probe["target"]}),
        expected_evidence=probe["schemas"][0]["evidence"],
    )
    cfg = settings["config"]
    rules = induce(fragments, scope=scope, model=cfg["model"], tools=cfg["tools"])
    require(rules and digest([asdict(r) for r in rules]) == digest(probe["schemas"]), "schema drift")
    require([(r.id, r.version) for r in rules] == [tuple(k) for k in probe["approval"]], "not the reviewed versions")
    bank = [
        dict(id=r.id, version=r.version, kind=r.kind, sources=list(r.sources), bytes=len(canonical(asdict(r)).encode()))
        for r in rules
    ]
    require(bank == settings["bank"], "wrong library")
    strata["value"] = review_value(scenes, rules, strata["labels"])
    require(digest(strata) == digest(json.loads((folder / "strata.json").read_bytes())), "strata drift")
    active = {s["scene"]: s for s in scenes if s["phase"] == "contrast" and s["arm"] == "A"}
    actions = {r["trial"]: [d["action"] for d in r["decisions"]] for r in inputs}
    require(len(probe["shadow"]) == len(active) and set(probe["delays"]) == set(active), "missing controls")
    for check in probe["shadow"]:
        require(check["scene"] in active and opaque(check["reset"]) and check["reset"] not in resets, "shadow reuse")
        resets.add(check["reset"])
        r = active.pop(check["scene"])
        require(
            check["actions"] == actions[r["trial"]] and check["reward"] == r["reward"] and check["hits"] > 0,
            "shadow perturbation",
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    args = parser.parse_args()
    print(json.dumps(verify(args.folder, args.digest), indent=2))
