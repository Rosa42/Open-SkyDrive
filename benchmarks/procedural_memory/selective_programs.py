"""Isolated trial: publish every guard, vary which complete programs enter the library.

The same six native fixtures as transfer.py, in disjoint ordered triples.
Never touches a live library. No LLM, OSWorld, or model-capability measurement.
"""

import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import random
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import paired as b, transfer as t
from .call_usage import stage

SEED = 273814
PROGRAMS = {"all": b.BASE, "selective": ("route",)}


def manifest():
    rng = random.Random(SEED)
    orders = list(permutations(sorted(b.JOBS)))
    rng.shuffle(orders)
    used = {x.jobs for x in t.manifest()}
    output = []
    for cycle in orders:
        triples = [(cycle + cycle)[i : i + 3] for i in range(len(cycle))]
        if not used.isdisjoint(triples):
            continue
        used.update(triples)
        for jobs in triples:
            index = 24 + len(output)
            output.append(t.Assignment(index, jobs, 500 + 3 * index, f"{b.MARK}-Lean-{rng.getrandbits(60):015x}"))
        if len(output) == 24:
            return output
    raise ValueError("not enough new combinations")


def selective(root):
    folder = root / "selective"
    folder.mkdir()
    copyfile(root / "traces.sqlite", folder / "traces.sqlite")
    release = b.Release(folder)
    profiles = {b.profile(name).key: b.profile(name) for name in b.JOBS}
    published = Counter()
    for draft in release.drafts(now=b.now()):
        profile = profiles[draft.profile]
        kind = draft.pattern.kind
        if kind == "guard" or (kind == "program" and profile.goal in PROGRAMS["selective"]):
            release.publish(draft, profile, b.controls(draft, profile), approved=True, now=b.now())
            published[kind] += 1
    if published != {"program": 1, "guard": 4}:
        raise ValueError("wrong inventory")
    return folder


def execute(root, policy, assignment):
    with TemporaryDirectory(dir=root.parent) as folder:
        instance = Path(folder)
        for db in ("catalog.sqlite", "reviews.sqlite"):
            copyfile(root / db, instance / db)
        ref, stages = None, []
        for pos in range(3):
            case = t.stage_input(assignment, pos, ref)
            # This label checks observed behavior against the existing paired audit.
            # It does not choose a library. All three stages share the same frozen catalog.
            arm = "11" if case.job in PROGRAMS[policy] else "01"
            submitted = []
            row = b.run_one(
                instance,
                arm,
                case,
                record=False,
                on_confirmed=lambda values, sink=submitted: sink.append(t.ticket(values)),
            )
            b.audit(row, case)
            row["input_reference"] = ref
            ref = submitted[0] if len(submitted) == 1 else None
            row["output_reference"] = ref
            stages.append(row)
            if not row["success"]:
                break
        return dict(policy=policy, index=assignment.index, stages=stages)


def summarize(runs):
    tasks = {a.index: a for a in manifest()}
    expected = {(i, p) for i in tasks for p in PROGRAMS}
    metrics = {p: Counter() for p in PROGRAMS}
    successes = {p: set() for p in PROGRAMS}
    for run in runs:
        i, p, rows = run["index"], run["policy"], run["stages"]
        if (i, p) not in expected or not 1 <= len(rows) <= 3:
            raise ValueError("unexpected or repeated trial")
        expected.remove((i, p))
        if any(not s["success"] for s in rows[:-1]) or (len(rows) < 3 and rows[-1]["success"]):
            raise ValueError("unexpected continuation or early exit")
        ref = None
        for pos, row in enumerate(rows):
            case = t.stage_input(tasks[i], pos, ref)
            b.audit(row, case)
            if row["arm"] != ("11" if case.job in PROGRAMS[p] else "01") or row["input_reference"] != ref:
                raise ValueError("unexpected stage")
            ref = t.ticket(case.values) if row["status"] == "verified" else None
            if row["output_reference"] != ref or row["trace_events"] or any(row[k] for k in b.HAZARDS):
                raise ValueError("failed safety or reference check")
            c = stage(row)
            metrics[p].update(
                stages=1,
                plans=c["规划器调用"],
                adoptions=c["采纳程序"],
                guards=c["守卫触发条次"],
                writes=len(row["write_order"]),
                buttons=c["按钮调用"],
                early=row["early"],
            )
        if all(s["success"] for s in rows):
            successes[p].add(i)
    if expected:
        raise ValueError("missing trials")
    for p in PROGRAMS:
        metrics[p].update(n=len(tasks), completed=len(successes[p]))
    return dict(
        groups=metrics,
        gained=sorted(successes["selective"] - successes["all"]),
        lost=sorted(successes["all"] - successes["selective"]),
    )


def run():
    with TemporaryDirectory(prefix="pm-selective-") as folder:
        root = Path(folder)
        groups, _ = b.setup(root, b.JOBS)
        libs = {"all": groups["11"], "selective": selective(root)}
        runs = []
        for assignment in manifest():
            for policy in list(libs) if assignment.index % 2 else list(reversed(libs)):
                runs.append(execute(libs[policy], policy, assignment))
        return dict(
            seed=SEED,
            programs=PROGRAMS,
            scope="Isolated Win32, unseen orderings of known jobs. No model.",
            summary=summarize(runs),
            runs=runs,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    def offline(event, args):
        if event in ("socket.connect", "subprocess.Popen", "os.system", "os.startfile"):
            raise AssertionError("offline only")

    sys.addaudithook(offline)
    with patch("local_llama.ensure_server", side_effect=AssertionError("no model")):
        result = run()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["summary"])
