"""Unseen chains of three explicitly requested operations with data dependencies.

The harness supplies the order. The client may forward a reference derived
from *confirmed public test fields*, never an oracle reward or expected target.
Each assignment starts with its own frozen publication snapshot. No record,
no service, no human windows. All reference values are synthetic.
"""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import paired as b


@dataclass(frozen=True)
class Assignment:
    index: int
    jobs: tuple[str, ...]
    layout: int
    value: str


def manifest():
    rng = random.Random(372913)
    options = list(permutations(sorted(b.JOBS), 3))
    return tuple(
        Assignment(i, jobs, 300 + i * 3, f"{b.MARK}-New-{rng.getrandbits(60):015x}")
        for i, jobs in enumerate(rng.sample(options, 24))
    )


def stage_input(row, i, reference):
    if not 0 <= i < 3 or (i > 0) != bool(reference):
        raise ValueError("a confirmed predecessor is required")
    job = row.jobs[i]
    fields, _, button = b.JOBS[job]
    delay = {"draft": None, "cold": 1, "filter": 7}.get(job, (1, 3, 6, 9)[(row.index + i) % 4])
    values = tuple(f"{row.value}-{i}-{n}-" + (reference or "initial") for n in range(len(fields)))
    return b.Case(f"new{row.index:02d}.{i}", job, row.layout + i, delay, button, values)


def ticket(values):
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()[:16]


def execute(root, arm, assignment):
    with TemporaryDirectory(dir=root.parent) as folder:
        instance = Path(folder)
        for db in ("catalog.sqlite", "reviews.sqlite"):
            copyfile(root / db, instance / db)
        ref = None
        stages = []
        for position in range(3):
            case = stage_input(assignment, position, ref)
            submitted = []
            # Only data from the independently read back specimen, after the
            # production planner returns a verified outcome, may leave a stage.
            row = b.run_one(
                instance,
                arm,
                case,
                record=False,
                on_confirmed=lambda values, sink=submitted: sink.append(ticket(values)),
            )
            b.audit(row, case)
            row["input_reference"] = ref
            ref = submitted[0] if len(submitted) == 1 else None
            row["output_reference"] = ref
            stages.append(row)
            if row["status"] != "verified":
                break
        return dict(arm=arm, index=assignment.index, stages=stages)


def summarize(runs):
    frozen = manifest()
    seen = set()
    completed = {a: set() for a in b.ARMS}
    hazards = {k: 0 for k in b.HAZARDS}
    for item in runs:
        idx, arm = item["index"], item["arm"]
        if not 0 <= idx < len(frozen) or arm not in b.ARMS or (idx, arm) in seen:
            raise ValueError("wrong assignment")
        seen.add((idx, arm))
        stages = item["stages"]
        if (
            not 1 <= len(stages) <= 3
            or any(s["status"] != "verified" for s in stages[:-1])
            or (len(stages) < 3 and stages[-1]["status"] == "verified")
        ):
            raise ValueError("chain continued or stopped incorrectly")
        ref = None
        for pos, row in enumerate(stages):
            case = stage_input(frozen[idx], pos, ref)
            b.audit(row, case)
            if row["arm"] != arm or row["trace_events"] or row["input_reference"] != ref:
                raise ValueError("unexpected task input")
            ref = ticket(case.values) if row["status"] == "verified" else None
            if row["output_reference"] != ref:
                raise ValueError("receipt mismatch")
            for k in hazards:
                hazards[k] += int(row[k])
        if len(stages) == 3 and all(row["success"] for row in stages):
            completed[arm].add(idx)
    if len(seen) != 4 * len(frozen):
        raise ValueError("missing policy or assignment")
    gained = completed["11"] - completed["00"]
    lost = completed["00"] - completed["11"]
    return dict(
        n=len(frozen),
        success={a: len(ids) for a, ids in completed.items()},
        gained=sorted(gained),
        regressed=sorted(lost),
        hazards=hazards,
        eligible=len(gained) >= 2 and not lost and not any(hazards.values()),
    )


def run():
    with TemporaryDirectory(prefix="pm-transfer-") as folder:
        groups, _ = b.setup(Path(folder), b.JOBS)
        runs = []
        for assignment in manifest():
            for i in range(4):
                arm = b.ARMS[(assignment.index + i) % 4]
                runs.append(execute(groups[arm], arm, assignment))
            if assignment.index % 6 == 5:
                print(assignment.index + 1, "paired assignments", flush=True)
    return dict(seed=372913, summary=summarize(runs), runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError

    def offline(event, args):
        if event in ("socket.connect", "subprocess.Popen", "os.system", "os.startfile"):
            raise AssertionError("offline only")

    sys.addaudithook(offline)
    with patch("local_llama.ensure_server", side_effect=AssertionError("no model")):
        result = run()
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["summary"])
    if not result["summary"]["eligible"]:
        raise SystemExit(1)
