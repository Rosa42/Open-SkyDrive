"""Optional bridge to the existing OSD-Bench smoke suite in a separate local installation."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image

import owl_policy
import owl
import effect_trace
import progress_feedback
from route_hint import Route, local_plan

ROOT = Path(__file__).resolve().parents[3]
COHORT = "6b058d4c6e9dd6b112f7a976ebe2ec819a9b4a3e489032dbb4805a3953ae7bf4"
STEPS = 8


def run_plan(desktop, ids, steps, make_policy, journal):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("invalid schedule")
    rows = []
    for task in ids:
        # Neither the task name nor the evaluator passes to the policy.
        decide = make_policy()
        row = desktop.evaluate(task, True, steps, decide)
        if isinstance(decide, owl_policy.Policy):
            row["decisions"] = decide.trace.events
            if row["status"] == "policy_error":
                row["failed_stage"] = decide.stage
        if isinstance(decide, Route):
            row["planning"] = decide.summary
        journal.append(row)
        rows.append(row)
        print("status", row["status"], "reward", row["reward"], flush=True)
        if row["status"] != "scored" or any(e.get("cleanup_error") for e in row["episodes"]):
            rows.extend(dict(id=k, status="not_started", reward=None) for k in ids[len(rows):])
            break
    return desktop.aggregate(rows), rows


def plan(desktop, report):
    for name, rev in (("cua-lite", desktop.CUA), ("osworld-v1", desktop.OSWORLD)):
        path = report.LAB / name
        if report.revision(path) != rev or subprocess.run(
            ["git", "-C", str(path), "diff", "--quiet", "HEAD", "--"], timeout=30
        ).returncode:
            raise ValueError("wrong Lite installation")
    digest, tasks = desktop.run("smoke", STEPS, owl.ALIAS, dry=True)
    if (
        digest["cohort"] != COHORT or len(tasks) != 2 or not all(t["oracle"] is True for t in tasks)
        or digest["max_steps"] != STEPS
    ):
        raise ValueError("expected the pinned pair of self-contained tasks")
    names = [t["id"] for t in tasks]
    if report.digest(names) != COHORT:
        raise ValueError("task mismatch")
    sources = [Path(x.__file__) for x in (desktop, report, owl, owl_policy, effect_trace, progress_feedback)] + [
        ROOT / "benchmarks/desktop/lite_worker.py", Path(__file__), Path(__file__).with_name("verified_adapter.py")
    ]
    digest["sources"] = {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    return digest, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    arm = parser.add_mutually_exclusive_group()
    arm.add_argument("--feedback", action="store_true", help="Expose prior screen changes and remaining budget")
    arm.add_argument("--route", action="store_true", help="Plan text once before loading the vision model")
    arm.add_argument("--recover", action="store_true", help="Plan once and recheck one repeated decision")
    arm.add_argument("--visible", action="store_true", help="Replan from current labels and earlier predictions")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from benchmarks.desktop import desktop, report

    digest, ids = plan(desktop, report)
    digest["feedback"] = args.feedback
    digest["route"] = args.route or args.recover
    digest["recover"] = args.recover
    digest["visible"] = args.visible
    policy_class = Route
    if digest["route"] or args.visible:
        from semantic_perception import isolated_qwen, local_planner
        import route_hint
        import local_llama
        from adaptive import broker

        modules = [route_hint, isolated_qwen, local_planner, broker, local_llama]
        if args.recover:
            import recovery

            modules.append(recovery)
            policy_class = recovery.Recovery
        if args.visible:
            import visible_policy
            import visual_delta
            import ocr_capture
            from screen_control import scene, worker

            modules.extend([visible_policy, visual_delta, ocr_capture, scene, worker])
            path = worker.ocr_paths()[1]
            digest["sources"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        for module in modules:
            path = Path(module.__file__)
            digest["sources"][path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        with local_llama.MODEL.open("rb") as f:
            digest["planner_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    if args.check_only:
        print(digest["cohort"], digest["metrics"]["listed"])
        return 0
    journal = report.Journal(args.output)
    with ExitStack() as clients:
        if args.visible:
            def make_policy():
                clients.close()
                return visible_policy.make_policy(clients, args.model)
        elif digest["route"]:
            def make_policy():
                # A new, cold visual process per task. Release the prior one before planning.
                clients.close()
                return policy_class(local_plan, lambda: clients.enter_context(owl.private(args.model)), lite=True)
        else:
            ask = clients.enter_context(owl.private(args.model))

            def make_policy():
                return owl_policy.Policy(ask, lite=True, feedback_steps=STEPS if args.feedback else None)

        warm = make_policy()
        image = Image.new("RGB", (1920, 1080), "gray")
        from io import BytesIO

        buf = BytesIO()
        image.save(buf, format="PNG")
        if warm("The task has finished. Return done.", buf.getvalue(), []) != {"action": "terminate"}:
            raise RuntimeError("unusable local policy")
        metrics, rows = run_plan(desktop, ids, STEPS, make_policy, journal)
    journal.finish(digest | dict(dry_run=False, metrics=metrics, model_revision=owl.REVISION), rows)
    print(json.dumps(metrics))
    return 0 if metrics["scored"] == len(ids) else 2


if __name__ == "__main__":
    sys.exit(main())
