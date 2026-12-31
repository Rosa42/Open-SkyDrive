"""Single isolated evaluation through the product Brain, with local models only."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from time import monotonic, sleep

from freefall import cli
from freefall.config import Config
from freefall.decide import get_decider


def reconcile(report, events):
    """Require a one-to-one match. A rejected move alone never counts as a click."""
    n = report.counts.get("pressed", 0)
    if not (n and n == len(report.actions) == report.counts.get("proposals", 0) and len(events) == n * 3):
        return False
    last_seq = 0
    for i, row in enumerate(report.actions):
        if not (
            row["seq"] > last_seq
            and row["pressed"]
            and row["verdict"] == "allow"
            and row["backend"] == "local"
            and not row["error"]
        ):
            return False
        last_seq = row["seq"]
        verb, x, y = row["line"].split()
        if verb != "click":
            return False
        triple = events[i * 3 : i * 3 + 3]
        if [event["kind"] for event in triple] != ["mouse_move", "mouse_down", "mouse_up"]:
            return False
        if any(int(e["x"]) != int(x) or int(e["y"]) != int(y) for e in triple):
            return False
    return True


def run(args):
    import cv2
    import local_llama
    from adaptive.broker import LocalQwen, Request
    from adaptive.strict_json import loads
    from ocr import ScreenOCR
    from product_arena import ProductArena

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    if not local_llama.online():
        raise RuntimeError("local Qwen unavailable")
    planner = LocalQwen()
    ocr = ScreenOCR("cpu", threads=2, limit=800)
    selector = get_decider("sonic:pro", Config())

    def complete(context, schema, prompt):
        return loads(planner(Request("planner", context, schema, prompt), 60))

    def reader(image):
        return ocr.read(image)["lines"]

    print("Loaded local models", flush=True)
    with ProductArena(args.task, chrome=args.chrome, render="d3d11") as env:
        started = monotonic()
        report = asyncio.run(
            cli.run_selection_on_surface(
                env.instructions,
                env,
                complete=complete,
                reader=reader,
                selector=selector,
                approved=True,
                data_dir=out / "runtime",
                max_clicks=args.clicks,
                max_seconds=args.seconds,
                fps=args.fps,
            )
        )
        # Only the evaluator may look for settlement after the product has returned.
        end = min(started + args.seconds, monotonic() + 15)
        while not env.finished and report.counts["pressed"] == args.clicks and monotonic() < end:
            try:
                env.grab(env.display, 1280)
            except RuntimeError:
                if not env.finished:
                    raise
            sleep(0.1)
        result = env.save_result(out) if env.finished else None
        public = dict(
            task=args.task,
            fps=args.fps,
            seconds=args.seconds,
            clicks=args.clicks,
            instructions_sha256=hashlib.sha256(env.instructions.encode()).hexdigest(),
            elapsed_s=round(monotonic() - started, 2),
            planner=local_llama.ALIAS,
            selector=selector.name,
            product=vars(report) | {"counts": dict(report.counts)},
            events=env.events,
            matched=reconcile(report, env.events),
            settlement=result,
            result_sha256=hashlib.sha256((out / "result.json").read_bytes()).hexdigest() if result else None,
        )
        (out / "report.json").write_text(json.dumps(public, ensure_ascii=False, indent=2) + "\n", "utf-8")
        print(report.status, report.pointer_status, dict(report.counts), public["matched"], result)
        return 0 if public["matched"] and result is not None and report.actions else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--chrome", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--clicks", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=320)
    raise SystemExit(run(parser.parse_args()))
