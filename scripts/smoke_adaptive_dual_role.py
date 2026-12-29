"""Exercise both adaptive roles with a controlled three-operation fixture macro."""

import argparse
from dataclasses import asdict
import json
import sys

from adaptive.broker import InferenceBroker
from adaptive.contracts import Event, GoalSpec
from adaptive.fixture import FixtureAdapter
from adaptive.runtime import Runtime


TOOL = "ui.move_click_type"


def fake(request, timeout):
    if request.role == "planner":
        return json.dumps({
            "kind": "REPLACE_SUFFIX", "anchor": "$end",
            "steps": [{"capability_id": TOOL, "verifier_id": "readback"}],
        })
    snapshot = request.context["observation"]
    return json.dumps({
        "decision": "CALL", "tool": TOOL,
        "arguments": {"epoch": snapshot["epoch"], "seq": snapshot["seq"], "control": "editor",
                      "x": 12, "y": 12, "text_slot": "body"},
    })


def smoke(broker, report):
    adapter = FixtureAdapter()
    runtime = Runtime(broker, adapter)
    goal = GoalSpec(
        target="fixture", outcome="typed", intent="Use ui.move_click_type on editor to type slot body.",
        allowed=(TOOL,), controls=("editor",), text_slots={"body": "adaptive fixture"},
    )
    runtime.post(Event("goal", goal))
    planner = runtime.request_plan(timeout=60)
    report["planner"] = asdict(planner.result(65))
    runtime.pump()
    if runtime.suggestion is None:
        raise RuntimeError("no valid planner proposal")
    runtime.post(Event("accept", version=runtime.version))
    runtime.post(Event("observe", adapter.change()))
    executor = runtime.tick(timeout=60)
    report["executor"] = asdict(executor.result(65))
    runtime.pump()
    for _ in range(3):
        if runtime.inflight_id is None:
            break
        runtime.post(Event("receipt", adapter.complete(runtime.inflight_id)))
        runtime.pump()
    report["runtime"] = runtime.status
    report["operations"] = [item.operation for item in adapter.sent]
    report["verified"] = list(runtime.ledger.values()).count("verified")
    if (runtime.status != "DONE" or report["verified"] != 3
            or report["operations"] != ["ui.move", "ui.click", "ui.type"]
            or adapter.editor_text != goal.text_slots["body"]):
        raise RuntimeError("fixture macro did not verify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-qwen", action="store_true", help="use the already-running local Qwen")
    args = parser.parse_args()
    report = {"backend": "local-qwen" if args.real_qwen else "fake"}
    try:
        if args.real_qwen:
            from local_llama import online

            if not online():
                raise RuntimeError("configured localhost Qwen service is offline")
        with InferenceBroker(None if args.real_qwen else fake) as broker:
            smoke(broker, report)
    except (RuntimeError, OSError, ValueError) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    else:
        report["status"] = "passed"
    for role in ("planner", "executor"):
        if role in report:
            del report[role]["content"]
    print(json.dumps(report, ensure_ascii=False))
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
