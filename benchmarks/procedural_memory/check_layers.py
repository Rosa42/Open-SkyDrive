"""Repeat the model-free part of the project's L0/L1/L2 protocol.

Run directly from the tree under test. The separately prepared benchmark
checkout supplies the evaluator code, frozen inputs and *archived* predictions.
No engine, OCR, model service or live desktop starts here.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


def comparable(result):
    return [dict((k, v) for k, v in r.items() if k not in {"core_ms", "jpeg_core_ms"}) for r in result["rows"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-root", required=True, type=Path)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--after", type=Path, help="Use an immediately preceding replay saved with summary and rows")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError
    target = Path.cwd()
    sibling = args.suite_root.resolve(strict=True)
    sys.path[:0] = [str(target / "src"), str(target / "scripts"), str(sibling)]
    from benchmarks.desktop import desktop, grounding, report, temporal, test_bench

    bound = []

    def offline(event, args):
        # Windows asyncio socketpair connects back to its own loopback listener.
        if event == "socket.bind" and args[1] == ("127.0.0.1", 0):
            bound.append(args[0])
        if event == "socket.connect" and any(s.fileno() != -1 and s.getsockname() == args[1] for s in bound):
            return
        if event in {"subprocess.Popen", "socket.connect", "os.system", "os.startfile"}:
            raise AssertionError("only local, offline evaluators")

    sys.addaudithook(offline)
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_bench)
    report.ROOT = target
    with patch.object(report, "revision", return_value="isolated"):
        result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise AssertionError("evaluator regression failed")
    baseline = sibling / "benchmarks" / "desktop" / "baseline"
    cases = grounding.inputs(report.LAB / "OSWorld-G" / "benchmark")
    manifest = {c["id"]: c for c in cases}
    old, rows = report.read(baseline / "l1-full")
    if set(manifest) != {r["id"] for r in rows}:
        raise AssertionError("incomplete predictions")
    graded = [grounding.grade(manifest[r["id"]], [], r["prediction"]) for r in rows]
    matches = sum(a["success"] == b["success"] for a, b in zip(graded, rows, strict=True))
    if matches != len(cases):
        raise AssertionError("grading changed")
    data = {
        "offline_evaluator_tests": result.testsRun,
        "evaluator_digests": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(baseline.parent.glob("*.py"))
        },
        "L0": {
            "mode": "archived predictions regraded only; no new inference",
            "matched": matches,
            "policy": old["policy"],
            "correct": sum(r["success"] for r in graded),
            "refusals": sum(r["success"] for r in graded if r["kind"] == "refusal"),
            "trials_sha256": old["trials_sha256"],
        },
    }
    before = json.loads(args.before.read_bytes())
    if args.after:
        after = json.loads(args.after.read_bytes())
    else:
        summary, rows = temporal.run(report.LAB / "arena", True)
        from freefall.perception import stream

        if not Path(stream.__file__).resolve().is_relative_to(target):
            raise AssertionError("wrong implementation")
        after = dict(summary=summary, rows=rows)
    match = before["summary"] == after["summary"] and comparable(before) == comparable(after)
    if not match:
        raise AssertionError("temporal non-timing outcomes changed")
    data["L1"] = dict(mode="real offline replay; perception path only", equal=match, before=before, after=after)
    data["L2"] = {
        "mode": "task manifest only; no episode or reward",
        "suites": {k: desktop.run(k, 8, "dry", dry=True)[0] for k in ("smoke", "daily", "full")},
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(matches, match, [s["metrics"]["listed"] for s in data["L2"]["suites"].values()])


if __name__ == "__main__":
    main()
