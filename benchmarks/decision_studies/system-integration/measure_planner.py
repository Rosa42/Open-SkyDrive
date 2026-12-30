"""Measure two independent loopback planners, without sending any user or task content."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import psutil

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "benchmarks/semantic_perception")]
from adaptive.broker import Request  # noqa: E402
from isolated_qwen import private_planner  # noqa: E402
from local_planner import _complete  # noqa: E402


def sample(proc):
    mem = proc.memory_info()
    return dict(available_mib=psutil.virtual_memory().available // 2**20,
                rss_mib=mem.rss // 2**20, private_mib=mem.private // 2**20)


def measure(mode, count):
    start = perf_counter()
    schema = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["ok"]}},
              "required": ["answer"], "additionalProperties": False}
    rows = []
    with private_planner(mode) as pid:
        proc = psutil.Process(pid)
        initial = sample(proc)
        startup = round((perf_counter() - start) * 1000)
        for index in range(count):
            if psutil.virtual_memory().available < 1536 * 2**20:
                break
            letter = chr(65 + index)
            prompt = f"{letter}. Read this fictional catalog. Reply with ok."
            data = {"catalog": [f"{letter}-{n:02d}" for n in range(32)]}
            begin = perf_counter()
            result = json.loads(_complete(Request("executor", data, schema, prompt), 60))
            elapsed = round((perf_counter() - begin) * 1000)
            if result != {"answer": "ok"}:
                raise ValueError("unexpected probe answer")
            rows.append(dict(ms=elapsed, **sample(proc)))
    if proc.is_running() or not rows:
        raise RuntimeError("invalid process state or no samples")
    return dict(mode=mode, startup_ms=startup, initial=initial, samples=rows, terminated=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true", help="repeat the comparison in reverse startup order")
    args = parser.parse_args()
    modes = ("private-no-cache", "private-default")
    runs = [measure(mode, 14) for mode in (modes[::-1] if args.reverse else modes)]
    count = min(len(r["samples"]) for r in runs)
    for r in runs:
        paired = r["samples"][:count]
        r["paired"] = dict(count=count, private_growth_mib=paired[-1]["private_mib"] - paired[0]["private_mib"],
                           min_available_mib=min(row["available_mib"] for row in paired),
                           median_ms=median(row["ms"] for row in paired))
    print(json.dumps(runs, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
