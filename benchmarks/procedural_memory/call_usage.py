"""Summarize new, instrumented Windows trials from their receipts. No desktop IO."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from . import paired, transfer

NAMES = dict(lookup="查询", route="路线", label="标签", draft="草稿", filter="筛选", cold="冷启动")
MODES = {"00": "空库", "10": "仅程序", "01": "仅守卫", "11": "程序与守卫"}


def check(ok):
    if not ok:
        raise ValueError("missing, conflicting or invalid call evidence")


def stage(row):
    u = row["usage"]
    check(all(type(u[k]) is int for k in ("plan_calls", "program_adoptions", "guard_activations")))
    p, g = u["program_adoptions"], u["guard_activations"]
    check(u["plan_calls"] >= 1 and p == int(row["program"]) and g >= 0 and bool(g) == row["guard_hit"])
    check(all(type(row[k]) is bool for k in ("program", "rules", "guard_hit", "success")))
    check(not g or row["rules"])
    return {
        "规划器调用": u["plan_calls"],
        "选中程序": int(row["program"]),
        "采纳程序": p,
        "程序产生操作": int(bool(p and (row["write_order"] or row["invokes"]))),
        "守卫可用阶段": int(row["rules"]),
        "守卫触发条次": g,
        "守卫触发阶段": int(bool(g)),
        "同时使用阶段": int(bool(p and g)),
        "至少一项阶段": int(bool(p or g)),
        "按钮调用": len(row["invokes"]),
        "已核验阶段": int(row["success"]),
    }


def group(name, manifest, runs):
    cases, steps, totals = [], [], {}
    expected = {(i, a) for i in manifest for a in MODES}
    for run in runs:
        index, arm = run["index"], run["arm"]
        check((index, arm) in expected)
        expected.remove((index, arm))
        path = manifest[index]
        rows = run["stages"]
        check(1 <= len(rows) <= len(path))
        check([r["job"] for r in rows] == list(path[: len(rows)]) and all(r["arm"] == arm for r in rows))
        # The native validators also check early exit, execution order and receipt chains.
        base = {"场景集": name, "场景": f"{name}-{index}", "配置": MODES[arm]}
        counts = Counter()
        for j, r in enumerate(rows, 1):
            usage = stage(r)
            counts.update(usage)
            steps.append({**base, "阶段": j, "操作": NAMES[r["job"]], **usage, "状态": r["status"]})
        cases.append(
            {
                **base,
                "顺序": " → ".join(NAMES[k] for k in path),
                "已到达": len(rows),
                "未到达": len(path) - len(rows),
                **counts,
                "整题成功": int(len(rows) == len(path) and all(r["success"] for r in rows)),
            }
        )
    check(not expected)
    cases.sort(key=lambda r: (r["场景"], r["配置"]))
    steps.sort(key=lambda r: (r["场景"], r["配置"], r["阶段"]))
    for arm, title in MODES.items():
        subset = [r for r in cases if r["配置"] == title]
        metrics = {k: sum(r[k] for r in subset) for k, val in subset[0].items() if type(val) is int}
        metrics.update(
            {
                "场景数": len(subset),
                "程序覆盖场景": sum(r["采纳程序"] > 0 for r in subset),
                "守卫覆盖场景": sum(r["守卫触发阶段"] > 0 for r in subset),
                "至少一项覆盖场景": sum(r["至少一项阶段"] > 0 for r in subset),
                "程序采纳次数分布": [
                    sum(r["采纳程序"] == n for r in subset) for n in range(1 + len(next(iter(manifest.values()))))
                ],
            }
        )
        successes = {r["场景"] for r in subset if r["整题成功"]}
        metrics["配对"] = {}
        for other in MODES.values():
            if other == title:
                continue
            baseline = {r["场景"] for r in cases if r["配置"] == other and r["整题成功"]}
            metrics["配对"][other] = {"挽回": len(successes - baseline), "退步": len(baseline - successes)}
        totals[arm] = metrics
    return cases, steps, totals


def analyze(a, b):
    check(a["seed"] == paired.SEED and a["manifest"] == paired.manifest_hash() and b["seed"] == 372913)
    check(paired.summarize(a["rows"]) == a["summary"])
    check(paired.transfer_summary(a["composite"]) == a["composite_summary"])
    check(transfer.summarize(b["runs"]) == b["summary"])
    single = {c.key: (c.job,) for c in paired.cases()}
    pairs = {i: tuple(c.job for c in pair) for i, pair in enumerate(paired.combinations())}
    triples = {c.index: c.jobs for c in transfer.manifest()}
    rows = [{"arm": r["arm"], "index": r["key"], "stages": [r]} for r in a["rows"]]
    summaries, cases, steps = {}, [], []
    for name, manifest, runs in (("单项", single, rows), ("两段", pairs, a["composite"]), ("三段", triples, b["runs"])):
        items, calls, summaries[name] = group(name, manifest, runs)
        cases.extend(items)
        steps.extend(calls)
    return cases, steps, summaries


def export(paired_path, transfer_path, out):
    sources = [p.read_bytes().replace(b"\r\n", b"\n") for p in (paired_path, transfer_path)]
    hashes = {name: sha256(data).hexdigest() for name, data in zip(("paired", "transfer"), sources, strict=True)}
    cases, steps, summary = analyze(*(json.loads(data) for data in sources))
    out.mkdir(parents=True, exist_ok=False)
    for filename, table in (("scenarios.csv", cases), ("stages.csv", steps)):
        with (out / filename).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    payload = dict(
        scope="Isolated Windows message-only controls, not OSWorld", arms=MODES, source_sha256_lf=hashes, suites=summary
    )
    (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("paired", "transfer", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    export(args.paired, args.transfer, args.output)
