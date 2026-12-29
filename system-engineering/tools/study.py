"""Offline systems-engineering review tools. Uses only the Python standard library."""

import argparse
import csv
import math
import shutil
from collections import Counter
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
FIELDS = "id requirement owner mechanism interface on_failure verification counterexample level result implementation evidence".split()
PAIRS = "case baseline_first_ms baseline_ms candidate_first_ms candidate_ms".split()
LEVELS = {"model", "simulation", "fixture", "live", "pending"}
RESULTS = {"pass", "fail", "open"}


def rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != fields:
            raise ValueError(f"表头应为 {','.join(fields)}")
        seen = set()
        for raw in reader:
            if None in raw or None in raw.values():
                raise ValueError(f"第 {reader.line_num} 行列数不符")
            row = {k: v.strip() for k, v in raw.items()}
            key = row[fields[0]]
            if not key or key in seen:
                raise ValueError(f"第 {reader.line_num} 行标识缺失或重复 {key}")
            seen.add(key)
            yield row
        if not seen:
            raise ValueError("表中没有样本或要求")


def check(path, root):
    """Check structural coverage only. A link is never proof of a business result."""
    root = root.resolve(strict=True)
    results = Counter()
    for row in rows(path, FIELDS):
        key = row["id"]
        for field in FIELDS[:-2]:
            if not row[field]:
                raise ValueError(f"{key} 缺少 {field}")
        result = row["result"]
        if result not in RESULTS or row["level"] not in LEVELS:
            raise ValueError(f"{key} 未知结果或证据层级")
        if row["level"] == "pending" and result != "open":
            raise ValueError(f"{key} 待测项不能标为已测")
        for field in ("implementation", "evidence"):
            value = row[field]
            if not value and result == "open":
                continue
            ref = Path(value)
            if ref.anchor or ".." in ref.parts:
                raise ValueError(f"{key} 的 {field} 应使用根目录以内的相对路径")
            target = (root / ref).resolve()
            if not target.is_relative_to(root) or not target.is_file() or not target.stat().st_size:
                raise ValueError(f"{key} 的 {field} 缺失、为空或越出根目录 {value}")
        results[result] += 1
        if result != "pass":
            print(key, result, row["requirement"])
    return results


def duration(value, key):
    if value == "MISS":
        return math.inf
    ms = float(value)
    if not math.isfinite(ms) or ms < 0:
        raise ValueError(f"{key} 需要非负有限毫秒数或 MISS")
    return ms


def compare(path, deadline):
    if not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("期限必须为正有限毫秒数")
    series = {"baseline": [], "candidate": []}
    for row in rows(path, PAIRS):
        for name, points in series.items():
            first = duration(row[name + "_first_ms"], row["case"])
            end = duration(row[name + "_ms"], row["case"])
            if first > end:
                raise ValueError(f"{row['case']} 首个有效结果晚于终点")
            points.append((first, end))
    return {name: summary(points, deadline) for name, points in series.items()}


def summary(points, deadline):
    first, end = map(sorted, zip(*points))
    n = len(end)

    def percentile(values, p):
        # Nearest rank over the full denominator, including unconfirmed outcomes.
        value = values[math.ceil(n * p / 100) - 1]
        return value if math.isfinite(value) else "MISS"

    return dict(
        total=n,
        confirmed=sum(map(math.isfinite, end)),
        on_time=sum(v <= deadline for v in end),
        first_p50_ms=percentile(first, 50),
        end_p50_ms=percentile(end, 50),
        end_p95_ms=percentile(end, 95) if n >= 30 else "n<30",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("init", help="在新目录中生成评审底稿").add_argument("folder", type=Path)
    audit = actions.add_parser("check", help="核对追溯表字段及仓内证据文件")
    audit.add_argument("csv", type=Path)
    audit.add_argument("--root", type=Path, help="实现和证据文件的相对根目录，默认为表格目录")
    audit.add_argument("--strict", action="store_true", help="存在未关闭项也返回非零")
    pairs = actions.add_parser("compare", help="按成对样本比较首个有效结果和终点")
    pairs.add_argument("csv", type=Path)
    pairs.add_argument("--deadline-ms", type=float, required=True)
    args = parser.parse_args()
    try:
        if args.action == "init":
            source = (KIT / "templates").resolve()
            if args.folder.resolve().is_relative_to(source):
                raise ValueError("评审目录应在模板目录之外")
            shutil.copytree(source, args.folder)
            print("已生成", args.folder)
        elif args.action == "check":
            results = check(args.csv, args.root or args.csv.parent)
            print(
                f"结构检查完成 · 通过 {results['pass']} · 失败 {results['fail']} · 未关闭 {results['open']} · 结果由评审人填写"
            )
            return int(bool(results["fail"] or (args.strict and results["open"])))
        else:
            for name, result in compare(args.csv, args.deadline_ms).items():
                print(name, *(f"{k}={v}" for k, v in result.items()))
        return 0
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
