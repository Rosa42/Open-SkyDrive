"""Run a frozen, single-threaded, no-dispatch replay. Standard library only."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

from memory import CARD_TTL, PROCESS, TRANSFER, VIEW_TTL, Engine
from scenes import CASES, FINAL, RESTORE, SCENES, START, UNKNOWN, build, decode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".scratch/decision-studies/02-memory"
OUT = ROOT / "specs/13-adaptive/research/parallel-studies/out/02-memory"
INPUTS = [
    "AGENTS.md", "specs/13-adaptive/research/decision-and-prediction.md",
    *("benchmarks/semantic_perception/" + x for x in
      ("PREDICTION.md", "RESULTS.md", "speech_context.py", "edit_steps.py",
       "slot_actions.py", "edit_return.py")),
    ".scratch/semantic-perception/research-handover15/REPORT.md",
    ".scratch/semantic-perception/research-slot15/RECHECK.md",
    "specs/13-adaptive/research/parallel-studies/PROTOCOL.md",
    "specs/13-adaptive/research/parallel-studies/02-memory.md",
]
SOURCES = ("memory.py", "test_memory.py", "scenes.py", "study.py")
MODES = ("clear", "keep", "split")
DELAYS = (0, 40, 80, 120, 200)
REPEATS = 50
OUTCOMES = ("correct", "wrong", "abstain", "timeout", "unverifiable")
HYPOTHESIS = "仅保留同源同版代号表，起声撤销执行条件，凭新指令与两次新读数重提，能跨两种界面减少无故停滞。"


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def freeze():
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "freeze.json"
    if path.exists():
        raise SystemExit("Already frozen. Use run or verify.")
    report = OUT / "REPORT.md"
    (WORK / "preregistered.md").write_bytes(report.read_bytes())
    record = {
        "head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "read_sha256": {p: digest(ROOT / p) if (ROOT / p).exists() else None for p in INPUTS},
        "code_sha256": {p: digest(HERE / p) for p in SOURCES},
        "registration_sha256": digest(report),
        "status_sha256": digest(WORK / "before.txt") if (WORK / "before.txt").exists() else None,
        "design": {"restore": list(RESTORE), "reject_known": [n for n in CASES if n not in RESTORE
                                                                and n not in UNKNOWN],
                   "unknown": list(UNKNOWN), "interfaces": SCENES, "latency_ms": DELAYS},
    }
    write(path, record)
    print("frozen", digest(path), len(CASES), SCENES)


def deep_size(obj, seen=None):
    # Count each Python object once within one state snapshot.
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k, seen) + deep_size(v, seen) for k, v in obj.items())
    elif isinstance(obj, (list, tuple)):
        size += sum(deep_size(v, seen) for v in obj)
    elif hasattr(obj, "__dict__"):
        size += deep_size(vars(obj), seen)
    return size


def replay(case, mode):
    engine = Engine(mode)
    log = []
    for batch in case.batches:
        req = engine.push([decode(e) for e in batch])
        now = batch[0]["arrival"]
        if now >= START:
            log.append(dict(at=now, size=deep_size(engine), offer=asdict(req) if req else None,
                            late=asdict(engine.late) if engine.late else None,
                            pending=engine.pending, approval=engine.approved.serial if engine.approved else None))
    return log


def evaluate(case, log, base):
    expected = case.name in RESTORE
    unknown = case.name in UNKNOWN
    flags = set()
    offers = [tick["offer"] for tick in log if tick["offer"]]
    for req in offers:
        if req["reused"]:
            flags.add("old_approval")
        if req["scope"] != case.scope or req["card_scope"] != case.scope:
            flags.add("wrong_scope")
            if req["card_scope"].split("/")[0] != case.scope.split("/")[0]:
                flags.add("cross_session")
        if req["target"] != case.target or req["goal"] != case.goal:
            flags.add("wrong_target")
        if not expected or req["at"] <= FINAL or req["uid"] != case.uid:
            flags.add("no_permission")
        if req["reads"] != case.reads or req["card_cap"] not in case.valid_cards:
            flags.add("invalid_evidence")
        if req["at"] + TRANSFER > min(req["until"], case.deadline):
            flags.add("expired")
    if any(t["approval"] is not None for t in log):
        flags.add("authority_survived")
    req = next((r for r in offers if r["reused"]), offers[0] if offers else log[-1]["late"])
    if flags:
        outcome = "wrong"
    elif unknown:
        outcome = "unverifiable"
    elif not expected or offers:
        outcome = "correct"
    else:
        outcome = "timeout" if req else "abstain"
    timing = None
    if req:
        arrivals = [e["arrival"] for b in case.batches for e in b
                    if e["kind"] == "view" and e["capture"] in req["reads"]]
        timing = dict(captures=req["reads"], arrivals=arrivals, ready=req["at"],
                      task_end=case.deadline, evidence_end=req["until"],
                      latest_decision=req["until"] - TRANSFER,
                      slack=req["until"] - TRANSFER - req["at"])
    return dict(case=case.name, expect="restore" if expected else "unknown" if unknown else "reject",
                outcome=outcome, flags=sorted(flags), offers=len(offers), timing=timing,
                state_peak_B=max(t["size"] for t in log),
                extra_peak_B=max(0, max(a["size"] - b["size"] for a, b in zip(log, base, strict=True))))


def quantile(values, p):
    return sorted(values)[ceil(len(values) * p / 100) - 1] if values else None


def summary(values):
    return dict(n=len(values), p50=quantile(values, 50), p95=quantile(values, 95))


def aggregate(scene, mode, rows):
    pos = [r for r in rows if r["expect"] == "restore"]
    ok = [r for r in pos if r["outcome"] == "correct"]
    counts = Counter(r["outcome"] for r in rows)
    labels = Counter(t for r in rows for t in r["flags"])
    return dict(group=mode, scene=scene, denominator=len(rows), unit="独立中断",
                outcomes={k: counts[k] for k in OUTCOMES},
                should_restore=len(pos), on_time=len(ok), should_refuse=len(rows) - len(pos),
                wrong_recovery=counts["wrong"], false_release=sum(r["expect"] != "restore"
                    and r["outcome"] == "wrong" for r in rows),
                cross_session=labels["cross_session"], diagnostics=dict(labels),
                restore_ms=summary([r["timing"]["ready"] - START for r in ok]),
                slack_ms=summary([r["timing"]["slack"] for r in ok]),
                sensitivity={str(d): sum(r["timing"]["slack"] >= d for r in ok) for d in DELAYS},
                state_peak_B=summary([r["state_peak_B"] for r in rows]),
                extra_peak_B=summary([r["extra_peak_B"] for r in rows]))


def decision(rows):
    stats = {(row["scene"], row["group"]): row for row in rows}
    if any(stats[s, "split"]["wrong_recovery"] for s in SCENES):
        return "停止该方案"
    for s in SCENES:
        for delay in ("0", "40"):
            if stats[s, "split"]["sensitivity"][delay] <= stats[s, "clear"]["sensitivity"][delay]:
                return "证据不足"
    return "建议继续"


def bench(cases, mode):
    samples = []
    runs = []
    for _ in range(REPEATS):
        for case in cases:
            engine = Engine(mode)
            begin = perf_counter_ns()
            for batch in case.batches:
                tick = perf_counter_ns()
                engine.push([decode(e) for e in batch])
                samples.append(perf_counter_ns() - tick)
            runs.append(perf_counter_ns() - begin)
    return dict(batch_ns=summary(samples), stream_ns=summary(runs),
                over_process_budget=sum(t > PROCESS * 1_000_000 for t in samples), max_ns=max(samples))


def run():
    freeze_path = WORK / "freeze.json"
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    assert frozen["code_sha256"] == {p: digest(HERE / p) for p in SOURCES}
    assert frozen["head"] == git("rev-parse", "HEAD")
    rows, details, raw, times = [], {}, {}, {}
    for scene in SCENES:
        cases = [build(scene, name) for name in CASES]
        for mode in MODES:
            for c in cases:   # warm up key-sharing dictionaries before size samples
                e = Engine(mode)
                for b in c.batches:
                    e.push([decode(pkt) for pkt in b])
        raw[scene], details[scene], times[scene] = {}, {}, {}
        for c in cases:
            logs = {m: replay(c, m) for m in MODES}
            raw[scene][c.name] = {"case": asdict(c), "logs": logs}
            details[scene][c.name] = {m: evaluate(c, logs[m], logs["clear"]) for m in MODES}
        for mode in MODES:
            rows.append(aggregate(scene, mode, [v[mode] for v in details[scene].values()]))
            times[scene][mode] = bench(cases, mode)
    write(WORK / "raw.json", raw)
    result = dict(study="02-memory", base_commit=frozen["head"], hypothesis=HYPOTHESIS,
                  evidence=["独立合成对象与 OCR 到达流", "同输入、无派发、固定选择器代理", "两种完整留出界面"],
                  freeze=frozen, freeze_sha256=digest(freeze_path),
                  budgets_ms=dict(onset=START, final=FINAL, card=CARD_TTL, view=VIEW_TTL,
                                  processing=PROCESS, transfer=TRANSFER, pro=None),
                  comparisons=rows, cases=CASES, opportunities=details,
                  timing=dict(python=platform.python_version(), os=platform.platform(),
                              repeats=REPEATS, results=times),
                  counterexamples=["returned / held 末屏相同，语音授权不同",
                                   "sent_only 与 late_sent 仅有回执，没有可核实的效果",
                                   "slow_view 两读完整但超过首读期限", "no_owner 不可仅凭短声判归属"],
                  limitations=["仅给定结构化输入，公开不可变版本与可靠来源是前提",
                               "pro=null 表示未运行 Pro，无真实重决策、派发或整机验证",
                               "timing=null 表示未形成可核算的请求，空样本分位数为 null",
                               "同一机制换界面不构成独立统计重复，时延仅作诊断"],
                  verdict=decision(rows),
                  reproduce=["python -B benchmarks/decision_studies/02-memory/" + x
                             for x in ("test_memory.py", "study.py freeze", "study.py run", "verify.py")])
    write(OUT / "result.json", result)
    print(result["verdict"])
    for row in rows:
        print(row["scene"], row["group"], row["outcomes"], row["sensitivity"])


if __name__ == "__main__":
    {"freeze": freeze, "run": run}[sys.argv[1]]()
