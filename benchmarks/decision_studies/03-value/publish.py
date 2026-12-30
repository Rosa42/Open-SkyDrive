"""Build the compact, anonymous public data from the two separately retained passes."""
from collections import Counter
from dataclasses import asdict

import study
from challenge import FRESH, LOCK2, check, experiment, new_world
from develop import HERE, OUT, WORK, write_json
from study import B, CURRENT, ARMS, LOCK, BASE, load, execute, settings, timing_summary

LIMITS = [
    "给定仪表区域、方向、目标字形和固定 A。无自动发现、实机、正式评测或模型提分证据。",
    "一次存证不影响仪表。动作回执和记录标志不证明干预有效。没有测必须在带内实时按键的任务。",
    "合成可精确匹配字形，换人有可见区别。无事件零误触不保证真实零风险。",
    "模拟交付、固定时钟、保留帧和单线程 CPU。进程共存，宿主延迟只作诊断。",
    "区间仅描述选定机制与相位混合下的场景差异。换分布不能直接沿用。"
]
STEPS = [
    '$b="benchmarks/decision_studies/03-value"',
    '$s=".scratch/decision-studies/03-value"',
    'New-Item -Force -ItemType Directory "$s/tmp" | Out-Null',
    '$env:TEMP=$env:TMP=(Resolve-Path "$s/tmp").Path',
    '$env:PYTHONUTF8="1"',
    'python -B "$b/test_value.py" -v',
    'python -B "$b/develop.py"',
    'python -B "$b/study.py" --lock',
    'python -B "$b/study.py" --measure',
    'python -B "$b/challenge.py" --lock',
    'python -B "$b/challenge.py" --measure',
    'python -B "$b/cost_probe.py"',
    'python -B "$b/verify.py"'
]
CASES = {
    "turn-275": "提前预约命中唯一一帧，事后才能确定窗口只有 9 ms。",
    "fast-355": "变速后外推偏晚，错过唯一可核实帧。三档规则及时取证。",
    "ramp-268": "B 提前用完两次配额，给了没有到达的帧。",
    "veil-256": "全遮挡，应保持未知。真值只供事后评分。",
    "lag-261": "命中帧在 580 ms 才交付，加 4 ms 后超过证据寿命。",
    "switch-260": "相似替换者通过粗看，精查未找到目标字形。"
}


def examples():
    output = []
    cfg, _ = settings()
    with experiment():
        for name, note in CASES.items():
            m, i = name.split("-")
            w = new_world(m, int(i))
            case = dict(scene=name, finding=note, unit="ms, px", axis=w.axis, width=w.width,
                        event=[w.truth[0], w.truth[-1]] if w.truth else None)
            for arm in (CURRENT, B):
                tr = execute(w, arm, cfg)
                case[arm] = dict(orders=[asdict(o) for o in tr.orders],
                                 reviews=[asdict(r) for r in tr.reviews], send=tr.send,
                                 receipt=tr.receipt, readback=tr.readback)
                if arm == B:
                    case["visible"] = [asdict(v) for v in tr.views]
                    case["advice"] = [dict(now=t, source=c, **asdict(a), reserve=f)
                                      for t, c, a, f in tr.advice]
            output.append(case)
    return output


def changes(rows):
    return [dict(scene=p[B]["scene"], event=[p[B]["start"], p[B]["end"]],
                 **{a: {k: p[a][k] for k in ("outcome", "inspected", "send")} for a in (CURRENT, B)})
            for p in rows if (p[B]["outcome"] == "correct") != (p[CURRENT]["outcome"] == "correct")]


def build_result():
    check()
    first = load(WORK/"analysis.json")
    old_rows = study.read_rows()
    with experiment():
        rows = study.read_rows()
    primary = load(FRESH/"analysis.json")
    timing = load(FRESH/"timing.json")
    for arm in ARMS:
        entries = [p[arm] for p in rows]
        summary = next(c for c in primary["comparisons"] if c["group"] == arm and c["scene"] == "all")
        summary.update(receipts=sum(r["receipt"] is not None for r in entries),
                       log_marks_by_deadline=sum(bool(r["readback"] and r["readback"][1] <= 1000)
                                                 for r in entries))
    delays = [p[B]["latency"]-p[CURRENT]["latency"] for p in rows if p[B]["send"] and p[CURRENT]["send"]]
    outside = [p for p in old_rows if p[B]["mechanism"] != "fast"]
    old = dict(role="首轮测完转为开发，未与新留出合并", original_plan=load(LOCK),
               initial_comparisons=first["comparisons"][:7], paired_vs_current=first["paired"][CURRENT],
               initial_costs=first["costs"], initial_by_mechanism=first["vs_primary"],
               without_fast=study.pairing(outside, CURRENT, "exclude_fast", True),
               initial_verdict=first["verdict"], revised_rule=load(LOCK2))
    return dict(study="03-value", base_commit=BASE,
                hypothesis="等检查次数、CPU 配额、判断权限和期限下，B 建议复查能比强当前状态规则多确认至少 5 个百分点。",
                evidence=["可复位非游戏仪表，按 1 ms 独立评分，25 Hz 实际采样",
                          "原 A、定时、当前状态、预测、因果时间置乱与两组等计算影子",
                          "两轮独立生成，首轮转开发。新布局和变速机制单独留出，真值上限另跑"],
                primary="challenge / forecast - current", device=timing["device"],
                diagnostic_wall=load(FRESH/"probe.json"),
                budget=dict(cpu_ms=41, checks=3, original_checks=1, deadline_ms=1000,
                            error_limit=0, minimum_gain_pp=5, bootstraps=4000, bootstrap_seed=880103),
                development=old, **primary, changed_decisions_ms=changes(rows),
                paired_latency_ms=dict(**timing_summary(delays), earlier=sum(d < 0 for d in delays),
                                       same=delays.count(0), later=sum(d > 0 for d in delays)),
                no_window_event_outcomes=dict(Counter(p[B]["outcome"] for p in rows
                                                     if p[B]["event"] and not p[B]["forecasts"])),
                counterexamples=examples(), limitations=LIMITS, reproduce=STEPS,
                nulls="无事件或无负例时对应率为空。无成功则无时延分位数。非预测组无预测覆盖统计。无目标、窗口、事件、动作或可见标志时对应字段为空。",
                units="时间 ms，位置 px。event 为闭区间，send 为证据采集和发出时刻，receipt 仅为派发回执，readback 为独立记录栏采集和可用时刻。")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT/"result.json", build_result())
