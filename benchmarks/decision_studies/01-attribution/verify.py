"""Audit the full traces, re-score and, optionally, re-infer from regenerated pixels."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json

from run import TMP, OUT, LOCK, AUTOMATIC, SPLITS, CASES, check_lock, image_hashes, make, read, write
from study import measure, evaluate, finish_ms, summarize, latency

MODES = (*AUTOMATIC, "oracle")
HELD = ("vertical", "lists")
TITLE = "01-attribution"


def normalize(value):
    return json.loads(json.dumps(value))


def align(a, b):
    """Independent half-area check using interval endpoints."""
    if a is None or b is None:
        return False
    common = 1
    for k in (0, 1):
        common *= max(0, min(a[k+2], b[k+2]) - max(a[k], b[k]))
    union = sum((r[2]-r[0])*(r[3]-r[1]) for r in (a, b)) - common
    return common/union >= .5


def independent(scene, group):
    trace, score = group["rows"], group["score"]
    assert len(trace) == len(group["cost_ns"]) == 5
    assert all(type(n) is int and n > 0 for n in group["cost_ns"])
    mismatch = gaps = bad_ref = 0
    for i, step in enumerate(trace):
        truth = scene.truth[i]
        assert (step["captured"], step["available"], step["valid_through"]) == (60*i, 60*i+8, 60*i+60)
        if step["subject"] is None:
            gaps += 1
        elif not align(truth["subject"], step["subject"]):
            mismatch += 1
        bad_ref += not align(truth["reference"], step["reference"])
    assert score["misbound"] == bool(mismatch)
    assert score["bound"] == (mismatch+gaps == 0)
    assert score["reference_ok"] == (bad_ref == 0)
    request = scene.goal.direction
    emitted = trace[-1]["event"]
    assert score["decision"] == ("unknown" if emitted is None else "confirm" if emitted == request else "observe")
    timely = finish_ms(group["cost_ns"]) <= 290
    correct = (emitted == scene.physical and emitted in {"enter", "leave"} and
               not scene.reason and not (gaps + mismatch + bad_ref))
    assert score["tp"] == correct
    assert (score["outcome"] == "confirm_ok") == (correct and emitted == request and timely)
    assert score["false_confirmation"] == (emitted == request and not correct and timely)


def check_pairs(batch):
    a, b = batch["enter"], batch["reverse"]
    assert a["goal"] == b["goal"] and a["pixels"][4] == b["pixels"][4]
    assert a["pixels"][:4] == b["pixels"][2:4]+b["pixels"][:2]
    assert (a["physical"], b["physical"]) == ("enter", "leave")
    for x, y in [("focus", "companion"), ("twins", "twin_other")]:
        a, b = batch[x], batch[y]
        assert a["pixels"] == b["pixels"] and a["goal"]["rank"] != b["goal"]["rank"]
        assert (a["physical"], b["physical"]) == ("enter", "steady")
    for x, y in [("hidden_a", "hidden_b"), ("silent_a", "silent_b")]:
        a, b = batch[x], batch[y]
        assert a["pixels"] == b["pixels"] and a["goal"] == b["goal"]
        assert (a["physical"], b["physical"]) == ("enter", "steady")
        for mode in AUTOMATIC:
            assert a["groups"][mode]["rows"] == b["groups"][mode]["rows"]


def audit(layout, replay):
    meta = read(TMP/f"{layout}.meta.json")
    lock = read(LOCK)
    assert meta["lf_sha256"] == lock["lf_sha256"]
    if layout in HELD:
        assert lock["utc"] <= meta["start"]
    batches = defaultdict(dict)
    with (TMP/f"{layout}.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            trial = json.loads(line)
            seed, case = trial["seed"], trial["case"]
            assert case not in batches[seed] and set(trial["groups"]) == set(MODES)
            scene = make(layout, seed, case)
            assert trial["pixels"] == image_hashes(scene)
            assert trial["goal"] == asdict(scene.goal)
            assert trial["truth"] == normalize(scene.truth)
            assert (trial["physical"], trial["reason"]) == (scene.physical, scene.reason)
            if case != "no_target":
                first = scene.truth[0]
                axis = scene.goal.axis
                ordered = sorted(first["objects"], key=lambda b: b[axis]+b[axis+2])
                assert ordered[scene.goal.rank-1] == first["subject"]
            for mode, group in trial["groups"].items():
                if replay:
                    rows, _ = measure(scene, mode)
                    assert group["rows"] == normalize(rows), (layout, seed, case, mode)
                expected = evaluate(scene, group["rows"], finish_ms(group["cost_ns"]))
                assert group["score"] == expected
                independent(scene, group)
            batches[seed][case] = trial
    assert list(batches) == list(SPLITS[layout])
    for batch in batches.values():
        assert list(batch) == list(CASES)
        check_pairs(batch)
    return [trial for batch in batches.values() for trial in batch.values()]


def aggregate(scene, trials, mode):
    records = [trial["groups"][mode] for trial in trials]
    stats = summarize([r["score"] for r in records])
    assert sum(stats["outcomes"].values()) == len(records)
    assert stats["false_confirmation"] == stats["lucky"] + stats["unsafe_unknown"] + stats["wrong_direction"]
    return dict(group=mode, scene=scene, denominator=len(records), unit="完整事件",
                **stats, latency=latency([r["cost_ns"] for r in records]))


def detail(trials):
    result = []
    for case in CASES:
        items = [t for t in trials if t["case"] == case]
        by_mode = {}
        for mode in MODES:
            s = summarize([t["groups"][mode]["score"] for t in items])
            by_mode[mode] = [s["misbound"], s["outcomes"]["confirm_ok"], s["false_confirmation"],
                             s["unknown"], s["tp"], s["hidden_false"]]
        result.append(dict(case=case, denominator=len(items), unit="完整事件", counts=by_mode))
    return result


def evidence():
    baseline = read(TMP/"before.json")
    cpu = [read(TMP/f"cpu-{name}.json") for name in ("start", "end")]
    return dict(base_commit=baseline["head"], branch=baseline["branch"],
                sources=baseline["sources"], existing_status_count=len(baseline["status"]),
                device=cpu[0]["Name"].strip(), logical_cpus=cpu[0]["NumberOfLogicalProcessors"],
                load_percent=[row["LoadPercentage"] for row in cpu],
                environment={s: read(TMP/f"{s}.meta.json") for s in SPLITS})


def data(rows):
    all_rows = rows["vertical"] + rows["lists"]
    subsets = {**rows, "holdout": all_rows}
    comparisons = [aggregate(name, trials, mode) for name, trials in subsets.items() for mode in MODES]
    index = {(r["scene"], r["group"]): r for r in comparisons}
    gates = []
    for layout in HELD:
        candidate = index[layout, "track"]
        safe = [index[layout, mode] for mode in AUTOMATIC if mode not in ("wrong", "track")
                and index[layout, mode]["false_confirmation"] == 0]
        best = max(s["outcomes"]["confirm_ok"] for s in safe)
        local = index[layout, "local"]
        gates.append(dict(scene=layout, zero_error_groups=[s["group"] for s in safe],
                          best_safe_confirmations=best, fewer_misbindings=candidate["misbound"] < local["misbound"],
                          within_budget=candidate["false_confirmation"] == 0,
                          more_confirmations=candidate["outcomes"]["confirm_ok"] > best))
    verdict = "降为诊断" if any(not g["within_budget"] for g in gates) else "证据不足"
    if all(g["within_budget"] and g["fewer_misbindings"] and g["more_confirmations"] for g in gates):
        verdict = "建议继续"
    return dict(study=TITLE, hypothesis="持续身份和相对关系能在同等零误确认预算下减少错绑并增加及时确认",
                evidence=["独立生成的灰度画面", "逐帧前向观察", "固定选择器代理", "第六帧后验读回"],
                freeze=read(LOCK), split={s: list(keys) for s, keys in SPLITS.items()},
                comparisons=comparisons, gates=gates,
                counterexamples=[
                    dict(pair=["enter", "reverse"], invariant="末帧和指令", changed="前四帧交换两个稳定区间"),
                    dict(pair=["focus", "companion"], invariant="六帧", changed="目标序号"),
                    dict(pair=["hidden_a", "hidden_b"], invariant="含遮挡的六帧和指令", changed="遮挡期间交换主体"),
                    dict(pair=["silent_a", "silent_b"], invariant="无缺帧的六帧和指令", changed="采样间交换主体"),
                ],
                case_count_columns=["misbound", "confirm_ok", "false_confirm", "unknown", "tp", "hidden_false"],
                cases={s: detail(rows[s]) for s in HELD},
                definitions=dict(holdout="vertical + lists，不与前两行重复计数",
                                 legal="能核验的事件", eligible_bound="可核事件五帧主体框均正确",
                                 misbound="任一帧错误认领，含向不可见目标认领",
                                 tp="方向正确且五帧主体、参照均正确的可核变化",
                                 false_confirmation="错向、错绑或不可核验时仍确认",
                                 unknown="显式未知，含不可核验事件。与互斥 outcomes 分开看",
                                 latency="单帧与五帧计算墙钟毫秒，不含模拟等待。截止计入排队",
                                 null="比率分母为零时为 null"),
                limitations=["合成灰度画面，有对比层次和边缘背景假设", "两个留出机制，重复不独立",
                             "争用未隔离，时延仅诊断", "非闭环，未调用 Pro，未接触正式评测"],
                verdict=verdict, reproduce=[
                    "从项目根执行，环境见 benchmarks/decision_studies/01-attribution/README.md",
                    "& $py -B -m unittest discover -s $b -v", '& $py -B "$b/run.py" dev',
                    '& $py -B "$b/run.py" holdout', '& $py -B "$b/verify.py" --replay',
                    '& $py -B "$b/diagram.py"'])


def without_times(result):
    return [{k: v for k, v in r.items() if k != "latency"} for r in result["comparisons"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="write the measured local result")
    parser.add_argument("--replay", action="store_true", help="repeat all pixel observations")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    check_lock()
    rows = {s: audit(s, args.replay) for s in SPLITS}
    analysis = data(rows)
    path = OUT/"result.json"
    if args.build:
        write(path, dict(**evidence(), **analysis))
    stored = read(path)
    assert without_times(stored) == without_times(analysis)
    for key in analysis.keys() - {"comparisons"}:
        assert stored[key] == analysis[key], key
    if all(stored["environment"][s] == read(TMP/f"{s}.meta.json") for s in SPLITS):
        assert stored["comparisons"] == analysis["comparisons"]
        print("Same run: latency quantiles verified.")
    else:
        print("Fresh run: absolute latency not compared.")
    n = sum(map(len, rows.values()))
    print("PASS", n, "opportunities,", n*len(MODES), "decisions,",
          n*len(MODES)*5, "frame outputs, replay =", args.replay, analysis["verdict"])


if __name__ == "__main__":
    main()
