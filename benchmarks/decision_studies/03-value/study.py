"""Frozen paired study. Run with --lock, --measure, or --replay, single thread."""
from collections import Counter, defaultdict
from math import ceil
from random import Random
from time import perf_counter_ns, thread_time_ns
import argparse
import gc
import json
import os
import platform
import sys

from develop import COUNT, FIRST, HERE, WORK, fingerprint, write_json
from scenes import HOLD, build, score
from value import A, B, CURRENT, TIMER, SHUFFLE, Config, run, inspect_roi, decide

ARMS = (A, TIMER, CURRENT, B, SHUFFLE, "timer_shadow", "current_shadow")
LOCK = HERE / "frozen.json"
BLOCK = 128
REPS = 3
CPU_MS = 41
BOOT = 4000
BASE = "57033e4d51ba85b0b14b2b945b8bb3d2eb9d5e24"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lock():
    record = dict(**load(WORK / "development.json"), sha256=fingerprint(),
                  repeats=REPS, cpu_ms=CPU_MS, bootstrap=BOOT)
    if LOCK.exists():
        assert load(LOCK) == record, "Frozen settings differ. Do not retune on these worlds."
    else:
        write_json(LOCK, record)
    print("locked", record)


def settings():
    data = load(LOCK)
    assert data["sha256"] == fingerprint(), "Study source has changed"
    assert data["holdout"] == dict(mechanisms=list(HOLD), first=FIRST, count_each=COUNT)
    return Config(**data["config"]), data["baseline"]


def worlds():
    for i in range(FIRST, FIRST+COUNT):
        for m in HOLD:
            yield build(m, i)


def execute(w, arm, cfg):
    return run(w.frames, w.key, arm.removesuffix("_shadow"), cfg, shadow=arm.endswith("_shadow"))


def audit(w, tr, arm, cfg):
    n = 1 if arm == A else 1+cfg.k
    caps = [r.capture for r in tr.reviews]
    assert len(set(caps)) == len(caps) == n and 480 in caps
    actual = {f.capture: f for f in w.frames}
    assert all(t in actual for t in caps)
    assert tr.send == decide(tr.reviews)
    if w.truth:
        assert w.truth[0] % 40 // 10 == w.phase
        assert len(w.truth) == w.truth[-1]-w.truth[0]+1
    expected = [480]
    for order in tr.orders:
        t = min((x for x in actual if x > order.issued and x != 480), default=None)
        if t is not None and t <= order.expires:
            expected.append(t)
    assert sorted(expected) == sorted(caps)
    for now, source, adv, _ in tr.advice:
        assert source == max((t for t, f in actual.items() if f.cheap_at <= now), default=None)
        if adv.window:
            assert adv.window[1] > now and adv.window[1] <= source + 180
    assert tr.send is None or tr.receipt == tr.send[1]+1
    assert not tr.readback or tr.readback[0] > tr.receipt


def timing_summary(samples):
    s = sorted(samples)
    return dict(n=len(s), p50=s[ceil(len(s)*0.50)-1] if s else None,
                p95=s[ceil(len(s)*0.95)-1] if s else None)


def machine():
    cpu = os.environ.get("PROCESSOR_IDENTIFIER", platform.machine())
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    return dict(cpu=cpu, logical_cpus=os.cpu_count(), os=platform.platform(),
                python=platform.python_version(), threads=1,
                wall="perf_counter_ns per run, from raster to decision, includes transport simulation",
                cpu_clock="thread_time_ns around blocks, excludes generation, audit and evaluation")


def measure():
    cfg, _ = settings()
    WORK.mkdir(parents=True, exist_ok=True)
    # World construction happens before each block, outside worker clocks.
    for a in ARMS:
        for i in range(4):
            execute(build("linear", i), a, cfg)
    total = len(HOLD)*COUNT
    times = {a: dict(wall_us=[], block_cpu_ms=[]) for a in ARMS}
    scenes = iter(worlds())
    assert total % BLOCK == 0
    with (WORK/"decisions.jsonl").open("w", encoding="utf-8") as log:
        for j in range(total//BLOCK):
            batch = [next(scenes) for _ in range(BLOCK)]
            results = {}
            for rep in range(REPS):
                rotation = (j+rep) % len(ARMS)
                for arm in ARMS[rotation:]+ARMS[:rotation]:
                    outputs, samples = [], []
                    gc.disable()
                    try:
                        cpu = thread_time_ns()
                        for w in batch:
                            start = perf_counter_ns()
                            trace = execute(w, arm, cfg)
                            samples.append((perf_counter_ns()-start)/1000)
                            outputs.append(trace)
                        elapsed = thread_time_ns()-cpu
                    finally:
                        gc.enable()
                    times[arm]["block_cpu_ms"].append(elapsed/1e6)
                    times[arm]["wall_us"].extend(samples)
                    if rep == 0:
                        results[arm] = outputs
                    else:
                        assert outputs == results[arm]
            for offset, w in enumerate(batch):
                entry = {}
                for arm in ARMS:
                    tr = results[arm][offset]
                    audit(w, tr, arm, cfg)
                    entry[arm] = score(w, tr)
                    if arm.endswith("_shadow"):
                        base = results[arm.removesuffix("_shadow")][offset]
                        assert (tr.orders, tr.reviews, tr.send) == (base.orders, base.reviews, base.send)
                log.write(json.dumps(entry, separators=(",", ":"))+"\n")
            print(f"block {j+1}, {BLOCK} complete scenes checked", flush=True)
    write_json(WORK/"timing.json", dict(device=machine(), samples=times))
    # Separate evaluator run after all decisions have been committed.
    write_json(WORK/"oracle.json", [ceiling(w) for w in worlds() if w.truth])


def ceiling(w):
    # Omniscient diagnostic: inspect every available in-event frame; no return path.
    reads = [inspect_roi(f, w.key) for f in w.frames if f.capture in w.truth]
    hits = [r for r in reads if r.state == "in"]
    reason = ("no_frame" if not reads else "no_match" if not hits else
              "late_only" if not decide(hits) else "possible")
    return dict(scene=w.name, reason=reason)


def summarize(group, scene, rows):
    counts = Counter(r["outcome"] for r in rows)
    events = [r for r in rows if r["event"]]
    blanks = [r for r in rows if not r["event"]]
    false = sum(r["error"] for r in blanks)
    n, e = len(rows), len(events)
    esc = Counter(r["outcome"] for r in events)
    def bucket(c):
        return {k: c[k] for k in ("correct", "wrong", "abstain", "timeout", "unknown")}
    return dict(group=group, scene=scene, denominator=dict(all=n, events=e, no_event=n-e),
                unit="scenes, checks, %, ms", outcomes=bucket(counts), event_outcomes=bucket(esc),
                hit_pct=round(100*esc["correct"]/e, 4) if e else None,
                false_triggers=false, false_pct=round(100*false/(n-e), 4) if n-e else None,
                missed_deadline=sum(r["miss"] for r in events),
                untracked_events=sum(not r["tracked"] for r in events),
                zero_windows_events=(sum(not r["forecasts"] for r in events)
                                     if group in (B, SHUFFLE) else None),
                no_usable_review_events=sum(r["unverified"] for r in events),
                no_grid_events=sum(r["no_grid_hit"] for r in events),
                late_positive_events=sum(r["late"] for r in events),
                active_polls=sum(r["polls"] for r in rows),
                fallback_polls=(sum(r["fallback"] for r in rows) if group in (B, SHUFFLE) else None),
                frames=sum(r["frame_count"] for r in rows),
                orders=sum(r["orders"] for r in rows), forced=sum(r["forced"] for r in rows),
                checks=sum(r["checks"] for r in rows), post_send_checks=sum(r["post_send"] for r in rows),
                stale_checks=sum(r["stale_reads"] for r in rows),
                unknown_checks=sum(r["unknown_reads"] for r in rows),
                latency_ms=timing_summary([r["latency"] for r in events if r["latency"] is not None]),
                check_delivery_ms=timing_summary([t for r in rows for t in r["delivery"]]))


def pairing(pairs, arm, scenario, bootstrap=False):
    events = [p for p in pairs if p[B]["event"]]
    wins, losses, strata, both = [], [], defaultdict(list), 0
    for p in events:
        ref, b = p[arm], p[B]
        assert b["scene"] == ref["scene"] and ref["event"]
        x, y = b["outcome"] == "correct", ref["outcome"] == "correct"
        both += x and y
        strata[(b["mechanism"], b["phase"])].append(int(x)-int(y))
        if x != y:
            (wins if x else losses).append(b["scene"])
    n = len(events)
    gap = round(100*(len(wins)-len(losses))/n, 4) if n else None
    result = dict(group=f"forecast - {arm}", scene=scenario, denominator=n, unit="events, pp",
                  gain=len(wins), loss=len(losses), both=both, neither=n-both-len(wins)-len(losses),
                  delta_pp=gap)
    if bootstrap:
        rng = Random(880103)
        samples = sorted(sum(sum(rng.choices(s, k=len(s))) for s in strata.values())
                         for _ in range(BOOT))
        result.update(ci95_pp=[round(100*samples[ceil(q*BOOT)-1]/n, 4) for q in (0.025, 0.975)],
                      won=sorted(wins), lost=sorted(losses))
    return result


def analyze(pairs, times, oracle):
    cfg, best = settings()
    n = len(pairs)
    assert n == len(HOLD)*COUNT == len({p[B]["scene"] for p in pairs})
    sections = {"all": pairs}
    for m in HOLD:
        sections[m] = [p for p in pairs if p[B]["mechanism"] == m]
    for ph in range(4):
        sections[f"phase{ph}"] = [p for p in pairs if p[B]["phase"] == ph]
    summary = [summarize(a, name, [p[a] for p in ps]) for name, ps in sections.items()
               for a in (ARMS if name == "all" else ARMS[:5])]
    overall = {s["group"]: s for s in summary if s["scene"] == "all"}
    costs = {}
    for a, measured in times["samples"].items():
        cpu = measured["block_cpu_ms"]
        wall = measured["wall_us"]
        assert len(wall) == REPS*n == len(cpu)*BLOCK
        costs[a] = dict(scene="all", group=a, denominator=len(wall), unit="ms per scene",
                        wall_ms=timing_summary([round(us/1000, 6) for us in wall]),
                        avg_cpu_ms=round(sum(cpu)/len(wall), 6),
                        block_means_cpu_ms=timing_summary([round(t/BLOCK, 6) for t in cpu]),
                        over_41_wall=sum(us > CPU_MS*1000 for us in wall))
    paired = {a: pairing(pairs, a, "all", True) for a in (A, TIMER, CURRENT, SHUFFLE)}
    splits = {name: pairing(ps, best, name) for name, ps in sections.items() if name != "all"}
    main = paired[best]
    phases = sum(splits[f"phase{i}"]["delta_pp"] > 0 for i in range(4))
    mechs = [splits[m]["delta_pp"] for m in HOLD if splits[m]["denominator"]]
    cap_ok = all(costs[a]["avg_cpu_ms"] <= CPU_MS and overall[a]["checks"] == (1+cfg.k)*n
                 for a in ARMS[1:])
    errors = overall[B]["outcomes"]["wrong"]
    if errors or not cap_ok or main["ci95_pp"][1] < 5 or phases == 1:
        verdict = "降为诊断"
    elif (main["delta_pp"] >= 5 and main["ci95_pp"][0] > 0 and phases == 4
          and sum(d > 0 for d in mechs)*2 >= len(mechs)
          and all(paired[a]["delta_pp"] > 0 for a in (TIMER, CURRENT, SHUFFLE))):
        verdict = "建议继续"
    else:
        verdict = "证据不足"
    assert all(p[a]["checks"] == 1+cfg.k for p in pairs for a in ARMS[1:])
    assert all(p[a][k] == p[a+"_shadow"][k] for p in pairs for a in (TIMER, CURRENT)
               for k in ("inspected", "send", "outcome"))
    assert {o["scene"] for o in oracle} == {p[B]["scene"] for p in pairs if p[B]["event"]}
    possible = {o["scene"] for o in oracle if o["reason"] == "possible"}
    assert all(p[B]["scene"] in possible for p in pairs for a in ARMS if p[a]["outcome"] == "correct")
    return dict(verdict=verdict, comparisons=summary, paired=paired, vs_primary=splits,
                costs=costs, matched_decisions=True, resource_pass=cap_ok,
                oracle_only=dict(denominator=len(oracle), unit="events",
                                 breakdown=dict(Counter(o["reason"] for o in oracle))))


def read_rows():
    with (WORK/"decisions.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def replay():
    cfg, _ = settings()
    # Re-execute starting from the frozen seeds, without wall/CPU claims.
    rows, oracle = [], []
    for w in worlds():
        row = {}
        for arm in ARMS:
            tr = execute(w, arm, cfg)
            audit(w, tr, arm, cfg)
            row[arm] = score(w, tr)
        rows.append(row)
    for w in worlds():
        if w.truth:
            oracle.append(ceiling(w))
    return json.loads(json.dumps(rows)), oracle


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("lock", "measure", "replay"):
        group.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if args.lock:
        lock()
    else:
        if args.measure:
            measure()
        if args.replay:
            r, o = replay()
            assert r == read_rows() and o == load(WORK/"oracle.json")
            print("Replayed all decisions and separate ceiling.")
        analysis = analyze(read_rows(), load(WORK/"timing.json"), load(WORK/"oracle.json"))
        write_json(WORK/"analysis.json", analysis)
        print(analysis["verdict"], analysis["paired"][settings()[1]], analysis["oracle_only"])
        for a in ARMS:
            print(a, analysis["costs"][a])
