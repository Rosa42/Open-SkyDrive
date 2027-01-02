"""Recompute scenario, version and paired summaries; support atomic, no-overwrite archives."""

from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import random
from statistics import fmean
from tempfile import TemporaryDirectory

from .plan import canonical, digest, require, schedule
from .receipts import COUNTS, audit


def interval(deltas):
    """Resample complete per-task pairs. Not a model-seed or cross-domain interval."""
    rng = random.Random(150071)
    n = len(deltas)
    if n < 2:
        return None
    if min(deltas) == max(deltas):
        return [100 * deltas[0]] * 2
    means = sorted(100 * fmean(rng.choices(deltas, k=n)) for _ in range(5000))
    return [means[125], means[4874]]


def paired(pairs):
    changes = [a["reward"] - b["reward"] for a, b in pairs]
    return dict(
        n=len(changes),
        gain_pp=100 * fmean(changes),
        interval95_pp=interval(changes),
        improved=sum(v > 0 for v in changes),
        worse=sum(v < 0 for v in changes),
        rescued=sum(a["reward"] == 1 and b["reward"] < 1 for a, b in pairs),
        regressed=sum(b["reward"] == 1 and a["reward"] < 1 for a, b in pairs),
        first_gain_pp=100 * fmean(a["first"] - b["first"] for a, b in pairs),
    )


def summary(rows, usage):
    issues = Counter(r["status"] for r in rows if r["status"] != "scored")
    serious = sum(r.get("serious", False) for r in rows)
    arms = {}
    coverage = {}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["phase"], r["arm"])].append(r)
    valid = not issues and not serious
    for (phase, arm), planned in groups.items():
        key = phase + "/" + arm
        present = [r for r in planned if r["status"] != "missing"]
        scored = [r for r in present if r["status"] == "scored"]
        totals = {k: sum(r[k] for r in present) for k in (*COUNTS, "calls", "tokens", "elapsed_ms")}
        totals["memory_bytes"] = max((r["memory_bytes"] for r in present), default=None)
        scenes = {r["scene"] for r in planned}
        used = {r["scene"] for r in present if r["adopted"]}
        unclear = {r["scene"] for r in planned if r["status"] == "missing" or r.get("unknown_choice")} - used
        totals.update(
            planned=len(planned),
            recorded=len(present),
            scored=len(scored),
            scenes=len(scenes),
            covered=len(used),
            unknown_scenes=len(unclear),
            zero=len(scenes - used - unclear),
            coverage=len(used) / len(scenes) if not unclear else None,
        )
        if valid:
            totals.update(
                mean=fmean(r["reward"] for r in scored),
                full=fmean(r["reward"] == 1 for r in scored),
                first=fmean(r["first"] for r in scored),
            )
        arms[key] = totals

    by_version = defaultdict(list)
    for v in usage:
        by_version[v["arm"], v["version"]].append(v)
    for (arm, k), events in by_version.items():
        size = arms["contrast/" + arm]["planned"]
        guard = events[0]["kind"] == "guard"
        field = "guard_triggered" if guard else "adopted"
        used = sum(bool(v[field]) for v in events)
        unclear = size - len(events) + sum(bool(v["unknown_choice"]) and not v[field] for v in events)
        coverage[arm + "/" + k] = dict(
            skill=events[0]["skill"],
            kind=events[0]["kind"],
            planned=size,
            calls=sum(v[field] for v in events),
            covered=used,
            unknown=unclear,
            zero=size - used - unclear,
            coverage=used / size if not unclear else None,
        )
    out = dict(
        suite=rows[0]["suite"],
        complete_and_safe=valid,
        issues=dict(issues),
        serious=serious,
        arms=arms,
        versions=coverage,
    )
    if not valid:
        return out, []
    contrasts = {(r["scene"], r["arm"]): r for r in rows if r["phase"] == "contrast"}
    comparisons = {}
    per_scene = []
    for a, b in ("DB", "DA", "BA", "CA"):
        pairs = [(r, contrasts[(r["scene"], b)]) for r in groups["contrast", a]]
        comparisons[a + "-" + b] = paired(pairs)
        for left, right in pairs:
            per_scene.append(
                dict(
                    scene=left["scene"],
                    domain=left["domain"],
                    contrast=a + "-" + b,
                    gain_pp=100 * (left["reward"] - right["reward"]),
                    rescued=left["reward"] == 1 > right["reward"],
                    regressed=right["reward"] == 1 > left["reward"],
                    first_delta=int(left["first"]) - int(right["first"]),
                    extra_calls=left["calls"] - right["calls"],
                    extra_tokens=left["tokens"] - right["tokens"],
                    extra_ms=left["elapsed_ms"] - right["elapsed_ms"],
                )
            )
    out["contrasts"] = comparisons
    return out, per_scene


def build(batch, config, bank, traces, hosts, *, fixture=None, revoked=()):
    fixture = None if fixture is None else tuple(fixture)
    rows, usage = audit(batch, config, bank, traces, hosts, fixture=fixture, revoked=revoked)
    report, changes = summary(rows, usage)
    return {"scenarios": rows, "versions": usage, "differences": changes, "summary": report}


def preregister(batch, config, bank, *, fixture=None):
    """Trusted driver keeps this separate from the eventual evidence digest."""
    plan = schedule(batch, fixture=fixture)
    return digest(dict(batch=batch, config=config, bank=bank, fixture=fixture, plan=digest([asdict(t) for t in plan])))


def archive(dest, batch, config, bank, traces, hosts, *, expected_plan, fixture=None, revoked=()):
    """Publish a whole validated batch to a NEW directory. Failures leave prior batches intact."""
    dest = Path(dest)
    require(not dest.exists(), "batch already exists")
    fixture = None if fixture is None else tuple(fixture)
    plan = schedule(batch, fixture=fixture)
    traces = list(traces)
    hosts = list(hosts)
    products = build(batch, config, bank, traces, hosts, fixture=fixture, revoked=revoked)
    root = dict(batch=batch, config=config, bank=bank, fixture=fixture, plan=digest([asdict(t) for t in plan]))
    require(digest(root) == expected_plan, "different pre-registration")
    root.update(preregistered=digest(root), traces=digest(traces), witnesses=digest(hosts))
    require(len(traces) == len(hosts) == len(plan), "incomplete archive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "validated"
        staged.mkdir()
        for name, obj in dict(freeze=root, traces=traces, witnesses=hosts, **products).items():
            data = canonical(obj) if isinstance(obj, dict) else "\n".join(canonical(r) for r in obj)
            path = staged / (name + (".json" if isinstance(obj, dict) else ".jsonl"))
            path.write_text(data + "\n", encoding="utf-8", newline="\n")
        require(not dest.exists(), "concurrent publication")
        staged.rename(dest)
    return digest(root)


def replay(dest, expected, *, revoked=()):
    """Require an out-of-band freeze ID. Compare rederived aggregates, including every denominator."""
    dest = Path(dest)

    def lines(name):
        return [json.loads(line) for line in (dest / (name + ".jsonl")).read_bytes().splitlines()]

    root = json.loads((dest / "freeze.json").read_bytes())
    require(digest(root) == expected, "wrong freeze")
    require(
        root["preregistered"]
        == digest({k: v for k, v in root.items() if k not in ("preregistered", "traces", "witnesses")}),
        "pre-registration drift",
    )
    traces, hosts = lines("traces"), lines("witnesses")
    require(root["traces"] == digest(traces) and root["witnesses"] == digest(hosts), "evidence drift")
    fixture = root["fixture"]
    plan = schedule(root["batch"], fixture=fixture)
    require(root["plan"] == digest([asdict(t) for t in plan]), "roster changed")
    products = build(
        root["batch"],
        root["config"],
        root["bank"],
        traces,
        hosts,
        fixture=fixture,
        revoked=revoked,
    )
    for name, expected_obj in products.items():
        saved = json.loads((dest / "summary.json").read_bytes()) if name == "summary" else lines(name)
        require(digest(expected_obj) == digest(saved), "aggregate mismatch")
    return products["summary"]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("freeze_id")
    args = p.parse_args()
    print(json.dumps(replay(args.archive, args.freeze_id), indent=2))
