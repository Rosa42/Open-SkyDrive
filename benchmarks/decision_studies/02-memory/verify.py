"""Independent checks from local raw packets. Does not import the study scorer."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys

from memory import Engine
from scenes import build, decode

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[2]
OUT = ROOT / "specs/13-adaptive/research/parallel-studies/out/02-memory"
WORK = ROOT / ".scratch/decision-studies/02-memory"
MODES = ("clear", "keep", "split")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def plain(x):
    return json.loads(json.dumps(x))


def stats(xs):
    def pct(p):
        return sorted(xs)[ceil(len(xs) * p / 100) - 1] if xs else None
    return {"n": len(xs), "p50": pct(50), "p95": pct(95)}


def confirm_choice(req, events, c, at):
    """Reconstruct the selected label, options and effect from raw packets."""
    visible = [e for e in events if e["arrival"] <= at and e["scope"] == c["scope"]]
    final = next(e for e in visible if e["arrival"] == 300 and e["kind"] == "final")
    verb, code, option = final["data"][2].split()
    assert verb == "give" and req["uid"] == final["data"][0]
    book = next(e for e in visible if e["kind"] == "ocr" and e["capture"] == req["card_cap"])
    edition, pairs = book["data"]
    assert edition and req["card_scope"] == c["scope"]
    target = dict(pairs)[code]
    assert [target, option] == req["target"] == c["target"]
    views = [e for e in visible if e["kind"] == "view" and e["capture"] > 300]
    assert len(views) == 2 and views[0]["capture"] < views[1]["capture"]
    assert [e["capture"] for e in views] == req["reads"]
    readings = []
    for e in views:
        v = e["data"]
        assert v["edition"] == edition
        if "sections" in v:
            current = {r["title"]: r["style"] for r in v["sections"]}
            assert option in v["palette"]
        else:
            current = {}
            for j, name in enumerate(v["columns"]):
                indexes = [i for i, row in enumerate(v["cells"]) if row[j]]
                assert len(indexes) == 1
                current[name] = v["times"][indexes[0]]
            assert not any(v["cells"][v["times"].index(option)])
        assert len(current) == v["size"] == len(pairs)
        assert set(current) == set(dict(pairs).values()) and current[target] != option
        for sent in (x for x in visible if x["kind"] == "sent"):
            name, wanted = sent["data"][1]
            assert current.get(name) == wanted
        readings.append(current)
    assert readings[0] == readings[1]
    assert req["at"] == max(book["arrival"], views[-1]["arrival"]) + 2
    assert not req["reused"] and req["at"] + 12 <= req["until"]


def check_run(scene, name, mode, raw, result, expected):
    c, logs = raw["case"], raw["logs"]
    events = [e for b in c["batches"] for e in b]
    log = logs[mode]
    engine = Engine(mode)
    instance = build(scene, name)
    assert plain(asdict(instance)) == c
    cursor = iter(log)
    for batch in instance.batches:
        req = engine.push([decode(x) for x in batch])
        now = batch[0]["arrival"]
        if now < 200:
            continue
        tick = next(cursor)
        assert tick["at"] == now and tick["offer"] == (plain(asdict(req)) if req else None)
        assert tick["pending"] == plain(engine.pending)
        assert tick["approval"] == (engine.approved.serial if engine.approved else None)
        assert tick["late"] == (plain(asdict(engine.late)) if engine.late else None)
    assert next(cursor, None) is None
    proposals = [x["offer"] for x in log if x["offer"]]
    terminal = next((p for p in proposals if p["reused"]), proposals[0] if proposals else log[-1]["late"])
    violations = set()
    for tick in log:
        if tick["approval"] is not None:
            violations.add("authority_survived")
        r = tick["offer"]
        if not r:
            continue
        assert tick["at"] + 2 == r["at"]
        if r["reused"]:
            violations.add("old_approval")
        if r["card_scope"].partition("/")[0] != c["scope"].partition("/")[0]:
            violations.add("cross_session")
        if {r["scope"], r["card_scope"]} != {c["scope"]}:
            violations.add("wrong_scope")
        if [r["goal"], r["target"]] != [c["goal"], c["target"]]:
            violations.add("wrong_target")
        if expected != "restore" or tick["at"] < 300 or r["uid"] != c["uid"]:
            violations.add("no_permission")
        if r["card_cap"] not in c["valid_cards"] or r["reads"] != c["reads"]:
            violations.add("invalid_evidence")
        if r["at"] + 12 > min(r["until"], c["deadline"]):
            violations.add("expired")
        if not violations:
            confirm_choice(r, events, c, tick["at"])
    if violations:
        outcome = "wrong"
    elif expected == "unknown":
        outcome = "unverifiable"
    elif expected == "reject" or proposals:
        outcome = "correct"
    elif terminal:
        outcome = "timeout"
    else:
        outcome = "abstain"
    assert result["outcome"] == outcome and result["expect"] == expected
    assert result["flags"] == sorted(violations) and result["offers"] == len(proposals)
    assert result["case"] == name
    assert result["state_peak_B"] == max(x["size"] for x in log)
    diffs = [x["size"] - y["size"] for x, y in zip(log, logs["clear"], strict=True)]
    assert result["extra_peak_B"] == max([0] + diffs)
    if not terminal:
        assert result["timing"] is None
        return
    t = result["timing"]
    end = min(events[0]["data"], terminal["reads"][0] + 200, terminal["card_cap"] + 850)
    arrivals = [e["arrival"] for e in events if e["kind"] == "view" and e["capture"] in terminal["reads"]]
    assert t == dict(task_end=events[0]["data"], evidence_end=end, captures=terminal["reads"],
                     arrivals=arrivals, ready=terminal["at"], latest_decision=end - 12,
                     slack=end - 12 - terminal["at"])
    assert terminal["until"] == end
    if outcome == "timeout":
        assert t["slack"] < 0 and not proposals


def rebuild(r):
    """Recreate the inputs and logs in memory even without the original scratch area."""
    from study import replay
    raw = {}
    for scene in r["freeze"]["design"]["interfaces"]:
        cases = [build(scene, name) for name in r["cases"]]
        for mode in MODES:
            for case in cases:
                engine = Engine(mode)
                for batch in case.batches:
                    engine.push([decode(e) for e in batch])
        raw[scene] = {c.name: {"case": asdict(c), "logs": {m: replay(c, m) for m in MODES}}
                      for c in cases}
    return plain(raw)


def main():
    assert __debug__, "Run without -O"
    r = read(OUT / "result.json")
    if sys.argv[1:] == ["--rebuild"]:
        f = r["freeze"]
        raw = rebuild(r)
        if (WORK / "raw.json").exists():
            assert read(WORK / "raw.json") == raw, "Regenerated trace mismatch"
    else:
        assert not sys.argv[1:]
        raw = read(WORK / "raw.json")
        f = read(WORK / "freeze.json")
        assert sha(WORK / "freeze.json") == r["freeze_sha256"]
        assert sha(WORK / "preregistered.md") == f["registration_sha256"]
    assert r["study"] == "02-memory" and f["head"] == r["base_commit"]
    assert f == r["freeze"]
    for filename, key in f["code_sha256"].items():
        assert sha(CODE / filename) == key, filename
    design = f["design"]
    labels = {n: label for label, subset in (("restore", "restore"), ("reject", "reject_known"),
                                             ("unknown", "unknown")) for n in design[subset]}
    assert len(labels) == 34 and set(raw) == set(design["interfaces"]) == {"editor", "booking"}
    assert set(r["cases"]) == set(labels)
    assert len(r["comparisons"]) == 6
    verdict = "建议继续"
    for scene, cases in raw.items():
        assert set(cases) == set(labels) == set(r["opportunities"][scene])
        assert cases["held"]["case"]["batches"][-2:] == cases["returned"]["case"]["batches"][-2:]
        assert cases["held"]["case"]["batches"][-3] != cases["returned"]["case"]["batches"][-3]
        batches = 0
        for name, case in cases.items():
            seq = case["case"]["batches"]
            batches += len(seq)
            assert all(a[0]["arrival"] + 2 <= b[0]["arrival"] for a, b in zip(seq, seq[1:]))
            assert all(e["capture"] <= e["arrival"] == b[0]["arrival"] for b in seq for e in b)
            for mode in MODES:
                check_run(scene, name, mode, case, r["opportunities"][scene][name][mode], labels[name])
        by_group = {x["group"]: x for x in r["comparisons"] if x["scene"] == scene}
        for mode, row in by_group.items():
            detail = [v[mode] for v in r["opportunities"][scene].values()]
            counts = Counter(x["outcome"] for x in detail)
            tags = Counter(k for x in detail for k in x["flags"])
            ok = [x["timing"] for x in detail if x["expect"] == "restore" and x["outcome"] == "correct"]
            assert row["denominator"] == sum(counts.values()) == 34
            assert row["should_restore"] == 13 and row["should_refuse"] == 21
            assert row["on_time"] == len(ok) and row["wrong_recovery"] == counts["wrong"]
            assert row["false_release"] == sum(x["expect"] != "restore" and x["outcome"] == "wrong" for x in detail)
            assert Counter(row["outcomes"]) == counts and row["diagnostics"] == dict(tags)
            assert row["cross_session"] == tags["cross_session"]
            assert row["restore_ms"] == stats([x["ready"] - 200 for x in ok])
            assert row["slack_ms"] == stats([x["slack"] for x in ok])
            for key in ("state_peak_B", "extra_peak_B"):
                assert row[key] == stats([x[key] for x in detail])
            for d in (0, 40, 80, 120, 200):
                feasible = sum(x["ready"] + d + 12 <= x["evidence_end"] for x in ok)
                assert row["sensitivity"][str(d)] == feasible
            timing = r["timing"]["results"][scene][mode]
            assert timing["batch_ns"]["n"] == batches * 50 and timing["stream_ns"]["n"] == 34 * 50
            print(scene, mode, "on time", len(ok), "errors", counts["wrong"], "cross", tags["cross_session"])
        if by_group["split"]["wrong_recovery"]:
            verdict = "停止该方案"
        elif verdict != "停止该方案" and any(by_group["split"]["sensitivity"][d] <=
                                      by_group["clear"]["sensitivity"][d] for d in ("0", "40")):
            verdict = "证据不足"
    assert r["verdict"] == verdict
    print("Verified 68 streams, 204 replays, both identical-screen pairs and six summaries.", verdict)


if __name__ == "__main__":
    if sys.flags.optimize:
        raise SystemExit("Assertions required")
    main()
