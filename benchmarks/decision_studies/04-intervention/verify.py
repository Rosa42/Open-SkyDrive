"""Audit frozen evidence, independently check accounting and optionally replay."""
import argparse
import hashlib
import json
from collections import Counter

from collect import WORK, OUT, ROOT, raw, read_json, trials, freeze
from diagnostics import diagnostics
from grade import aggregate, timings
from online import GROUPS
from simulator import DEV, HELD, BLIND, cases


def fingerprint(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit(data, result):
    # Use endpoint triplets and the task to rederive truth, utility and completion.
    keys = {(c.key, g): c for c in cases(DEV + HELD + BLIND) for g in GROUPS}
    assert len(keys) == len(data) == 2640
    totals = {g: Counter() for g in GROUPS}
    counts = Counter()
    fixed = {}
    for record in data:
        group, name = record["group"], record["case"]
        c = keys.pop((name,group))
        path = record["rows"]
        assert 4 <= len(path) <= 12
        x, sent, probes = c.start, 0, 0
        error = None
        wrong_any = False
        for j, r in enumerate(path):
            assert x == r["before"] and j+1 == r["turn"]
            a = r["action"]
            assert a in (-1, 0, 1) and r["forecast"] == r["hypotheses"][a+1]
            sent += a != 0
            probes += r["probe"]
            neg, hold, pos = r["ends"]
            y = r["ends"][a+1]
            assert y == r["after"]
            assert r["done"] == (not a and x == y == c.goal)
            assert not r["done"] or j == len(path)-1
            trace = r["trace"]
            assert trace["verified"] == (j+1)*300
            assert trace["observation"][1] <= j*300 <= trace["observation"][2]
            assert trace["receipt"][2] < trace["readback"][0][0]
            assert all(cap <= ready <= trace["verified"] <= expire for cap,ready,expire in trace["readback"])
            assert r["mismatch"] == (r["forecast"] != r["visible"])
            if neg == hold == pos:
                source = "?" if hold == x else "drift"
            else:
                assert hold == x
                source = "+" if (pos-neg) % 15 in (1,2) else "-"
            assert r["truth"] == source
            if r["claim"] != "?":
                if error is None:
                    error = source != r["claim"]
                wrong_any |= source != r["claim"]
            x = y
        assert sent <= 10 and probes <= GROUPS[group]
        done = path[-1]["done"]
        assert done or len(path) == 12
        counts[group] += len(path)
        check = record["fixed"]
        assert check["turn"] == 4
        signature = (check["before"], check["ends"])
        assert signature == fixed.setdefault(name, signature)
        if c.mechanism in HELD:
            totals[group].update(complete=int(done), net=100*done-2*sent-len(path),
                                 wrong=int(error is True), any_wrong=int(wrong_any))
    for row in result["comparisons"]:
        for name in ("task","attribution"):
            assert sum(row[name].values()) == row["n"]
        if row["scenario"] == "held":
            tally = totals[row["group"]]
            assert row["task"]["correct"] == tally["complete"]
            assert row["net_mean"] == round(tally["net"]/144,4)
            assert row["attribution"]["wrong"] == tally["wrong"]
            assert row["any_wrong"] == tally["any_wrong"]
    assert counts == Counter({r["group"]:r["n"] for r in result["timings"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="rebuild every fixed and closed history in memory")
    args = parser.parse_args()
    assert __debug__, "run without -O"
    result = read_json(OUT/"result.json")
    assert result["source_sha256_lf"] == freeze() == read_json(WORK/"frozen.json")
    data = raw("all")
    audit(data, result)
    assert result["trials_sha256"] == fingerprint(data)
    summary = aggregate(data)
    assert all(result[k] == v for k,v in summary.items())
    assert result["diagnostics"] == diagnostics(data)
    times = read_json(WORK/"all-timing.json")
    recalculated = timings(times)
    assert sum(x["n"] for x in recalculated) == len(times)
    if fingerprint(times) == result["timing_sha256"]:
        assert result["timings"] == recalculated
        print("Original timing quantiles reproduced")
    else:
        print("New timing run, not compared to historical wall time")
    if args.replay:
        for i,(record, rebuilt) in enumerate(zip(data, trials(DEV + HELD + BLIND, None), strict=True)):
            assert fingerprint(record) == fingerprint(rebuilt), i
        print("Fresh simulation agrees for every fixed and closed path")
    for name in ("REPORT.md", "branches.html"):
        assert (OUT/name).is_file()
    assert OUT.resolve() == (ROOT/"specs/13-adaptive/research/parallel-studies/out/04-intervention").resolve()
    print(len(data), "paired records checked,", len(times), "closed turns,", len(summary["comparisons"]),
          "summary rows,", len(summary["paired"]), "paired contrasts")


if __name__ == "__main__":
    main()
