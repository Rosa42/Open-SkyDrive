"""Replay both passes, then regrade using a different raster reader and a minimal event ledger."""
from collections import Counter
import argparse
import json
import re
import subprocess
from hashlib import sha256

import study
from challenge import FRESH, check, experiment
from develop import HERE, OUT, ROOT, WORK
from publish import build_result, changes, examples
from study import ARMS, B, CURRENT, TIMER, load, pairing, summarize


def independent_read(f, key):
    # Alternative reader: locate fiducials first, compare the remaining glyph rows.
    xs = [i for i, bit in enumerate(f.pixels.rows[0]) if bit and
          tuple(row[i] for row in f.pixels.rows[1:]) == key[1:]]
    if len(xs) != 1:
        return None
    return bool(f.pixels.band[xs[0]])


def regrade(rows):
    for w, entries in zip(study.worlds(), rows, strict=True):
        pixels = {f.capture: (independent_read(f, w.key), f.fine_at) for f in w.frames}
        for a in ARMS:
            row = entries[a]
            assert row["event"] == bool(w.truth)
            assert row["scene"] == w.name
            assert row["checks"] == len(row["inspected"]) == (1 if a == "original" else 3)
            seen = [(pixels[t][1], t, pixels[t][0]) for t in row["inspected"]]
            live = sorted((at, t, state) for at, t, state in seen
                          if state is not None and at+4 <= 1000 and at-t <= 96)
            sent = next(([t, at+4] for at, t, state in live if state), None)
            assert sent == row["send"]
            if sent:
                label = "correct" if sent[0] in w.truth else "wrong"
            elif any(state for _, _, state in seen):
                label = "timeout"
            elif not live:
                label = "unknown"
            else:
                label = "abstain"
            assert row["outcome"] == label
            assert row["miss"] == (bool(w.truth) and label != "correct")
            if a.endswith("_shadow"):
                ref = entries[a.removesuffix("_shadow")]
                assert all(ref[k] == row[k] for k in ("inspected", "send", "outcome"))


def verify_pass(pub, fresh, local):
    rows, oracle = study.replay()
    regrade(rows)
    root = FRESH if fresh else WORK
    if (root/"decisions.jsonl").exists():
        assert rows == study.read_rows() and oracle == load(root/"oracle.json")
        timing = load(root/"timing.json")
        analysis = study.analyze(rows, timing, oracle)
        assert analysis == load(root/"analysis.json")
        if local:
            costs = pub["costs"] if fresh else pub["development"]["initial_costs"]
            assert costs == analysis["costs"]
    comp = pub["comparisons"] if fresh else pub["development"]["initial_comparisons"]
    for c in comp:
        key, a = c["scene"], c["group"]
        matches = [p[a] for p in rows if key == "all" or p[a]["mechanism"] == key
                   or key == "phase"+str(p[a]["phase"])]
        stats = summarize(a, key, matches)
        assert all(c[k] == v for k, v in stats.items())
        assert sum(c["outcomes"].values()) == c["denominator"]["all"]
        assert sum(c["event_outcomes"].values()) == c["denominator"]["events"]
    main = pairing(rows, CURRENT, "all", True)
    if fresh:
        for arm in ("original", TIMER, CURRENT, "shuffled"):
            assert pairing(rows, arm, "all", True) == pub["paired"][arm]
        assert pub["changed_decisions_ms"] == changes(rows)
        assert pub["oracle_only"]["breakdown"] == Counter(o["reason"] for o in oracle)
        assert pub["verdict"] == "降为诊断" and main["ci95_pp"][1] < pub["budget"]["minimum_gain_pp"]
        assert pub["counterexamples"] == json.loads(json.dumps(examples()))
        assert pub["diagnostic_wall"]["inspect_roi"]["n"] == sum(p[B]["checks"] for p in rows)
    else:
        assert main == pub["development"]["paired_vs_current"]
    print(root.name, "independent grades", len(rows)*len(ARMS), "events", len(oracle),
          "gained", main["gain"], "lost", main["loss"], "95% pp", main["ci95_pp"])
    return {p[B]["scene"] for p in rows}


def scope():
    def git(*args):
        return subprocess.check_output(["git", "-c", "core.quotepath=false", *args],
                                       cwd=ROOT).decode("utf-8").splitlines()
    assert git("rev-parse", "HEAD") == [study.BASE]
    for line in (WORK/"inputs.txt").read_text(encoding="utf-8-sig").splitlines():
        path, expected = line.split()
        assert sha256((ROOT/path).read_bytes()).hexdigest() == expected.lower()
    before = set((WORK/"before.txt").read_text(encoding="utf-8-sig").splitlines())
    now = set(git("status", "--porcelain=v1", "-uall"))
    assert not before-now, before-now
    own = tuple(d.relative_to(ROOT).as_posix()+"/" for d in (HERE, OUT, WORK))
    concurrent = ("benchmarks/decision_studies/", "specs/13-adaptive/research/parallel-studies/out/")
    outside = [p for p in now-before if not p[3:].startswith(own)]
    assert all(p.startswith("?? ") and p[3:].startswith(concurrent)
               and re.search("/(01-attribution|02-memory|04-intervention)/", p) for p in outside), outside
    assert {p.name for p in OUT.iterdir()} == {"REPORT.md", "result.json", "timeline.html"}
    assert not any(p.is_dir() for p in HERE.iterdir())
    print("Scope:", len(now-before)-len(outside), "own visible files,", len(outside),
          "concurrent sibling files; baseline and 9 read-only inputs unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="also match original timing samples")
    parser.add_argument("--scope", action="store_true", help="compare with the initial workspace snapshot")
    args = parser.parse_args()
    check()
    data = load(OUT/"result.json")
    assert data["study"] == "03-value" and data["base_commit"] == study.BASE
    initial = verify_pass(data, False, args.local)
    with experiment():
        new = verify_pass(data, True, args.local)
    assert not initial & new
    if args.local:
        assert data == json.loads(json.dumps(build_result()))
    html = (OUT/"timeline.html").read_text(encoding="utf-8")
    assert html.count("<svg ") == html.count("</svg>") == 2
    assert all(s in html for s in ("TURN-275", "FAST-355", "398–406", "798–811", "822.5–842.5"))
    assert "http:" not in html and "https:" not in html
    for path in (HERE/"README.md", OUT/"REPORT.md"):
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            assert (path.parent/link.split("#")[0]).is_file(), link
    if args.scope:
        scope()
    print("PASS: disjoint scenes, evidence, scores, budgets, paired bootstrap, cases, links.")
