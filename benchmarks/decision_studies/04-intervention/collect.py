"""Run an isolated suite, or reconstruct every deterministic trial and compare."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

from grade import aggregate, timings
from online import GROUPS
from simulator import DEV, HELD, BLIND, cases, run, fixed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = ROOT / ".scratch/decision-studies/04-intervention"
OUT = ROOT / "specs/13-adaptive/research/parallel-studies/out/04-intervention"
SOURCES = ("online.py", "simulator.py", "grade.py", "test_study.py", "collect.py")


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze():
    return {name: sha(HERE / name) for name in SOURCES}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def trials(names, samples):
    for c in cases(names):
        for g in GROUPS:
            yield dict(case=c.key, kind=c.kind, mechanism=c.mechanism, group=g, goal=c.goal,
                       rows=run(c, g, timings=samples), fixed=fixed(c, g))


def raw(label):
    with gzip.open(WORK / f"{label}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def collect(label):
    WORK.mkdir(exist_ok=True, parents=True)
    names = DEV if label == "dev" else DEV + HELD + BLIND
    samples = []
    frozen = freeze()
    if label == "all":
        save(WORK / "frozen.json", frozen)
    for key in ("TMP", "TEMP", "TMPDIR"):
        os.environ[key] = str(WORK)
    with gzip.open(WORK / f"{label}.jsonl.gz", "wt", encoding="utf-8", compresslevel=2) as f:
        for episode in trials(names, samples):
            f.write(json.dumps(episode, separators=(",", ":")) + "\n")
    assert frozen == freeze()
    data = raw(label)
    save(WORK / f"{label}-timing.json", samples)
    if label == "all":
        summary = aggregate(data)
        summary.update(timings=timings(samples), source_sha256_lf=frozen)
        save(WORK / "summary.json", summary)
    else:
        from grade import compare
        for name in DEV:
            for group in ("direct1", "memory0", "memory1", "memory3"):
                row = compare(group, name, [q for q in data if q["mechanism"] == name])
                print(name, group, row["attribution"], row["task"]["correct"], row["net_mean"])
    print(f"{len(data)} episodes, {len(samples)} measured turns. {label}")


if __name__ == "__main__":
    if sys.argv[1:] not in (["dev"], ["all"]):
        raise SystemExit("Use collect.py dev or collect.py all")
    collect(sys.argv[1])
