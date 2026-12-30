"""Run single-threaded from the repo root. Only development is allowed before freeze."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from datetime import datetime, timezone

import cv2 as cv
import numpy as np

from scenes import CASES, SPLITS, make
from study import AUTOMATIC, evaluate, finish_ms, measure, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TMP = ROOT/".scratch/decision-studies/01-attribution"
OUT = ROOT/"specs/13-adaptive/research/parallel-studies/out/01-attribution"
FILES = ("PLAN.md", "observer.py", "scenes.py", "study.py", "run.py", "test_study.py")
LOCK = HERE/"frozen.json"
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def hashes():
    return {name: sha256((HERE/name).read_text(encoding="utf8").encode()).hexdigest() for name in FILES}


def check_lock():
    if read(LOCK)["lf_sha256"] != hashes():
        raise RuntimeError("Frozen files changed. Do not reuse holdout for tuning.")


def image_hashes(scene):
    return [sha256(image.tobytes()).hexdigest() for image in scene.images]


def experiment(layout):
    if layout != "field" or LOCK.exists():
        check_lock()
    start = datetime.now(timezone.utc).isoformat()
    # Warm-up uses development pixels only. Rotate algorithm order within opportunities.
    warm = make("field", 0, "focus")
    for mode in AUTOMATIC + ("oracle",):
        measure(warm, mode)
    stats = {m: [] for m in AUTOMATIC + ("oracle",)}
    with (TMP/f"{layout}.jsonl").open("w", encoding="utf8") as stream:
        for n, seed in enumerate(SPLITS[layout]):
            for k, case in enumerate(CASES):
                scene = make(layout, seed, case)
                at = (n*len(CASES)+k) % len(AUTOMATIC)
                groups = {}
                for mode in AUTOMATIC[at:] + AUTOMATIC[:at] + ("oracle",):
                    rows, ns = measure(scene, mode)
                    score = evaluate(scene, rows, finish_ms(ns))
                    groups[mode] = dict(rows=rows, cost_ns=ns, score=score)
                    stats[mode].append(score)
                evidence = dict(seed=seed, case=case, goal=asdict(scene.goal),
                                pixels=image_hashes(scene), truth=scene.truth,
                                physical=scene.physical, reason=scene.reason, groups=groups)
                stream.write(json.dumps(evidence, separators=(",", ":"), allow_nan=False)+"\n")
    meta = dict(start=start, end=datetime.now(timezone.utc).isoformat(), lf_sha256=hashes(),
                python=sys.version.split()[0], platform=platform.platform(),
                numpy=np.__version__, opencv=cv.__version__, cv_threads=cv.getNumThreads(),
                opencl=cv.ocl.useOpenCL())
    write(TMP/f"{layout}.meta.json", meta)
    for mode, scores in stats.items():
        s = summarize(scores)
        print(layout, mode, s["outcomes"], "misbound", s["misbound"], "unknown", s["unknown"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["dev", "freeze", "holdout"])
    args = parser.parse_args()
    TMP.mkdir(exist_ok=True, parents=True)
    if args.action == "dev":
        experiment("field")
    elif args.action == "freeze":
        if LOCK.exists():
            check_lock()
            return
        if any((TMP/f"{s}.jsonl").exists() for s in ("vertical", "lists")):
            raise RuntimeError("Holdout files predate freeze")
        if read(TMP/"field.meta.json")["lf_sha256"] != hashes():
            raise RuntimeError("Re-run development with final files")
        write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), lf_sha256=hashes()))
    else:
        for layout in ("vertical", "lists"):
            experiment(layout)


if __name__ == "__main__":
    main()
