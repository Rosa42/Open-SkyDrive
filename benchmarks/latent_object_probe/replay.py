"""Offline rerun into a fresh folder. Inference steps never need an external service."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRATCH = Path(os.environ.get("LATENT_TMP", ROOT / ".scratch/latent-object-probe"))


def launch(*args, capture=False):
    print(">", *args, flush=True)
    cmd = [sys.executable, "-B", str(HERE / args[0]), *args[1:]]
    if capture:
        return subprocess.check_output(cmd)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["check", "synth", "full", "score", "tables"])
    ap.add_argument(
        "--out", type=Path, help="New results directory, or existing extraction directory for score or tables"
    )
    ap.add_argument("--frames", type=Path, default=SCRATCH / "replay", help="Parent of train/ and refined/")
    ap.add_argument("--threads", type=int, default=5)
    args = ap.parse_args()
    out = (args.out or (HERE / "results" if args.mode in ("check", "tables") else SCRATCH / "rerun")).resolve()
    os.environ.update(LATENT_OUT=str(out), LATENT_TMP=str(SCRATCH.resolve()))
    if args.mode == "tables":
        launch("tables.py")
        return
    if args.mode != "synth":
        paths = json.loads((HERE / "results/inputs.json").read_bytes())
        import hashlib

        for file, sha in paths.items():
            if hashlib.sha256((args.frames / file).read_bytes()).hexdigest() != sha:
                raise ValueError(f"Different capture: {file}")
        print(len(paths), "capture files verified.")
        os.environ.update(
            SPATIAL_FRAMES=str((args.frames / "train").resolve()),
            PENGUIN_FRAMES=str((args.frames / "refined").resolve()),
        )
    if args.mode == "check":
        from annotations import prior
        from lab import KEYS, EXTRA, image, digest
        from grounding import label_sets, TRAIN, CLASSES

        ann = prior()
        assert len(ann) == 27 and sum(map(len, ann.values())) == 128
        labels = label_sets()
        assert sum(len(labels[k][c]) for c in CLASSES for k in TRAIN) == 60
        logs = [json.loads((out / (tag + ".json")).read_bytes()) for tag in ("real", "dino-extra", "randreal")]
        keys = {k: r["sha256"] for q in logs for k, r in q["rows"].items()}
        assert set(keys) == set(KEYS + EXTRA)
        for k, sha in keys.items():
            assert digest(image(k)) == sha, k
        print("All real images, derived controls and object counts verified.")
        return
    if args.mode != "score":
        if out.exists() and any(out.iterdir()):
            ap.error("Choose a fresh --out folder for extraction, or use score for existing outputs.")
        out.mkdir(parents=True, exist_ok=True)
        optional = SCRATCH / "perf/onnx/heads.onnx"
        more = ["--heads-onnx", str(optional)] if optional.is_file() else []
        result = launch("verify_weights.py", *more, capture=True)
        json.loads(result)
        (out / "weights.json").write_bytes(result)
        arms = ["syn", "rand", "rand2", "rand3", "dinosyn"]
        if args.mode == "full":
            arms = ["real", "dino", "randreal"] + arms
        for arm in arms:
            launch("extract.py", arm, "--threads", str(args.threads))
            if arm in ("real", "dino"):
                launch("extract.py", arm, "--extra", "--threads", str(args.threads))
    launch("probes.py")
    if args.mode == "synth":
        return
    for name in [
        "measure",
        "plates",
        "discover",
        "alternatives",
        "attention",
        "audit",
        "grounding",
        "localize",
        "refine",
        "compare",
        "explorer",
        "depth",
        "tables",
    ]:
        launch(name + ".py")


if __name__ == "__main__":
    main()
