"""Replay fixed, unlabelled JPEG inputs. The stage never opens an annotation file."""

from pathlib import Path
import argparse
import hashlib
import json
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf8"))
    if set(manifest) != {"frames"} or not manifest["frames"]:
        raise ValueError("expected unlabelled frames")
    files = []
    for row in manifest["frames"]:
        if set(row) != {"file"} or not isinstance(row["file"], str):
            raise ValueError("file names only, no annotations or other metadata")
        files.append(row["file"])
    if len(set(files)) != len(files):
        raise ValueError("repeated inputs")
    return files


def load(source, name):
    path = (source / name).resolve()
    if not path.is_relative_to(source.resolve()) or path.suffix.lower() not in (".jpg", ".jpeg"):
        raise ValueError("invalid JPEG path")
    data = path.read_bytes()
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("unreadable JPEG")
    return image, hashlib.sha256(data).hexdigest()


def run(args):
    cv.setNumThreads(1)
    names = read_manifest(args.manifest)
    if args.model:
        from florence import RegionCaptioner, REVISION

        captioner = RegionCaptioner(args.model, args.threads)
        observe = captioner.observe
        method = "florence-dense-greedy-" + REVISION
    elif args.ocr:
        sys.path.insert(0, str(ROOT / "packaging/ppocr"))
        from ocr import ScreenOCR

        reader = ScreenOCR("cpu", threads=args.threads)

        def observe(image):
            return [
                {"label": row["text"], "box": row["box"], "confidence": row["confidence"]}
                for row in reader.read(image)["lines"]
                if row["confidence"] >= 0.8
            ]

        method = "ppocr-v5"
    else:
        from freefall.perception.discovery import discover

        observe = discover
        method = "geometry"
    frames = []
    for i, name in enumerate(names):
        im, digest = load(args.source, name)
        start = perf_counter()
        objects = observe(im)
        latency = round(1000 * (perf_counter() - start), 3)
        frames.append(dict(file=name, sha256=digest, objects=objects, ms=latency))
        print(i + 1, len(objects), latency, flush=True)
    output = dict(
        method=method,
        frames=frames,
        ms_p50_p95=np.round(np.percentile([f["ms"] for f in frames], [50, 95]), 3).tolist(),
    )
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--manifest", type=Path, default=Path(__file__).with_name("frames.json"))
    p.add_argument("--threads", type=int, default=4)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--model", type=Path)
    g.add_argument("--ocr", action="store_true")
    run(p.parse_args())
