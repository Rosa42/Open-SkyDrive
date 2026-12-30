"""Materialize instrumented maps for development only. The cache is never needed by demo.py."""

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import psutil
import onnx
import onnxruntime as ort
from tower import HERE, Tower, elapsed

DATA = Path(os.environ.get("SPATIAL_FRAMES", Path(os.environ["TEMP"]) / "sky-arena-study-1229/train"))
CACHE = Path(os.environ.get("SPATIAL_CACHE", Path(os.environ["TEMP"]) / "sky-spatial-88561f6"))
RESULTS = HERE / "results"
LEVEL = HERE.parents[1] / ".scratch/arena-edge/penguin-study/refined/before-0523.jpg"
SIZES = {"main": (480, 288), "native": (960, 672), "tiny": (192, 144)}
DEVELOPMENT = {
    "A1": [335, 343, 350, 358, 365],
    "A2": [385, 437, 490, 545, 605],
    "B3": [308, 320, 332, 345, 356, 385],
    "E3": [180, 198, 216, 234, 252],
}
OLD = ["A2-230", "E3-230", "A2-590", "E3-810", "level"]
AUG = ["shift", "scale", "rotate", "edit"]


def read(key):
    name = key.split("_")[0]
    path = LEVEL if name == "level" else DATA / name.split("-")[0] / f"{int(name.split('-')[1]):05d}.jpg"
    im = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_COLOR)
    if im is None:
        raise ValueError(key)
    if "_" not in key:
        return im
    variant = key.split("_")[1]
    if variant == "edit":
        # Fixed central rectangle to test whether unchanged tokens can be reused.
        h, w = im.shape[:2]
        im[h * 2 // 5 : h * 3 // 5, w * 2 // 5 : w * 3 // 5] = 127
        return im
    return cv.warpAffine(im, affine(variant, im.shape), im.shape[1::-1], borderValue=(128, 128, 128))


def affine(variant, shape):
    h, w = shape[:2]
    if variant == "shift":
        return np.float32([[1, 0, 31], [0, 1, -17]])
    return cv.getRotationMatrix2D((w / 2, h / 2), 9 if variant == "rotate" else 0, 0.8 if variant == "scale" else 1)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def load(key, mode="main"):
    with np.load(CACHE / mode / (key + ".npz")) as data:
        return {n: data[n] for n in data.files if n != "transform"}, data["transform"]


def quant(a):
    return dict(n=len(a), p50_p95_p99=np.percentile(a, [50, 95, 99]).round(4).tolist()) if len(a) else {"n": 0}


def run(mode):
    setting = {"holdout": "main", "large": "native"}.get(mode, mode)
    keys = list(OLD)
    if mode == "main":
        keys += [f"{scene}-{i}" for scene, ids in DEVELOPMENT.items() for i in ids]
        keys += [f"{key}_{a}" for key in OLD[2:4] for a in AUG]
    elif mode == "large":
        keys = [f"{scene}-{i}" for scene, ids in DEVELOPMENT.items() for i in ids] + [f"B1-{i}" for i in range(1, 7)]
    elif mode == "holdout":
        keys = [f"B1-{i}" for i in range(1, 7)]
    elif mode == "tiny":
        keys += ["A2-437", "E3-216"] * 5
    cache = CACHE / setting
    cache.mkdir(parents=True, exist_ok=True)
    e = Tower(SIZES[setting])
    proc = psutil.Process()
    info = dict(
        size=e.size,
        versions=[platform.python_version(), np.__version__, cv.__version__, onnx.__version__, ort.__version__],
        providers=e.vision.get_providers(),
        cpu=platform.processor(),
        threads=6,
        verified=e.verified,
        load_ms=e.load_ms,
        verify_ms=e.verify_ms,
        rows=[],
    )
    print(setting, e.load_ms, flush=True)
    for key in keys:
        im = read(key)
        a = proc.cpu_times()
        t = perf_counter()
        features, xy, ms = e.forward(im)
        duration = elapsed(t)
        b = proc.cpu_times()
        dr = features["L16"]
        h, w, c = dr.shape
        check = dr.reshape(h // 3, 3, w // 3, 3, c).mean((1, 3))
        pool_err = float(np.abs(check - features["Pool"]).max())
        slot_err = float(np.abs(e.project(features["Pool"]) - features["Slots"]).max())
        if pool_err > 0.002 or slot_err > 0.00001:
            raise RuntimeError((pool_err, slot_err))
        info["rows"].append(
            dict(
                key=key,
                bgr_sha256=hashlib.sha256(im).hexdigest(),
                ms=ms,
                cpu_ms=round((b.user + b.system - a.user - a.system) * 1000, 4),
                wall_ms=duration,
                pool_err=pool_err,
                slot_err=slot_err,
                rss_mib=round(proc.memory_info().rss / 2**20, 2),
            )
        )
        np.savez(cache / (key + ".npz"), transform=xy, **features)
        print(key, ms, flush=True)
    rows = info["rows"][1:]
    info.update(
        calls=e.calls,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        warm={k: quant([r["ms"][k] for r in rows]) for k in ms},
        avg_cores=sum(r["cpu_ms"] for r in rows) / sum(r["wall_ms"] for r in rows),
        map_bytes={k: v.nbytes for k, v in features.items()},
    )
    save(RESULTS / (mode + ".json"), info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=[*SIZES, "holdout", "large"])
    run(p.parse_args().mode)
