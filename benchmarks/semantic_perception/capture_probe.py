"""Isolated capture timing only. No policy, action after Start, score, or audio."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from arena_host import ArenaHost, TASKS
from stage import DEFAULT_ROOT, verify


def probe(args):
    data = []
    last = None
    means = []
    with ArenaHost(chrome=args.chrome, audio=False, render=args.render) as host:
        host.prepare(args.task)
        host.start()
        start = perf_counter()
        sample = None
        while perf_counter() - start < args.seconds:
            t = perf_counter()
            image = host.grab_image()
            if image is None:
                raise RuntimeError("scene ended before timing finished")
            end = perf_counter()
            if end - start < args.warmup:
                continue
            ms = 500 * (t + end)
            if last is not None:
                data.append([1000 * (end - t), ms - last])
            last = ms
            sample = image
            means.append(float(cv.mean(cv.cvtColor(image, cv.COLOR_BGR2GRAY))[0]))
        if sample is None or not data:
            raise RuntimeError("no measurement after warmup")
        cv.imencode(".jpg", sample, [cv.IMWRITE_JPEG_QUALITY, 92])[1].tofile(args.output)
    values = np.asarray(data)
    return dict(
        requested=args.render,
        frames=len(data) + 1,
        screenshot_ms=np.percentile(values[:, 0], [50, 95]).round(2).tolist(),
        interval_ms=np.percentile(values[:, 1], [50, 95]).round(2).tolist(),
        over_250=int((values[:, 1] > 250).sum()),
        luminance_span=round(max(means) - min(means), 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--chrome", type=Path)
    parser.add_argument("--render", choices=["default", "d3d11"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists() or not 0 < args.warmup < args.seconds or args.output.suffix != ".jpg":
        parser.error("Use a new .jpg output and a warmup shorter than the measurement.")
    if not verify(DEFAULT_ROOT)["ok"]:
        raise RuntimeError("unverified assets")
    cv.setNumThreads(1)
    print(json.dumps(probe(args)), flush=True)


if __name__ == "__main__":
    main()
