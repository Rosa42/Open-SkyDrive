"""A local JPEG sequence -> versioned spatial state and optional Numpy descriptors."""

import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np

from stream import Stream
from tower import Tower, elapsed
from device import providers
from time import perf_counter

SCALES = {"tiny": (192, 144), "main": (480, 288), "mid": (672, 432), "native": (960, 672)}
DEVICES = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider", "dml": "DmlExecutionProvider"}


def engine(size, device):
    return Tower(SCALES[size], backend=lambda graph, n: providers(graph, n, DEVICES[device], False), lean=True)


def local_menu(model, path):
    if path is None:
        return None
    terms = json.loads(path.read_text(encoding="utf8"))
    if (
        not isinstance(terms, dict)
        or len(terms) < 2
        or not all(isinstance(v, str) and v.strip() for v in terms.values())
    ):
        raise ValueError("supply at least two distinct label strings")
    return list(terms), model.text(terms.values())


def run(args):
    model = engine(args.size, args.device)
    menu = local_menu(model, args.menu)
    stream = Stream("offline", args.period, model, menu)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.input.is_file():
        sequence = [(0, 0.0, args.input)]
    else:
        rows = json.loads((args.input / "frames.json").read_text(encoding="utf8"))
        sequence = [
            (int(row["i"]), float(row["arrival_ms"]), args.input / row["file"])
            for row in rows[args.start : args.start + args.count]
        ]
    if not sequence:
        raise ValueError("no frames")
    with (args.output / "states.jsonl").open("w", encoding="utf8") as log:
        last = None
        for seq, ms, path in sequence:
            im = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_COLOR)
            if im is None:
                raise ValueError("bad frame")
            key = (
                last is None
                or seq - last >= args.key_every
                or seq != stream.seq + 1
                or ms - stream.ms > 120
                or im.shape != stream.shape
            )
            t = perf_counter()
            packet = stream.feed(im, seq, ms, key=key)
            packet["compute_ms"] = elapsed(t)
            packet["clock"] = "file_arrival_ms"
            if packet["vision_passes"]:
                last = seq
                ids = list(stream.vectors)
                path = args.output / f"vectors-{seq}.npz"
                np.savez(
                    path,
                    ids=ids,
                    slots=np.stack([stream.vectors[i][0] for i in ids]),
                    lm=np.stack([stream.vectors[i][1] for i in ids]),
                )
                packet["features"] = path.name
            log.write(json.dumps(packet, ensure_ascii=False, allow_nan=False) + "\n")
            print(seq, len(packet["objects"]), packet["vision_passes"], packet["compute_ms"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--key-every", type=int, default=10)
    p.add_argument("--period", type=int, default=3)
    p.add_argument("--menu", type=Path)
    p.add_argument("--size", choices=list(SCALES), default="main")
    p.add_argument("--device", choices=list(DEVICES), default="cpu")
    args = p.parse_args()
    if args.start < 0 or min(args.key_every, args.count, args.period) < 1:
        p.error("invalid replay interval")
    run(args)
