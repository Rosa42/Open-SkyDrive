"""Read only the pinned public OSWorld-G images, one local OCR pass per image."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

from PIL import Image

import grounding_probe as g


def digest(image):
    return hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()


def validate(row, w, h):
    if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"]:
        raise ValueError("invalid OCR text")
    box = row.get("box")
    if (
        not isinstance(box, list) or len(box) != 4
        or any(type(v) is not int for v in box)
        or not 0 <= box[0] < box[2] <= w or not 0 <= box[1] < box[3] <= h
        or type(row.get("confidence")) not in (float, int) or not 0 <= row["confidence"] <= 1
    ):
        raise ValueError("invalid OCR geometry or confidence")
    return dict(text=row["text"], box=list(box), confidence=row["confidence"])


def record(image, rows, ms):
    w, h = image.size
    if not isinstance(rows, list) or type(ms) not in (float, int) or not math.isfinite(ms) or ms < 0:
        raise ValueError("invalid batch")
    return dict(digest=digest(image), width=w, height=h, ms=ms, lines=[validate(row, w, h) for row in rows])


def load(image, data):
    if not isinstance(data, dict) or data != record(image, data.get("lines"), data.get("ms")):
        raise ValueError("wrong image or observation")
    return data["lines"]


def capture(folder, out):
    sys.path.insert(0, str(g.BENCH.parent / "scripts"))
    from screen_control.scene import TextReader

    cases = g.load_cases(folder)
    names = list(g.select(cases)) + list(g.select(cases, remainder=True))
    out.mkdir(exist_ok=False)
    reader = TextReader()
    seen = set()
    times = []
    try:
        for i, name in enumerate(names, 1):
            with Image.open(folder / "images" / name) as image:
                image.load()
                key = digest(image)
                if key in seen:
                    continue
                t = perf_counter()
                rows = reader.read(image)
                batch = record(image, rows, round(1000 * (perf_counter() - t), 3))
            with (out / (key + ".json")).open("x", encoding="utf8") as f:
                json.dump(batch, f, allow_nan=False)
            seen.add(key)
            times.append(batch["ms"])
            if i == 16 or i % 20 == 0:
                print(i, "/", len(names), flush=True)
    finally:
        reader.close()
    print(json.dumps(g.timing(times)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    capture(args.folder, args.output)
