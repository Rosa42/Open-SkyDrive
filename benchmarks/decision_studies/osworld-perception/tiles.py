"""Fixed-budget proposal coverage. No per-instruction selection and no actions."""

import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys

import numpy as np

import grounding_probe as g

BUDGETS = (32, 128)


def centers(image, parts, detector):
    h, w = image.shape[:2]
    crops = []
    for y in range(parts):
        for x in range(parts):
            left, top = x * w // parts, y * h // parts
            crop = image[top:(y + 1) * h // parts, left:(x + 1) * w // parts]
            rows = detector(crop, limit=max(BUDGETS))
            crops.append([(left + (l + r) // 2, top + (t + b) // 2) for l, t, r, b in (p["box"] for p in rows)])
    return list(dict.fromkeys(p for group in zip_longest(*crops) for p in group if p is not None))[:max(BUDGETS)]


def equal(w, h, budget, full, tiles):
    n = min(budget, len(full), len(tiles))
    return dict(full=full[:n], tiles=tiles[:n], grid=g.grid(w, h, n))


def measure(case, ref, points):
    if case["box_type"] == "refusal":
        return {}
    result = dict(targets=1, raw_missing=int(not ref["raw"]), allowed=int(ref["covered"]), ocr=int(ref["success"]))
    for name, group in points.items():
        covered = any(g.hit(case, p) for p in group)
        result[name] = int(covered)
        result[name + "_new"] = int(covered and not ref["raw"])
        result[name + "_extra_allowed"] = int(covered and not ref["covered"])
    return result


def cohort(folder, groups, references):
    from PIL import Image
    from sonic_spatial.regions import pixels

    times = dict(full=[], tiles=[])
    records = {b: Counter() for b in BUDGETS}
    for i, (file, cases) in enumerate(groups.items()):
        with Image.open(folder / "images" / file) as src:
            image = np.ascontiguousarray(np.asarray(src.convert("RGB"))[:, :, ::-1])
        h, w = image.shape[:2]
        if any([w, h] != c["image_size"] for c in cases):
            raise ValueError("wrong dimensions")
        order = [("full", 1), ("tiles", 3)]
        if i % 2:
            order.reverse()
        found = {k: g.timed(times[k], centers, image, n, pixels) for k, n in order}
        for budget in BUDGETS:
            group = equal(w, h, budget, **found)
            counts = records[budget]
            counts["candidates"] += len(group["full"])
            counts["images"] += 1
            counts["cases"] += len(cases)
            for c in cases:
                counts.update(measure(c, references[c["id"]], group))
        if (i + 1) % 50 == 0:
            print(i + 1, "/", len(groups), flush=True)
    return dict(ms={k: g.timing(v) for k, v in times.items()}, budgets=records)


def run(folder, ocr):
    import cv2

    cv2.setNumThreads(1)
    sys.path.insert(0, str(g.BENCH))
    data = g.load_cases(folder)
    ref = ocr.read_bytes()
    table = g.reference(data, [json.loads(line) for line in ref.splitlines()])
    pilot = g.select(data)
    extra = g.select(data, remainder=True)
    if set(pilot) & set(extra) or len(pilot) + len(extra) != 251:
        raise ValueError("incorrect cohort")
    return dict(index=g.INDEX, images=g.IMAGES, reference_sha256=hashlib.sha256(ref).hexdigest(),
                pilot=cohort(folder, pilot, table), remainder=cohort(folder, extra, table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("ocr", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run(args.folder, args.ocr)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))
