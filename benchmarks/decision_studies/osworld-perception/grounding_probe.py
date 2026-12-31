"""Offline OSWorld-G diagnostic. Policies receive only the pixels and the current instruction."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np

INDEX = "8d8f210461a16702b99410658b605708f963b70aa5fc03fca897b4bafd9e3962"
IMAGES = "19611deac31ce052dbfe573e8021d4402ca03b0efb792297d2d5869512783b96"
TASKS = {"phrase": "<CAPTION_TO_PHRASE_GROUNDING>", "open": "<OPEN_VOCABULARY_DETECTION>"}
BENCH = Path(__file__).resolve().parents[2]


def select(cases, stride=16, *, remainder=False):
    files = list(dict.fromkeys(c["image_path"] for c in cases))
    groups = {k: [] for i, k in enumerate(files) if (i % stride != 0) == remainder}
    for c in cases:
        if c["image_path"] in groups:
            groups[c["image_path"]].append(c)
    return groups


def load_cases(folder):
    raw = (folder / "OSWorld-G.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != INDEX:
        raise ValueError("unexpected annotation version")
    data = json.loads(raw)
    digest = hashlib.sha256()
    for name in sorted({c["image_path"] for c in data}):
        digest.update(hashlib.sha256((folder / "images" / name).read_bytes()).digest())
    if digest.hexdigest() != IMAGES:
        raise ValueError("unexpected image content")
    return data


def hit(case, point):
    if case["box_type"] == "refusal":
        return point == "refuse"
    if point is None or point == "refuse":
        return False
    x, y = point
    box = case["box_coordinates"]
    if case["box_type"] == "bbox":
        left, top, w, h = box
        return left <= x <= left + w and top <= y <= top + h
    if case["box_type"] != "polygon":
        raise ValueError("unknown shape")
    inside = False
    a, b = box[-2:]
    for c, d in zip(box[::2], box[1::2], strict=True):
        if (b > y) != (d > y) and x < a + (c - a) * (y - b) / (d - b):
            inside = not inside
        a, b = c, d
    return inside


def result(case, point):
    if point is None:
        return "abstain"
    if not hit(case, point):
        return "wrong"
    return "refused" if point == "refuse" else "correct"


def reference(cases, rows):
    table = {r["id"]: r for r in rows}
    if not len(cases) == len({c["id"] for c in cases}) == len(table) == len(rows):
        raise ValueError("duplicate or missing records")
    for c in cases:
        r = table.get(c["id"])
        if not r or r["image"] != c["image_path"] or r["kind"] != c["box_type"]:
            raise ValueError("case mismatch")
        p = r["prediction"]
        if p is not None and p != "refuse" and not (
            isinstance(p, list) and len(p) == 2
            and all(type(x) is int and 0 <= x < n for x, n in zip(p, c["image_size"], strict=True))
        ):
            raise ValueError("invalid point")
        if r["success"] is not hit(c, p):
            raise ValueError("reference outcome mismatch")
        if c["box_type"] != "refusal" and (
            not all(type(r[k]) is bool for k in ("raw", "covered"))
            or r["covered"] > r["raw"] or r["success"] > r["covered"]
        ):
            raise ValueError("reference coverage mismatch")
    return table


def grid(w, h, count):
    if not count:
        return []
    rows = min(count, max(1, round(math.sqrt(count * h / w))))
    base, extra = divmod(count, rows)
    points = []
    for y in range(rows):
        n = base + (y < extra)
        points.extend((int((x + 0.5) * w / n), int((y + 0.5) * h / rows)) for x in range(n))
    return points


def decode(model, features, task, query):
    if not query.strip() or "<loc_" in query or len(query) > 2048:
        raise ValueError("invalid instruction")
    template = model.cfg["task_prompts_with_input"][task]
    # The original ONNX runner accepts a named prompt. Give each request
    # an independent view of the prompt map, sharing the read-only sessions.
    decoder = copy(model)
    decoder.cfg = dict(model.cfg, task_prompts_without_inputs={task: template.format(input=query)})
    return decoder.decode(features, task, max_tokens=96)


def points(text, w, h, *, polygons=False):
    if "<poly" in text or "</poly" in text:
        match = re.fullmatch(r"[^<>]*<poly>((?:<loc_[0-9]{1,3}>){6,})</poly>", text.strip())
        if not polygons or not match:
            return []
        import cv2

        coordinates = [int(s) for s in re.findall(r"<loc_([0-9]+)>", match[1])]
        if len(coordinates) % 2:
            return []
        contour = np.array(coordinates, np.float32).reshape(-1, 2)
        contour = (contour + 0.5) * np.array([w / 1000, h / 1000], np.float32)
        m = cv2.moments(contour)
        if m["m00"] <= 0:
            return []
        center = (int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"]))
        return [center] if cv2.pointPolygonTest(contour, center, False) >= 0 else []
    found = []
    groups = re.findall(r"(?:<loc_[0-9]{1,3}>)+", text)
    if sum(g.count("<loc_") for g in groups) != text.count("<loc_"):
        return []
    for group in groups:
        coords = [int(s) for s in re.findall(r"<loc_([0-9]+)>", group)]
        if len(coords) % 4:
            return []
        for i in range(0, len(coords), 4):
            l, t, r, b = coords[i:i + 4]
            if l >= r or t >= b:
                return []
            found.append(((l + r + 1) * w // 2000, (t + b + 1) * h // 2000))
    return found


def pick(centers):
    return centers[0] if len(centers) == 1 else None


def timing(samples):
    return dict(n=len(samples), first=round(samples[0], 3), p50=round(float(np.median(samples)), 3),
                p95=round(float(np.percentile(samples, 95)), 3))


def timed(samples, fn, *args):
    start = perf_counter()
    value = fn(*args)
    samples.append((perf_counter() - start) * 1000)
    return value


def evaluate(case, ref, candidates):
    original = ref["prediction"]
    outcomes = {"ocr": result(case, original)}
    coverage = {"raw": ref["raw"], "allowed": ref["covered"]}
    for k, group in candidates.items():
        coverage[k] = any(hit(case, p) for p in group) if case["box_type"] != "refusal" else None
        if k in TASKS or k == "open_poly":
            point = pick(group)
            outcomes[k] = result(case, point)
            outcomes["fallback_" + k] = result(case, original if original is not None else point)
    return dict(id=case["id"], shape=case["box_type"], outcomes=outcomes, coverage=coverage,
                counts={k: len(v) for k, v in candidates.items()})


def summarize(rows):
    targets = [r for r in rows if r["shape"] != "refusal"]
    absent = [r for r in rows if r["shape"] == "refusal"]
    cover = {}
    for key in rows[0]["coverage"]:
        eligible = [r for r in targets if r["coverage"][key]]
        cover[key] = dict(total=len(eligible), outside_raw=sum(not r["coverage"]["raw"] for r in eligible))
    policies = {}
    for key in rows[0]["outcomes"]:
        matched = [r for r in targets if r["outcomes"][key] == "correct"]
        policies[key] = dict(targets=dict(Counter(r["outcomes"][key] for r in targets)),
                             absent=dict(Counter(r["outcomes"][key] for r in absent)),
                             outside_raw=sum(not r["coverage"]["raw"] for r in matched),
                             both=sum(r["outcomes"]["ocr"] == "correct" for r in matched))
    return dict(targets=len(targets), absent=len(absent), coverage=cover, policies=policies)


def run(folder, ocr, model_dir, remainder=False):
    from PIL import Image
    import cv2

    sys.path.insert(0, str(BENCH))
    from semantic_perception.florence import RegionCaptioner, REVISION
    from sonic_spatial.regions import pixels

    cases = load_cases(folder)
    reference_data = ocr.read_bytes()
    refs = reference(cases, [json.loads(line) for line in reference_data.splitlines()])
    groups = select(cases, remainder=remainder)
    cv2.setNumThreads(1)
    start = perf_counter()
    model = RegionCaptioner(model_dir, threads=4)
    startup = (perf_counter() - start) * 1000
    rows = []
    formats = Counter()
    times = {k: [] for k in ("pixels", "image", *TASKS)}
    for i, (name, batch) in enumerate(groups.items(), 1):
        with Image.open(folder / "images" / name) as source:
            image = np.ascontiguousarray(np.asarray(source.convert("RGB"))[:, :, ::-1])
        h, w = image.shape[:2]
        if any([w, h] != c["image_size"] for c in batch):
            raise ValueError("size mismatch")
        regions = timed(times["pixels"], pixels, image, 32)
        direct = [((l + r) // 2, (t + b) // 2) for l, t, r, b in (p["box"] for p in regions)]
        uniform = grid(w, h, len(direct))
        features = timed(times["image"], model.image_features, image)
        for c in batch:
            candidates = dict(pixels=direct, grid=uniform)
            for label, task in TASKS.items():
                raw = timed(times[label], decode, model, features, task, c["instruction"])
                candidates[label] = points(raw, w, h)
                if label == "open":
                    formats["tagged" if "<poly>" in raw else "untagged"] += 1
                    candidates["open_poly"] = points(raw, w, h, polygons=True)
            rows.append(evaluate(c, refs[c["id"]], candidates))
        if i % 10 == 0 or i == len(groups):
            print(i, "/", len(groups), flush=True)
    return dict(index=INDEX, images=IMAGES, reference_sha256=hashlib.sha256(reference_data).hexdigest(),
                model_revision=REVISION, remainder=remainder, image_count=len(groups),
                startup_ms=round(startup, 3), ms={k: timing(v) for k, v in times.items()},
                open_formats=dict(formats), summary=summarize(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("ocr", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--remainder", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run(args.folder, args.ocr, args.model, args.remainder)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
