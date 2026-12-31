"""Independent OCR replay and bounded reading of one uncertain candidate. No actions."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from PIL import Image

import grounding_probe as g
import ocr_capture as capture

STOP = frozenset((
    "the a an are and to on of or this that in it by i you my please click button "
    "want for select option is with at can help me would which will from"
).split())


def words(s):
    return set(re.findall(r"\w+", s.casefold())) - STOP


def center(line):
    l, t, r, b = line["box"]
    return (l + r) // 2, (t + b) // 2


def baseline(task, lines):
    query = words(task)
    ranks = []
    for line in lines:
        label = words(line["text"])
        shared = label & query
        if shared and line["confidence"] >= 0.90:
            ranks.append((len(shared) / len(label | query), center(line)))
    ranks.sort(reverse=True)
    if ranks and (len(ranks) == 1 or ranks[0][0] > ranks[1][0]):
        return ranks[0][1]
    return None


def mentioned(task, label):
    tokens = re.findall(r"\w+", label.casefold())
    phrase = " ".join(tokens)
    return bool(
        words(label) and len("".join(tokens)) >= 4 and any(c.isalpha() for c in phrase)
        and " " + phrase + " " in " " + " ".join(re.findall(r"\w+", task.casefold())) + " "
    )


def lookup(task, lines):
    if baseline(task, lines) is not None:
        return None
    ids = [i for i, row in enumerate(lines) if mentioned(task, row["text"])]
    if len(ids) == 1 and lines[ids[0]]["confidence"] < 0.90:
        return ids[0]
    return None


def confirm(task, line, reread):
    text, confidence = reread
    return (mentioned(task, line["text"]) and text == line["text"]
            and type(confidence) in (float, int) and 0.90 <= confidence <= 1)


def select(task, lines, readings):
    selected = baseline(task, lines)
    if selected is not None:
        return selected
    idx = lookup(task, lines)
    if idx is not None and idx in readings and confirm(task, lines[idx], readings[idx]):
        return center(lines[idx])
    return None


def reread(engine, image, row):
    crop = image.crop(tuple(row["box"])).convert("RGB")
    resized = crop.resize((2 * crop.width, 2 * crop.height), Image.Resampling.BICUBIC)
    bgr = np.ascontiguousarray(np.asarray(resized)[:, :, ::-1])
    return engine.recognize([bgr])[0]


def run(folder, ocr, cache):
    root = g.BENCH.parent
    sys.path[:0] = [str(root / "scripts"), str(root / "packaging/ppocr")]
    from ocr import ScreenOCR
    from screen_control.scene import fuse

    data = g.load_cases(folder)
    ref_data = ocr.read_bytes()
    ref = g.reference(data, [json.loads(row) for row in ref_data.splitlines()])
    engine = ScreenOCR(backend="cpu", threads=2)
    costs, reads, rows = [], [], []
    for remainder in (False, True):
        for name, cases in g.select(data, remainder=remainder).items():
            with Image.open(folder / "images" / name) as img:
                key = capture.digest(img)
                batch = json.loads((cache / (key + ".json")).read_bytes())
                raw = capture.load(img, batch)
                costs.append(batch["ms"])
                lines = [r for r in raw if 0 < len(r["text"].strip()) <= 100 and r["text"].strip().isprintable()]
                items = fuse((), lines)
                if [(e.center, e.allowed) for e in items] != [(center(r), r["confidence"] >= 0.90) for r in lines]:
                    raise ValueError("mismatch with screen_control")
                for c in cases:
                    task = c["instruction"]
                    pos = baseline(task, lines)
                    idx = lookup(task, lines)
                    fresh = {}
                    if idx is not None:
                        start = perf_counter()
                        fresh[idx] = reread(engine, img, lines[idx])
                        reads.append((perf_counter() - start) * 1000)
                    decision = select(task, lines, fresh)
                    old = ref[c["id"]]
                    current = list(pos) if pos is not None else None
                    coverage = [g.hit(c, e.center) for e in items] if c["box_type"] != "refusal" else None
                    all_found = any(coverage) if coverage is not None else None
                    allowed = (any(hit and e.allowed for hit, e in zip(coverage, items, strict=True))
                               if coverage is not None else None)
                    rows.append(dict(id=c["id"], remainder=remainder, kind=c["box_type"],
                                     same_point=current == old["prediction"], same_raw=all_found == old["raw"],
                                     same_allowed=allowed == old["covered"], baseline=g.result(c, pos),
                                     outcome=g.result(c, decision), reread=idx is not None, changed=decision != pos))
    result = dict(reference=hashlib.sha256(ref_data).hexdigest(), ocr_ms=g.timing(costs),
                  reread_ms=g.timing(reads) if reads else None)
    for remainder, name in ((False, "pilot"), (True, "remainder")):
        selected = [r for r in rows if r["remainder"] == remainder]
        result[name] = dict(
            counts=Counter(k for r in selected for k in ("same_point", "same_raw", "same_allowed", "changed", "reread")
                           if r[k]), n=len(selected),
            target_before=Counter(r["baseline"] for r in selected if r["kind"] != "refusal"),
            target_after=Counter(r["outcome"] for r in selected if r["kind"] != "refusal"),
            absent_before=Counter(r["baseline"] for r in selected if r["kind"] == "refusal"),
            absent_after=Counter(r["outcome"] for r in selected if r["kind"] == "refusal"),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("folder", "reference", "cache", "output"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    res = run(args.folder, args.reference, args.cache)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(res, out, indent=2)
        out.write("\n")
    print(json.dumps(res))
