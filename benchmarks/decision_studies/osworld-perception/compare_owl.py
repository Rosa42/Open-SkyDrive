"""Post-hoc comparison of frozen, disjoint screenshot runs. Does not query models."""

from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

import grounding_probe as g
import ocr_capture
import owl
import owl_run
import readback


def check(p, size):
    if p is None or p == "refuse":
        return
    if not isinstance(p, list) or len(p) != 2 or any(type(x) is not int or not 0 <= x < n
                                                     for x, n in zip(p, size, strict=True)):
        raise ValueError("invalid output")


def agree(base, visual, lines):
    if base is None or visual is None or visual == "refuse":
        return None
    matches = [line["box"] for line in lines if line["confidence"] >= 0.90 and list(readback.center(line)) == base]
    if len(matches) != 1:
        return None
    l, t, r, b = matches[0]
    return visual if l <= visual[0] < r and t <= visual[1] < b else None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def matches(data, expected):
    lf = data.replace(b"\r\n", b"\n")
    return expected in {digest(lf), digest(lf.replace(b"\n", b"\r\n"))}


def load(path, reference, groups, remainder):
    run = json.loads((path / "summary.json").read_bytes())
    raw = (path / "rows.jsonl").read_bytes()
    rows = [json.loads(s) for s in raw.splitlines()]
    ordered = [c for batch in groups.values() for c in batch]
    if (
        run["index"] != g.INDEX or run["images"] != g.IMAGES or run["model"] != owl.REVISION
        or run["image_count"] != len(groups) or run["remainder"] is not remainder
        or not matches(reference, run["reference_sha256"]) or not matches(raw, run["rows_sha256"])
        or [r["id"] for r in rows] != [c["id"] for c in ordered]
        or run["summary"] != owl_run.summary(rows)
    ):
        raise ValueError("inconsistent evaluation")
    if set(run["inputs"]) != {"owl.py", "owl_run.py", "grounding_probe.py"}:
        raise ValueError("wrong files")
    for file, sha in run["inputs"].items():
        source = Path(__file__).with_name(file).read_bytes()
        if not matches(source, sha):
            raise ValueError("model runner has changed")
    return run, {r["id"]: r for r in rows}


def classify(case, value):
    status = g.result(case, value)
    if status != "wrong":
        return status
    return "false_refusal" if value == "refuse" else "misclick"


def signature(batches):
    return digest(json.dumps(batches, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def observations(folder, cache, names):
    batches = {}
    for name in names:
        with Image.open(folder / "images" / name) as image:
            data = json.loads((cache / (ocr_capture.digest(image) + ".json")).read_bytes())
            batches[name] = ocr_capture.load(image, data)
    return batches


def outcomes(cases, refs, recorded, batches):
    groups = Counter()
    results = {k: Counter() for k in ("ocr", "visual", "fallback", "agree")}
    breakdown = {k: Counter() for k in ("outside_raw", "below_threshold", "available", "absent", "bbox", "polygon")}
    for name, batch in cases.items():
        lines = batches[name]
        lines = [r for r in lines if 0 < len(r["text"].strip()) <= 100 and r["text"].strip().isprintable()]
        for c in batch:
            old = refs[c["id"]]
            new = recorded[c["id"]]
            base, visual = old["prediction"], new["prediction"]
            check(visual, c["image_size"])
            if (
                new["kind"] != c["box_type"] or new["raw"] is not old["raw"]
                or new["result"] != g.result(c, visual) or new["reference"] != g.result(c, base)
                or new["status"] not in ("ok", "invalid") or (new["status"] == "invalid" and visual is not None)
                or not math.isfinite(new["ms"]) or new["ms"] <= 0
            ):
                raise ValueError("inconsistent record")
            replay = readback.baseline(c["instruction"], lines)
            if (list(replay) if replay is not None else None) != base:
                raise ValueError("current OCR does not reproduce baseline")
            refusal = new["kind"] == "refusal"
            if not refusal:
                hits = [r for r in lines if g.hit(c, readback.center(r))]
                if bool(hits) != old["raw"] or any(r["confidence"] >= .90 for r in hits) != old["covered"]:
                    raise ValueError("inconsistent OCR coverage")
            condition = ("absent" if refusal else "available" if old["covered"] else
                         "below_threshold" if old["raw"] else "outside_raw")
            for k in ([condition] if refusal else [condition, new["kind"]]):
                breakdown[k][classify(c, visual)] += 1
            decisions = dict(ocr=base, visual=visual, fallback=base if base is not None else visual,
                             agree=agree(base, visual, lines))
            for k, value in decisions.items():
                status = classify(c, value)
                results[k][("absent_" if refusal else "target_") + status] += 1
            if base is None:
                groups["from_abstain_" + classify(c, visual)] += 1
            groups["invalid"] += int(new["status"] == "invalid")
            groups["nonzero_or_unreported_cache"] += int(new["cached"] != 0)
            if not refusal:
                groups["gained"] += int(new["result"] == "correct" and not old["success"])
                groups["lost"] += int(new["result"] != "correct" and old["success"])
    for score in results.values():
        if sum(score.values()) != len(recorded):
            raise ValueError("incomplete scores")
    correct = {k: s["target_correct"] + s["absent_refused"] for k, s in results.items()}
    return dict(n=len(recorded), joint=groups, scores=results, correct=correct, visual_detail=breakdown,
                ms=g.timing([r["ms"] for r in recorded.values()]))


def run(folder, reference, cache, pilot, remainder):
    data = g.load_cases(folder)
    content = reference.read_bytes()
    refs = g.reference(data, [json.loads(row) for row in content.splitlines()])
    manifest, rows, groups = {}, {}, {}
    for name, path, held in (("pilot", pilot, False), ("remainder", remainder, True)):
        groups[name] = g.select(data, remainder=held)
        manifest[name], rows[name] = load(path, content, groups[name], held)
    if (manifest["pilot"]["inputs"] != manifest["remainder"]["inputs"]
            or groups["pilot"].keys() & groups["remainder"].keys()
            or rows["pilot"].keys() & rows["remainder"].keys()
            or rows["pilot"].keys() | rows["remainder"].keys() != refs.keys()):
        raise ValueError("changed runner, overlap or missing predictions")
    groups["all"] = groups["pilot"] | groups["remainder"]
    rows["all"] = rows["pilot"] | rows["remainder"]
    batches = observations(folder, cache, groups["all"])
    return dict(runs=manifest, ocr_sha256=signature(batches),
                comparison={k: outcomes(v, refs, rows[k], batches) for k, v in groups.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("images", "reference", "cache", "pilot", "remainder", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    report = run(args.images, args.reference, args.cache, args.pilot, args.remainder)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report["comparison"]["all"]))
