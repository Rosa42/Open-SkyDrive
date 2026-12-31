"""One pass per question. Only the scorer sees case or reference data."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter

from PIL import Image

import grounding_probe as g
import owl


def query(ask, image, instruction):
    start = perf_counter()
    reply = ask(owl.payload(image, instruction))
    try:
        p = owl.read(reply, *image.size)
        status = "ok"
    except (KeyError, IndexError, TypeError, ValueError):
        p, status = None, "invalid"
    ms = round((perf_counter() - start) * 1000, 3)
    usage = reply["usage"]
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    return dict(prediction=p, status=status, ms=ms, prompt=usage["prompt_tokens"], cached=cached)


def summary(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("missing cases or duplicates")
    targets = [r for r in rows if r["kind"] != "refusal"]
    absent = [r for r in rows if r["kind"] == "refusal"]
    return dict(n=len(rows), target=Counter(r["result"] for r in targets),
                absent=Counter(r["result"] for r in absent),
                ref_target=Counter(r["reference"] for r in targets),
                ref_absent=Counter(r["reference"] for r in absent),
                gained=sum(r["result"] == "correct" and r["reference"] != "correct" for r in targets),
                lost=sum(r["result"] != "correct" and r["reference"] == "correct" for r in targets),
                outside_raw=sum(r["result"] == "correct" and not r["raw"] for r in targets),
                invalid=sum(r["status"] != "ok" for r in rows),
                ms=g.timing([r["ms"] for r in rows]))


def run(folder, ocr, model, output, remainder):
    cases = g.load_cases(folder)
    groups = g.select(cases, remainder=remainder)
    data = ocr.read_bytes()
    ref = g.reference(cases, [json.loads(line) for line in data.splitlines()])
    output.mkdir(exist_ok=False)
    rows = []
    start = perf_counter()
    with owl.private(model) as ask, (output / "rows.jsonl").open("x", encoding="utf8") as f:
        startup = round(1000 * (perf_counter() - start), 3)
        for i, (name, batch) in enumerate(groups.items(), 1):
            with Image.open(folder / "images" / name) as image:
                image.load()
                for c in batch:
                    if list(image.size) != c["image_size"]:
                        raise ValueError("bad source dimensions")
                    response = query(ask, image, c["instruction"])
                    old = ref[c["id"]]
                    row = dict(id=c["id"], kind=c["box_type"], **response, result=g.result(c, response["prediction"]),
                               raw=old["raw"], reference=g.result(c, old["prediction"]))
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    rows.append(row)
            if i % 10 == 0 or i == len(groups):
                print("images", i, "/", len(groups), flush=True)
    if [c["id"] for batch in groups.values() for c in batch] != [r["id"] for r in rows]:
        raise ValueError("incomplete run")
    return dict(index=g.INDEX, images=g.IMAGES, model=owl.REVISION, remainder=remainder,
                inputs={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("owl.py", "owl_run.py", "grounding_probe.py")},
                reference_sha256=hashlib.sha256(data).hexdigest(), startup_ms=startup,
                image_count=len(groups), summary=summary(rows),
                rows_sha256=hashlib.sha256((output / "rows.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("images", "reference", "model", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--remainder", action="store_true")
    args = cli.parse_args()
    report = run(args.images, args.reference, args.model, args.output, args.remainder)
    with (args.output / "summary.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report["summary"]))
