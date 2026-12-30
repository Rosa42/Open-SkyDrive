"""Replay the visual side of reference selection, holding recorded cue timing fixed.

No answer, action, model or result input. Each observation is a second JPEG
encoding of an already redacted image. This is a coverage diagnostic only.
"""

import argparse
import json
from pathlib import Path

import cv2 as cv

from freefall.perception.regions_fast import discover

if __package__:
    from .referent import Reference
else:
    from referent import Reference


def diagnostic(folder):
    rows = [json.loads(line) for line in (folder / "trace.jsonl").read_text("utf8").splitlines()]
    plans = [r["plan"] for r in rows if r["event"] == "referent_plan" and r.get("plan")]
    if len(plans) != 1:
        raise ValueError("need one public reference plan")
    signals = {r["seq"]: r.get("cue") for r in rows if r["event"] == "reference_track"}
    holder = Reference(plans[0], lambda **event: None)
    prompt = None
    checks = []
    for row in rows:
        if row["event"] != "frame":
            continue
        seq, ms = row["seq"], row["ms"]
        previous, prompt = prompt, signals.get(seq, prompt)
        path = folder / f"capture-{seq:05d}.jpg"
        if not path.is_file() or (image := cv.imread(str(path))) is None:
            raise ValueError(f"missing frame at {seq}")
        objects = [dict(text=prompt, evidence={"text": {"ms": ms}})] if prompt else []
        state = dict(row, objects=objects, regions=discover(image, limit=32))
        match = holder.observe(image, state)
        if prompt and not previous:
            checks.append(dict(cue_seq=seq, ready_seq=None, relation_seq=None))
        if match and checks and checks[-1]["ready_seq"] is None:
            checks[-1].update(ready_seq=seq, relation_seq=match["token"][1], box=match["box"])
    return dict(cues=len(checks), ready=sum(row["ready_seq"] is not None for row in checks), observations=checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cv.setNumThreads(1)
    print(json.dumps(diagnostic(cli.parse_args().folder)))
