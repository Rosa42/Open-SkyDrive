"""Offline counterfactual windows. Only the scorer knows the changed control."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageChops, ImageDraw, ImageFont, __version__

from grounding_probe import timing
import owl


@dataclass
class Window:
    old: Image.Image
    now: Image.Image
    count: int
    goal: str
    target: tuple | None


def screen(boxes, states):
    canvas = Image.new("RGB", (960, 540), "#edf1f6")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 959, 86), fill="#283546")
    title, label = (ImageFont.load_default(size=n) for n in (30, 23))
    draw.text((55, 24), "Display settings", font=title, fill="white")
    for name, (x, y, r, b), active in zip(("Grid", "Rulers"), boxes, states, strict=True):
        draw.rounded_rectangle((x-82, y-60, r+82, b+23), radius=14, fill="white")
        draw.text((x+60, y-32), name, font=label, anchor="mm", fill="#233448")
        draw.rounded_rectangle((x, y, r-1, b-1), radius=10, fill="#146342" if active else "#606878")
        draw.text((x+60, y+26), "ON" if active else "OFF", font=label, anchor="mm", fill="white")
    return canvas


def windows():
    for origins in (((220, 270), (620, 270)), ((420, 190), (420, 372))):
        boxes = [(x, y, x+120, y+52) for x, y in origins]
        for final in (True, False):
            now = screen(boxes, [final, final])
            group = []
            for idx, wrong in ((0, False), (1, False), (None, False), (0, True)):
                old = screen(boxes, [final != (i == idx) for i in range(2)])
                delta = ImageChops.difference(old, now)
                r, g, b = delta.split()
                mask = ImageChops.lighter(r, ImageChops.lighter(g, b))
                count = mask.width * mask.height - mask.histogram()[0]
                direction = "OFF to ON" if final != wrong else "ON to OFF"
                goal = f"Locate the switch that just changed from {direction}. If none did, refuse."
                target = boxes[idx] if idx is not None and not wrong else None
                group.append(Window(old, now, count, goal, target))
            yield group


def key(w, pair):
    return (w.goal, w.count, sha256(w.now.tobytes()).digest(), sha256(w.old.tobytes()).digest() if pair else None)


def center(w):
    box = ImageChops.difference(w.old, w.now).getbbox()
    if box is None:
        return "refuse"
    x, y, r, b = box
    return ((x+r)//2, (y+b)//2)


def grade(w, prediction):
    if prediction is None:
        return "abstain"
    if prediction == "refuse":
        return "refused" if w.target is None else "false_refusal"
    if w.target is None:
        return "false_click"
    l, t, r, b = w.target
    return "hit" if l <= prediction[0] < r and t <= prediction[1] < b else "miss"


def query(ask, w, pair):
    message = f"The screen changed by {w.count} pixels. {w.goal}"
    payload = owl.payload(w.now, message)
    if pair:
        old = owl.content(w.old, "unused")[0]
        prefix = [dict(type="text", text="Previous screenshot"), old, dict(type="text", text="Current screenshot")]
        payload["messages"][-1]["content"][:0] = prefix
    reply = ask(payload)
    try:
        return owl.read(reply, *w.now.size)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None


def evaluate(ask):
    groups = list(windows())
    result = {}
    for mode in ("diff", "counts", "pair"):
        cache, ms, rows = {}, [], []
        for group in groups:
            outcomes = []
            for w in group:
                identity = key(w, mode != "counts")
                if identity not in cache:
                    start = perf_counter()
                    cache[identity] = center(w) if mode == "diff" else query(ask, w, mode == "pair")
                    ms.append(1000*(perf_counter()-start))
                outcomes.append(grade(w, cache[identity]))
            rows.append(outcomes)
        totals = Counter(outcome for row in rows for outcome in row)
        result[mode] = dict(correct=totals["hit"] + totals["refused"], counts=totals,
                            both=sum(row[:2] == ["hit", "hit"] for row in rows),
                            reverse_refused=sum(row[3] == "refused" for row in rows),
                            static_refused=sum(row[2] == "refused" for row in rows),
                            rows=rows, ms=timing(ms))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with owl.private(args.model) as ask:
        result = evaluate(ask)
    result.update(model=owl.REVISION, pillow=__version__)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result))
