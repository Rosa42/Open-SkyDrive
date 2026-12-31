"""Separate public request and scoring metadata from candidate extraction."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
from PIL import Image, ImageDraw, ImageFont

import grounding_probe as g
import state_change as state
import transition_pair as pair


def additional(*, transfer=False, small=False):
    boxes = [(115, 90, 295, 154), (576, 200, 756, 264)]
    words = [("IDLE", "RUN"), ("BASIC", "PRO"), ("OPEN", "CLOSED")]
    if transfer:
        boxes = [(126, 65, 306, 129), (446, 245, 626, 309)]
        words = [("LOW", "HIGH"), ("Mono", "Color"), ("Bold", "Thin")]
    if small:
        boxes = [(303, 72, 423, 116), (355, 181, 475, 225)]
        words = [("ONCE", "LOOP"), ("Fit", "Fill"), ("Yes", "No")]
    font_size = 16 if small else 21 if transfer else 26

    def panel(values, styles):
        frame = Image.new("RGB", (880, 360), "#f3f4fa")
        draw = ImageDraw.Draw(frame)
        for (x, y, r, b), text, dark in zip(boxes, values, styles, strict=True):
            draw.rectangle((x, y, r-1, b-1), fill="#263865" if dark else "#d1e8ff")
            draw.text(((x+r)//2, (y+b)//2), text, font=ImageFont.load_default(size=font_size),
                      anchor="mm", fill="white" if dark else "black")
        return frame

    for left, right in words:
        for source, target in ((left, right), (right, left)):
            for wanted in ((0,), (1,), (), (0, 1)):
                old = panel([source if i in wanted else target for i in range(2)], [False, True])
                now = panel([target if i in wanted else source for i in range(2)], [True, False])
                box = boxes[wanted[0]] if len(wanted) == 1 else None
                yield pair.Window(old, now, 0, "", box), (source, target), len(wanted) == 2


def initial():
    for group in pair.windows():
        for window in group:
            request = window.goal.split("from ")[1].split(".")[0].split(" to ")
            yield window, tuple(request), False


def run(cases, engine, *, linear=False):
    timing = []
    outcomes = {"center": Counter(), "read": Counter()}
    rows = []
    for w, requested, ambiguous in cases:
        start = perf_counter()
        evidence = state.observe(w.old, w.now, engine, linear=linear)
        choice = state.choose(evidence, *requested)
        timing.append(1000*(perf_counter()-start))
        row = {}
        for name, point in (("center", pair.center(w)), ("read", choice)):
            result = ("ambiguous_held" if point is None else "ambiguous_committed") if ambiguous else pair.grade(w, point)
            row[name] = result
            outcomes[name][result] += 1
        row["regions"] = None if evidence is None else len(evidence)
        rows.append(row)
    return dict(n=len(rows), results=outcomes, ms=g.timing(timing), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path.insert(0, str(g.BENCH.parent / "packaging" / "ppocr"))
    from ocr import ScreenOCR

    cv2.setNumThreads(1)
    t = perf_counter()
    ocr = ScreenOCR(backend="cpu", threads=2)
    report = dict(init_ms=round(1000*(perf_counter()-t), 3))
    groups = [("initial", initial(), args.compare), ("additional", additional(), args.compare)]
    if args.compare:
        groups += [("transfer_equalized", additional(transfer=True), False),
                   ("transfer_linear", additional(transfer=True), True)]
    for name, group, mode in groups:
        report[name] = run(group, ocr, linear=mode)
        print(name, report[name]["results"], report[name]["ms"])
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
