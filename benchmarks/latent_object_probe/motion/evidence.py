"""Render lossless screen and synthetic evidence without any game internals."""

import json
import cv2 as cv
import numpy as np

from extract import cli
from stimuli import real_view, triple

INK = (55, 40, 26)
TEAL = (123, 104, 2)


def text(canvas, words, x, y, size=0.55, color=INK, bold=False):
    cv.putText(canvas, words, (x, y), cv.FONT_HERSHEY_SIMPLEX, size, color, 2 if bold else 1, cv.LINE_AA)


def run(args):
    report = json.loads((args.out / "motion.json").read_text(encoding="utf8"))
    rows = json.loads((args.frames / "A1/frames.json").read_text(encoding="utf8"))
    frames = [(i, real_view(args.frames, "A1", i, rows)[0][0]) for i in (409, 411, 414)]
    canvas = np.full((920, 1256, 3), (250, 248, 246), np.uint8)
    text(canvas, "Object identity     /     camera evidence and controlled counterexamples", 30, 40, 0.87, INK, True)

    def row(top, title, images, labels, note):
        text(canvas, title, 30, top, 0.65, TEAL, True)
        for j, (im, label) in enumerate(zip(images, labels, strict=True)):
            x = 30 + 405 * j
            canvas[top + 16 : top + 208, x : x + 384] = cv.resize(im, (384, 192), interpolation=cv.INTER_NEAREST)
            text(canvas, label, x + 8, top + 42, 0.51, (237, 246, 255), True)
        text(canvas, note, 30, top + 236, 0.55)

    evidence = report["A1"]["continuous"]["bridges"][-1]
    scores = evidence["scores"]
    row(
        82,
        "01   A1    /    Three red components merge. Crossings are hypotheses.",
        [f.image[120:312, 381:765] for _, f in frames],
        [f"#{i}   n={len(f.xy)}" for i, f in frames],
        f"Visible-path proxy at 409 to 414      L4 {scores['L4']['hits']}/3      RGB {scores['RGB']['hits']}/3"
        f"      Velocity {scores['velocity']['hits']}/3       Hidden game identity remains unknown.",
    )
    controlled = report["synthetic"]["association"]["swap"]
    row(
        359,
        "02   Distinctive marks    /    Instant exchange with no useful velocity",
        [f.image for f, _ in triple(110, "swap")],
        ["t - 1", "t", "t + 1"],
        f"Forced association across 8 scenes      L4 {controlled['L4']['hits']}/16      L8 {controlled['L8']['hits']}/16"
        f"      Aligned RGB {controlled['RGB']['hits']}/16       Centres supplied.",
    )
    row(
        636,
        "03   Identical marks    /    The same three frames permit two incompatible histories.",
        [f.image for f, _ in triple(110, "hidden_swap")],
        ["t - 1", "t", "t + 1"],
        "Exchange and no exchange are pixel-identical. Retain both hypotheses after the occlusion.",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(args.out / "motion.png"), canvas):
        raise IOError("failed to save evidence")


if __name__ == "__main__":
    run(cli(__doc__))
