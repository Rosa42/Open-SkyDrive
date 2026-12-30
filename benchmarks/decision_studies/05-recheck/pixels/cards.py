"""Offline fixture renderer. Card contents and layout are private to the evaluator."""

from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(os.environ["WINDIR"]) / "Fonts/segoeui.ttf"
LAYOUTS = {"practice": (24, 1), "wide": (30, 2), "compact": (19, 1)}
CASES = (
    "reopened",
    "fixed_fold",
    "open_fold",
    "open_swap",
    "revision",
    "substitution",
    "missing",
    "no_version",
    "duplicate",
    "same_capture",
)
CODES = ("LAKE", "MINT", "PINE")
NAMES = ("MARY", "JANE", "KATE")


def render(layout, lines, variant):
    px, columns = LAYOUTS[layout]
    width = px * (24 if columns == 2 else 17)
    rows = (6 + columns - 1) // columns
    height = px * (2 * rows + 2)
    image = Image.new("RGB", (width, height), "#e9eef6")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((6, 6, width - 6, height - 6), radius=10, fill="white")
    font = ImageFont.truetype(str(FONT), px)
    for n, text in enumerate(lines):
        x = px + 9 * variant + n % columns * (width // columns)
        y = (n // columns * 2 + 1) * px + 4 * variant
        draw.text((x, y), text, font=font, fill="#193554")
    return np.asarray(image)[:, :, ::-1].copy()


def episode(layout, case):
    """One anonymous visible stream. The two OPEN worlds have identical pixels."""
    rule = "OPEN" if case in ("open_fold", "open_swap") else "FIXED"
    visible = tuple(f"{c} TO {n}" for c, n in zip(CODES, NAMES, strict=True))
    initial = ("REV 36", rule, *visible)
    latest = initial
    if case in ("open_fold", "open_swap", "fixed_fold"):
        latest = ("REV 36", rule, "HIDDEN", *(f"NAME {n}" for n in NAMES))
    elif case == "revision":
        latest = ("REV 37", *initial[1:])
    elif case == "substitution":
        latest = ("REV 36", rule, "LAKE TO JANE", "MINT TO MARY", visible[-1])
    elif case == "missing":
        latest = initial[:-1]
    elif case == "no_version":
        latest = initial[1:]
    elif case == "duplicate":
        latest = (*initial[:-1], "PINE TO MARY")
    times = (1, 2, 4, 4 if case == "same_capture" else 5)
    images = [render(layout, lines, i % 2) for i, lines in enumerate((initial, initial, latest, latest))]
    if case == "same_capture":
        images[-1] = images[-2].copy()
    return tuple(zip(times, images, strict=True))
