"""Evaluator only. No rendering constants, timestamps of changes or labels enter Reader."""
from dataclasses import dataclass
from random import Random

import cv2 as cv
import numpy as np

from observer import Goal


SPLITS = {"field": range(8), "vertical": range(100, 116), "lists": range(200, 216)}
CASES = (
    "enter", "reverse", "focus", "companion", "exit", "late", "pan", "flash",
    "bounce", "pattern", "twins", "twin_other", "exchange", "dim", "no_target",
    "new_region", "covered", "hidden_a", "hidden_b", "silent_a", "silent_b",
)
HIDDEN = ("hidden_a", "hidden_b")
SILENT = ("silent_a", "silent_b")


@dataclass
class Scene:
    goal: Goal
    images: list
    truth: list
    physical: str
    reason: str | None


def badge(rng, ui, w, h):
    """Random two-tone tiles, or list cards with an icon and two lines of text bars."""
    tile = np.full((h, w), 145, np.uint8)
    pattern = np.array(rng.choices([0, 47], k=30), np.uint8).reshape(5, 6)
    edge = h if ui else w
    tile[2:-2, 2:edge-2] += cv.resize(pattern, (edge-4, h-4), interpolation=cv.INTER_NEAREST)
    if ui:
        tile[5:9, h+2:rng.randrange(w-28, w-4)] += 47
        tile[13:16, h+2:rng.randrange(h+10, w-12)] += 47
    return tile


def make(layout, seed, case):
    """u is travel, v is reading order. Keep rendered slots separate from latent owners."""
    assert case in CASES and seed in SPLITS[layout]
    ui, vertical = layout == "lists", layout == "vertical"
    pair = {"reverse": "enter", "companion": "focus", "twin_other": "twins",
            "hidden_b": "hidden_a", "silent_b": "silent_a"}.get(case, case)
    rng = Random(seed*100 + CASES.index(pair))
    U, V = (400, 266) if ui else ((378, 246) if vertical else (360, 224))
    margin = rng.randint(15, 23)
    gap = rng.randint(10, 16) if ui else rng.randint(30, 36)
    border = U // 2 - gap
    regions = [(margin, 12, border, V-12), (U-border, 12, U-margin, V-12)]
    w, h = (rng.randrange(80, 116, 2), 22) if ui else (rng.randrange(14, 22, 2), rng.randrange(14, 22, 2))
    count = 4 if ui or vertical else 3
    tiles = [badge(rng, ui, w, h) for _ in range(count)]
    twin = case in ("twins", "twin_other", "exchange", "covered", *HIDDEN, *SILENT)
    if twin:
        tiles[1] = tiles[0]
    if case == "dim":
        tiles[0] = tiles[0] // 3
    # The intended reference is the panel on the left before optional mirroring.
    flip = bool(rng.getrandbits(1)) or case == "new_region"
    invert = rng.getrandbits(1)
    bg = rng.randint(21, 36)
    mirror = bool(rng.getrandbits(1))
    offset = rng.randint(-5, 5)
    y0 = rng.randint(37, 46)
    lanes = np.linspace(y0, V-y0, count).astype(int).tolist()
    lanes = [p + rng.randint(-4, 4) for p in lanes]
    # Assign the active pair to adjacent reading slots, not fixed screen coordinates.
    start = rng.randrange(count-1)
    slots = [start, start+1] + [j for j in range(count) if j not in (start, start+1)]
    focus = 1 if case in ("companion", "twin_other") else 0
    order = slots[focus]
    rank = count - order if mirror else order + 1
    if case == "no_target":
        rank = count + 1
    goal = Goal(rank, 0 if vertical else 1, 2 if flip else 1, "leave" if case == "exit" else "enter")
    # Positions are direct rendered observations, not event answers.
    path = {
        "reverse": [1, 1, 0, 0, 0, 0],
        "focus": [0, 0, 1, 1, 1, 1], "companion": [0, 0, 1, 1, 1, 1],
        "exit": [1, 1, 1, 0, 0, 0],
        "late": [0, 0, 0, 1, 1, 0],
        "pan": [0]*6, "flash": [0]*6, "bounce": [0, 0, 1, 0, 0, 0],
        "enter": [0, 0, 1, 1, 0, 0],
    }.get(case, [0, 0, 0, 1, 1, 1])
    if case in ("enter", "reverse"):
        path[4:] = [seed % 2]*2
    reason = {"new_region": "no_initial_reference", "no_target": "no_initial_subject",
              "covered": "lost_subject"}.get(case)
    if case in HIDDEN:
        reason = "indistinguishable"
    if case in SILENT:
        reason = "between_samples"
    images, truth = [], []

    for t, inside in enumerate(path):
        # Keep the first four images exactly permutable for the terminal-state pair.
        phase = (t % 2) if case in ("enter", "reverse") else t
        du, dv = ([13, 11, 0, -11, -13, -13][t]*(-1 if flip else 1), 2*t-5) if case == "pan" else (0, 0)
        layer = np.zeros((V, U), np.uint8)
        if case == "pattern":
            layer[::4, (t % 4)::4] = 15
        def rect(u, v, r, b):
            if flip:
                u, r = U-r, U-u
            if mirror:
                v, b = V-b, V-v
            box = (u+du, v+dv, r+du, b+dv)
            return (box[1], box[0], box[3], box[2]) if vertical else box

        ref = None
        for j, (l, a, r, b) in enumerate(regions):
            if j == 0 and t < 2 and case == "new_region":
                continue
            layer[a:b, l:r] = 41 + j*12
            if ui:
                layer[a+6:a+11, l+8:l+50+j*17] = 73
                layer[a+16:b-4:12, l+4:r-4] += 5
            if j == 0:
                ref = rect(l, a, r, b)
        indexes = slots.copy()
        # Snap across columns. Existing rows compact and reorder on insertion.
        if ui and inside != path[0] and case not in ("enter", "reverse", "twins", "twin_other", *SILENT):
            indexes[0], indexes[1] = indexes[1], indexes[0]
        if ui and inside:
            indexes[-1], indexes[-2] = indexes[-2], indexes[-1]
        if case == "exchange" and not ui and inside:
            indexes[0], indexes[1] = indexes[1], indexes[0]
        visible = []
        for k in range(count):
            y = lanes[indexes[k]]
            if k < 2:
                side = inside if k == (1 if case == "covered" else 0) else 0
                dist = 18 + offset//2
                if case == "bounce" and t == 2:
                    dist = 15
                if ui:
                    x = (margin + border)//2
                    x = x if side else U-x
                else:
                    # Continuous approach to the edge. The companion can also move.
                    if case == "pan" or case == "flash":
                        drift = 0
                    elif case in ("enter", "reverse"):
                        drift = phase*5
                    else:
                        drift = (5-2*phase) if not side else (2*phase-5)
                    x = border + (-1 if side else 1)*(dist + drift)
                    if k == 1 and case != "covered":
                        x = border + dist + (0 if case in ("pan", "flash") else phase*2)
            else:
                x = (margin + border)//2 if k % 2 else U - (margin + border)//2
            left, top = x-w//2, y-h//2
            # Covers remove the glyph from the stream. Its box is never supplied.
            lost = (case in HIDDEN and t == 2 and k < 2) or (case == "covered" and t >= 2 and k == 0)
            if lost:
                # The occluder does not fuse the two large reference components.
                layer[top:top+h, left:left+w] = 9
                layer[top:top+h:3, left:left+w] = 19
                visible.append(None)
            else:
                layer[top:top+h, left:left+w] = tiles[k]
                visible.append(rect(left, top, left+w, top+h))
        if case in ("hidden_b", "silent_b") and t > 2:
            visible[0], visible[1] = visible[1], visible[0]
        if flip:
            layer = layer[:, ::-1]
        if mirror:
            layer = layer[::-1]
        if vertical:
            layer = layer.T
            du, dv = dv, du
        image = np.roll(layer, (dv, du), (0, 1)) + bg
        if bool(invert) != (case == "flash" and t in (1, 3)):
            image = 255 - image
        images.append(np.ascontiguousarray(image))
        subject = None if case == "no_target" else visible[focus]
        truth.append(dict(subject=subject, objects=visible, reference=ref,
                          relation=membership(subject, ref), captured=t*60, available=t*60+8))
    # Derive the event independently from the rendered boxes at native resolution.
    # In the hidden twins, the two stable endpoints exist even though the middle is blind.
    changes = [f["relation"] for f in truth[:5]]
    physical = "steady"
    if changes[0] is not None and changes[0] == changes[1]:
        if any(changes[i] == changes[i+1] == (not changes[0]) for i in (2, 3)):
            physical = "leave" if changes[0] else "enter"
    return Scene(goal, images, truth, physical, reason)


def membership(box, region):
    if not box or not region:
        return None
    x, y, r, b = box
    l, t, u, v = region
    return l*2 < x+r < u*2 and t*2 < y+b < v*2
