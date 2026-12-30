"""Controlled screen triples. Ground truth is separate from sorted visible candidates."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import cv2 as cv
import numpy as np

SIZE = (192, 96)
HERE = Path(__file__).resolve().parent
LABELS = HERE.parents[1] / "sonic_spatial/evaluation/labels.json"
ROI = (64, 208, 1216, 688)
CASES = (
    "translate",
    "scale",
    "rotate",
    "colour",
    "partial",
    "covered",
    "background",
    "pan",
    "cross",
    "swap",
    "hidden_swap",
    "hidden_stay",
    "appear",
    "disappear",
    "toggle",
    "blink",
    "animation",
    "still",
)
DEV = range(10, 14)
TEST = range(110, 118)


@dataclass
class View:
    image: np.ndarray
    xy: np.ndarray
    wh: tuple
    ms: float
    seq: int


def sample(im, objects, wh, t, i):
    # Coordinates carry no identity order. Identity labels never enter assignment.
    objects = sorted(objects, key=lambda x: x[1:])
    xy = np.asarray([obj[1:] for obj in objects], np.float32).reshape(-1, 2)
    return View(im, xy, wh, t, i), [obj[0] for obj in objects]


def background(seed):
    rng = np.random.default_rng(seed)
    tex = rng.integers(10, 80, (16, 32, 3), dtype=np.uint8)
    return cv.resize(tex, SIZE, interpolation=cv.INTER_LINEAR)


def card(img, xy, identity, *, scale=1, angle=0, colour=False, on=False):
    # Same silhouette and base colour. Only the marks on the left differ.
    tmp = np.zeros((44, 44, 3), np.uint8)
    cv.rectangle(tmp, (8, 9), (36, 35), (226, 220, 207), -1)
    fill = (88, 147, 210) if colour else (188, 102, 50)
    cv.rectangle(tmp, (10, 11), (34, 33), fill, -1)
    if identity == 0:
        cv.rectangle(tmp, (11, 13), (15, 30), (253, 251, 252), -1)
    elif identity == 1:
        cv.rectangle(tmp, (11, 13), (30, 17), (253, 251, 252), -1)
    else:
        cv.circle(tmp, (14, 14), 3, (240, 245, 242), -1)
    cv.circle(tmp, (22, 22), 4, (28, 225, 21) if on else (30, 31, 235), -1)
    mat = cv.getRotationMatrix2D((22, 22), angle, scale)
    mat[:, 2] += np.array(xy) - 22
    warped = cv.warpAffine(tmp, mat, SIZE, flags=cv.INTER_NEAREST)
    mask = warped.max(2) > 0
    img[mask] = warped[mask]


def triple(seed, case):
    if case not in CASES:
        raise ValueError(case)
    rng = np.random.default_rng(seed)
    # Distinct backgrounds, starting positions and shift for each complete scene.
    dx, dy = rng.integers(-6, 7, size=2).tolist()
    step = rng.integers(5, 10).item()
    if seed % 2:
        step *= -1
    reverse = seed % 3 == 0
    result = []
    for i in range(3):
        end = i == 2
        img = background(seed + (10000 if end and case == "background" else 0))
        pan = i * step if case == "pan" else 0
        if pan:
            img = np.roll(img, pan, axis=1)
        if case == "animation":
            cv.rectangle(img, (157, 2), (177, 13), (60 + i * 90, 190, 188), -1)
        left, right = 49 + dx, 143 + dx
        y = 52 + dy
        if case == "translate":
            left += i * step
            right += i * step
        if case == "cross":
            left += 36 * i
            right -= 36 * i
        if case == "swap" and end:
            left, right = right, left
        if case == "hidden_swap" and end:
            left, right = right, left
        ys = (y - 15, y + 15) if case == "cross" else (y, y)
        objects = []
        for k, (x, cy) in enumerate(zip([left + pan, right + pan], ys, strict=True)):
            uid = int(reverse) ^ k
            if case == "disappear" and end and uid == 1:
                continue
            same = case in ("hidden_swap", "hidden_stay")
            card(
                img,
                (x, cy),
                0 if same else uid,
                scale=(1.25 if uid else 0.8) if case == "scale" and end else 1,
                angle=(35 if uid else -35) if case == "rotate" and end else 0,
                colour=case == "colour" and end,
                on=case == "toggle" and end and uid == 0,
            )
            objects.append((uid, x, cy))
        if (case == "appear" and end) or (case == "blink" and i == 1):
            card(img, (96, y), 2)
            objects.append((2, 96, y))
        if case in ("covered", "hidden_swap", "hidden_stay") and i == 1:
            cv.rectangle(img, (16, 19), (176, 85), (128, 128, 128), -1)
            objects = []
        if case == "partial" and end:
            cv.rectangle(img, (left - 17, y - 17), (left - 3, y + 17), (128, 128, 128), -1)
        result.append(sample(img, objects, (30, 30), i * 33.33, i))
    return result


def predictive(seed, *, fault="none"):
    """A no-label learning problem with commanded camera shift in the final step."""
    rng = np.random.default_rng(seed)
    im = background(seed)
    positions = [(x + int(rng.integers(-7, 8)), int(rng.integers(26, 70))) for x in (41, 148)]
    for k, xy in enumerate(positions):
        card(im, xy, k, angle=int(rng.integers(-24, 24)))
    dx = int(rng.choice([-16, 0, 16]))
    action = int(rng.choice([-16, 16]))
    nxt = np.roll(im, 0 if fault == "miss" else action, axis=1)
    if fault == "new":
        card(nxt, (96, 48), 2)
    return [np.roll(im, -dx, axis=1), im, nxt], action


def real_view(frames, game, seq, rows, row=None):
    meta = rows[seq]
    raw = (frames / game / f"{seq:05d}.jpg").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if meta["i"] != seq:
        raise ValueError(seq)
    im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    if im.shape != (800, 1280, 3):
        raise ValueError(im.shape)
    l, t, r, b = ROI
    im = im[t:b, l:r].copy()
    objects = []
    if row is not None:
        if digest != row["sha256"] or meta["arrival_ms"] != row["arrival_ms"]:
            raise ValueError(f"Changed fixture: {game}-{seq}")
        for obj in row["objects"]:
            a, y, c, z = obj["box"]
            objects.append((obj["id"], (a + c) / 2 - l, (y + z) / 2 - t))
    else:
        blue, green, red = cv.split(im)
        if game == "A1":
            fg = (red > 120) & (cv.subtract(red, green) > 45) & (cv.subtract(red, blue) > 45)
        else:
            fg = cv.cvtColor(im, cv.COLOR_BGR2GRAY) > 145
        stats = cv.connectedComponentsWithStats(fg.astype("uint8"))[2][1:]
        for x, y, w, h, area in stats.tolist():
            if area > 1000:
                objects.append((None, x + w / 2, y + h / 2))
    wh = (104, 120) if game == "A1" else (298, 118)
    return sample(im, objects, wh, meta["arrival_ms"], seq), digest


def annotations():
    return json.loads(LABELS.read_text(encoding="utf8"))
