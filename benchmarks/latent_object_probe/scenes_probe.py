"""Generated whole scenes. Keep styles, palettes and layout families grouped by split."""

import cv2 as cv
import numpy as np

N = 32
TRAIN = range(16)
DEV = range(16, 22)
TEST = range(22, N)
LABELS = ("background", "fish", "cup", "star", "penguin")


def draw(i):
    if not 0 <= i < N:
        raise ValueError(i)
    r = np.random.default_rng(9500 + i)
    split = 0 if i in TRAIN else (1 if i in DEV else 2)
    h, w = 240, 384
    yy, xx = np.mgrid[:h, :w]
    bg = [(42, 28, 28), (62, 54, 30), (40, 51, 73)][split]
    band = [np.sin(xx / 42 + yy / 31), np.cos(yy / 10), np.sin((xx - yy) / 14)][split]
    im = np.clip(np.array(bg) + band[..., None] * 14 + r.normal(0, 4, (h, w, 3)), 0, 255).astype(np.uint8)
    masks = np.zeros((h, w), np.uint8)
    palettes = [
        [(54, 152, 249), (122, 218, 111), (218, 129, 128), (92, 218, 228)],
        [(250, 201, 69), (55, 87, 211), (149, 234, 213), (151, 100, 235)],
        [(235, 131, 247), (184, 210, 74), (52, 198, 240), (231, 200, 149)],
    ]
    # Include a same-colour non-target. Its mask remains background.
    centres = [
        [(66, 63), (190, 65), (318, 63), (122, 173), (258, 174)],
        [(81, 57), (300, 58), (63, 172), (193, 142), (322, 172)],
        [(54, 92), (156, 53), (269, 55), (135, 176), (317, 167)],
    ][split]
    boxes = {}
    for (u, v), label in zip(centres, r.permutation([0, 1, 2, 3, 4]), strict=True):
        a = int(r.integers(29, 39))
        color = palettes[split][int(r.integers(4))]
        if i % 3 == 0:
            color = palettes[split][i % 4]
        theta = r.uniform(-0.16, 0.16) + [0, 0.19, -0.24][split]
        cx, cy = np.array([u, v]) + r.integers(-9, 10, 2)
        m = np.zeros((h, w), np.uint8)
        c, s = np.cos(theta), np.sin(theta)

        def pt(x, y, cx=cx, cy=cy, a=a, c=c, s=s):
            return int(cx + a * (x * c - y * s)), int(cy + a * (x * s + y * c))

        def poly(vertices, m=m, pt=pt):
            cv.fillPoly(m, [np.int32([pt(x, y) for x, y in vertices])], 1)

        def oval(x, y, rx, ry, m=m, pt=pt, a=a, theta=theta):
            cv.ellipse(m, pt(x, y), (int(rx * a), int(ry * a)), np.degrees(theta), 0, 360, 1, -1)

        if label == 1:
            oval(0.14, 0, 0.87, [0.48, 0.57, 0.62][split])
            poly([(-0.49, 0), (-1.12, -0.58), (-1.12, 0.58)])
            if split == 2:
                poly([(-0.42, -0.35), (0.15, -0.83), (0.4, 0)])
        elif label == 2:
            poly([(-0.91, -0.8), (0.91, -0.8), (0.61, 0.8), (-0.61, 0.8)])
            if split:
                cv.circle(m, pt(0.76, -0.17), int(0.41 * a), 1, int(0.14 * a))
        elif label == 3:
            count = [5, 6, 7][split] * 2
            poly(
                [
                    (np.cos(t) * k, np.sin(t) * k)
                    for t, k in zip(np.arange(count) * 2 * np.pi / count, np.tile([1, 0.46], count // 2), strict=True)
                ]
            )
        elif label == 4:
            oval(0, 0.12, 0.61, 0.86)
            oval(0, -0.52, 0.49, 0.5)
            poly([(0.32, -0.46), (0.80, -0.26), (0.32, -0.22)])
            poly([(-0.28, -0.34), (-1, 0.45), (-0.19, 0.27)])
        else:
            oval(0, 0, 0.82, 0.65)
        if np.any(masks[m > 0]):
            raise RuntimeError("overlapping instance")
        im[m > 0] = color
        edge = cv.morphologyEx(m, cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        im[edge > 0] = np.array(color) * 0.58
        if label == 1:
            cv.circle(im, pt(0.56, -0.1), 4, (23, 25, 21), -1)
        if label == 2:
            cv.line(im, pt(-0.77, -0.55), pt(0.77, -0.55), (231, 234, 240), 3)
        if label == 4:
            cv.ellipse(
                im, pt(0.05, 0.25), (int(a * 0.36), int(a * 0.53)), np.degrees(theta), 0, 360, (223, 225, 223), -1
            )
            cv.circle(im, pt(0.2, -0.54), 3, (20, 18, 22), -1)
        masks[m > 0] = label
        x, y, b, d = cv.boundingRect(m)
        boxes[int(label)] = [x, y, x + b, y + d]
    return im, masks, boxes


def targets(i):
    _, m, b = draw(i)
    occ = np.eye(len(LABELS), dtype=np.float32)[m].reshape(15, 16, 24, 16, -1).mean((1, 3))
    return occ.argmax(2), occ, b
