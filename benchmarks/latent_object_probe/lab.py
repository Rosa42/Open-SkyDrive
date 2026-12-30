"""Offline objects study. No app access. Inputs are images, never emulator state."""

import os
import sys
import json
import hashlib
from pathlib import Path
from time import perf_counter

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import cv2 as cv  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMP = Path(os.environ.get("TEMP", "/tmp"))
ASSETS = Path(os.environ.get("SONIC_PRO_LAB", TEMP / "sky-sonic-pro-probe"))
FRAMES = Path(os.environ.get("SPATIAL_FRAMES", TEMP / "sky-arena-study-1229/train"))
LEVEL = Path(os.environ.get("PENGUIN_FRAMES", ROOT / ".scratch/arena-edge/penguin-study/refined"))
TMP = Path(os.environ.get("LATENT_TMP", ROOT / ".scratch/latent-object-probe"))
OUT = Path(os.environ.get("LATENT_OUT", HERE / "results"))
FIG = OUT / "figures"
sys.path.insert(0, str(HERE.parent / "sonic_temporal"))
cv.setNumThreads(1)
LAYERS = ["RGB", "Proj", "P"] + [f"L{k}" for k in range(1, 17)]
MAPS = LAYERS + ["Pool", "Slots", "LM"]
SIZES = {"real": (960, 672), "syn": (384, 240)}
WORDS = [
    "fish",
    "penguin",
    "ice platform",
    "icicle",
    "cup",
    "ball",
    "card",
    "button",
    "text",
    "mountain",
    "heart",
    "clock",
    "cat",
    "star",
    "sailboat",
    "lighthouse",
    "building",
]
# Fixed set. A2 train clip and the whole refined playthrough (R) are different recordings.
KEYS = [
    "R-0",
    "R-523",
    "A2-385",
    "A1-235",
    "E3-180",
    "B3-308",
    "A1-0",
    "R-477",
    "A1-350",
    "E3-252",
    "A2-605",
    "B3-345",
    "B1-6",
    "R-0x",
    "blank",
    "shift",
]
EXTRA = [
    "A1-335",
    "A1-343",
    "A1-358",
    "A1-365",
    "A2-437",
    "A2-490",
    "A2-545",
    "B3-320",
    "B3-332",
    "B3-356",
    "B3-385",
    "E3-198",
    "E3-216",
    "E3-234",
    *[f"B1-{i}" for i in range(1, 6)],
]


def save(name, obj):
    path = OUT / name
    path.parent.mkdir(exist_ok=True, parents=True)

    def fmt(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))

    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=fmt, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path):
    return json.loads(path.read_bytes())


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def timing(t):
    return round((perf_counter() - t) * 1000, 4)


def image(key):
    if key == "blank":
        return np.full((800, 1280, 3), 128, np.uint8)
    if key == "shift":
        return cv.warpAffine(
            image("R-0"), np.float32([[1, 0, 128], [0, 1, -64]]), (1280, 800), borderValue=(128, 128, 128)
        )
    if key == "R-0x":
        im = image("R-0")
        for x, y in [(340, 392), (865, 536), (741, 298)]:
            cv.ellipse(im, (x, y), (15, 7), 0, 0, 360, (48, 144, 255), -1, cv.LINE_AA)
        return im
    if key.startswith("S"):
        from scenes_probe import draw

        return draw(int(key[1:]))[0]
    scene, n = key.split("-")
    p = LEVEL / f"before-{int(n):04d}.jpg" if scene == "R" else FRAMES / scene / f"{int(n):05d}.jpg"
    im = cv.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv.IMREAD_COLOR)
    if im is None or im.shape != (800, 1280, 3):
        raise ValueError(p)
    return im


def canvas(bgr, size):
    w, h = size
    im = ImageOps.contain(Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB)), size, Image.Resampling.BICUBIC)
    x, y = (w - im.width) // 2, (h - im.height) // 2
    can = Image.new("RGB", size, (128, 128, 128))
    can.paste(im, (x, y))
    return np.array(can), np.float32([im.width / bgr.shape[1], im.height / bgr.shape[0], x, y])


def pixels(rgb):
    h, w = rgb.shape[:2]
    return rgb.reshape(h // 16, 16, w // 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(1, -1, 768).astype(
        np.float32
    ) * np.float32(1 / 255)


def cache(arm, key, name):
    return TMP / arm / key / (name + ".npy")


def load(key, layer, arm="real"):
    return np.load(cache(arm, key, layer), mmap_mode="r", allow_pickle=False)


def dump(arm, key, name, z):
    path = cache(arm, key, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(z).all():
        raise ValueError(path)
    np.save(path, z, allow_pickle=False)


def grid(shape, xy, step=16):
    h, w = shape[:2]
    y, x = np.mgrid[:h, :w]
    return np.stack([((x + 0.5) * step - xy[2]) / xy[0], ((y + 0.5) * step - xy[3]) / xy[1]], axis=-1)


def coverage(shape, xy, boxes, step=16):
    sx, sy, l, t = xy
    b = (np.float32(boxes).reshape(-1, 4) * [sx, sy, sx, sy] + [l, t, l, t]) / step

    def length(i, j, n):
        a = np.arange(n)
        return np.maximum(0, np.minimum(b[:, j, None], a + 1) - np.maximum(a, b[:, i, None]))

    return (length(1, 3, shape[0])[:, :, None] * length(0, 2, shape[1])[:, None, :]).astype(np.float32)


def regions(z, xy, boxes, step=16):
    a = coverage(z.shape, xy, boxes, step).reshape(len(boxes), -1)
    if np.any(a.sum(1) <= 0):
        raise ValueError("empty region")
    return unit(a @ z.reshape(-1, z.shape[-1]))


def session(model, threads):
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    s = ort.InferenceSession(model, opt, providers=["CPUExecutionProvider"])
    s.disable_fallback()
    return s
