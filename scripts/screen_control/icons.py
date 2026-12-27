"""Read-only MobileNet hint. Model and normalization from observer@001717e."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

MODEL_ID = "3c50c4e215690a21503f197b700ffc6983aa4c50f3d4761b35ae1290a3d148e8"
NAMES = "横线 方框 重叠方框 叉号 播放 暂停 下一项 上一项 快进 滑块在左 滑块在右 已勾选 更多 菜单 加号 其他".split()


def normalize(im):
    import numpy as np
    from PIL import Image

    im = im.convert("RGB")
    a = np.asarray(im)
    bg = a[0, 0].astype(np.int16)
    delta = np.abs(a.astype(np.int16) - bg).max(axis=2)
    yy, xx = np.nonzero(delta > max(18, int(delta.max()) * 0.48))
    if len(xx) >= 3:
        l, r = int(xx.min()), int(xx.max()) + 1
        t, b = int(yy.min()), int(yy.max()) + 1
        side = max(6, round(max(r - l, b - t) * 1.62))
        square = Image.new("RGB", (side, side), tuple(bg.tolist()))
        square.paste(im.crop((l, t, r, b)), ((side - r + l) // 2, (side - b + t) // 2))
        im = square
    a = np.asarray(im.resize((96, 96), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))[None]


@lru_cache(maxsize=1)
def network():
    import onnxruntime as ort

    blob = (Path(__file__).resolve().parents[2] / "assets/vision/icons16-w16.onnx").read_bytes()
    if sha256(blob).hexdigest() != MODEL_ID:
        raise ValueError("model checksum mismatch")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(blob, opts, providers=["CPUExecutionProvider"])


def hint(frame, point):
    import numpy as np

    frame.screen(point)
    x, y = point
    w, h = frame.image.size
    patch = frame.image.crop((max(0, x - 16), max(0, y - 16), min(w, x + 16), min(h, y + 16)))
    if max(b - a for a, b in patch.getextrema()) < 20:
        return "无法区分"
    logits = network().run(None, {"input": normalize(patch)})[0][0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    category = int(probs.argmax())
    if not probs[category] >= 0.90 or category == len(NAMES) - 1:
        return "无法区分"
    return NAMES[category]
