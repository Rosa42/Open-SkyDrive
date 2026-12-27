"""CPU-only MobileNet. Only narrow icon crops reach this module."""

from hashlib import sha256
from pathlib import Path

from .samples import MODEL_ID, SHAPES, CLASSES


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


class Model:
    def __init__(self, centers=None):
        import numpy as np
        import onnxruntime as ort

        p = Path(__file__).resolve().parents[2] / "assets/vision/icons16-w16.onnx"
        blob = p.read_bytes()
        if sha256(blob).hexdigest() != MODEL_ID:
            raise ValueError("model checksum mismatch")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(blob, opts, providers=["CPUExecutionProvider"])
        self.centers = {k: np.asarray(v, dtype=np.float32) for k, v in (centers or {}).items()}
        if any(k not in CLASSES or v.shape != (576,) or not np.isfinite(v).all() for k, v in self.centers.items()):
            raise ValueError("invalid feature centers")

    def features(self, im):
        import numpy as np

        logits, embedding = self.net.run(None, {"input": normalize(im)})
        p = np.exp(logits[0] - logits.max())
        vec = embedding[0]
        return p / p.sum(), vec / max(float(np.linalg.norm(vec)), 1e-8)

    def predict(self, im):
        p, vec = self.features(im)
        if self.centers:
            ranks = sorted(((float(v @ vec), k) for k, v in self.centers.items()), reverse=True)
            if len(ranks) > 1 and ranks[0][0] >= 0.96 and ranks[0][0] - ranks[1][0] >= 0.04:
                return ranks[0][1], min(1.0, ranks[0][0]), "local"
        return SHAPES[int(p.argmax())], float(p.max()), "base"


def stop_glyph(im):
    """A solid high contrast square inside a circular send control may veto idle, never grant it."""
    import numpy as np

    a = np.asarray(im.convert("L").resize((32, 32)), dtype=np.int16)
    outer = np.concatenate(
        [a[5:7, 12:20].flatten(), a[25:27, 12:20].flatten(), a[12:20, 5:7].flatten(), a[12:20, 25:27].flatten()]
    )
    mask = np.abs(a - np.median(outer)) >= 70
    return bool(mask[12:20, 12:20].mean() > 0.90 and mask[7:25, 7:25].mean() < 0.8)
