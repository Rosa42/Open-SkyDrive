"""Verified offline graph taps. Inference accepts pixels, never filenames or scene names."""

import importlib.util
import os
import sys
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sonic_temporal"))
from encoder import BASE, small_grid, verify  # noqa: E402
from delta import load_projection  # noqa: E402

sys.path.pop(0)

ROOT = Path(os.environ.get("SONIC_PRO_LAB", Path(os.environ.get("TEMP", ".")) / "sky-sonic-pro-probe"))
V = "desktop-vision-native34-960x672.onnx"
DEPTHS = [0, 1, 2, 4, 8, 12, 16]
TAPS = {
    "P": "/patch_embedder/Add_1_output_0",
    **{f"L{i}": f"/layers.{i - 1}/Add_1_output_0" for i in DEPTHS[1:]},
    "Pool": "/pooler/MatMul_output_0",
}
LM = "/lm/embedding_projection/MatMul_output_0"
cv.setNumThreads(1)


def elapsed(start):
    return round(1000 * (perf_counter() - start), 4)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def session(graph, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(graph, opts, providers=["CPUExecutionProvider"])
    sess.disable_fallback()
    return sess


def expose(model, names):
    graph = model.graph
    outputs = {v for n in graph.node for v in n.output}
    for name in names:
        if name not in outputs:
            raise ValueError(name)
        graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1 if name != LM else None, None, 768])
        )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def preprocess(frame, size):
    w, h = size
    im = ImageOps.contain(Image.fromarray(cv.cvtColor(frame, cv.COLOR_BGR2RGB)), size, Image.Resampling.BICUBIC)
    left, top = (w - im.width) // 2, (h - im.height) // 2
    canvas = Image.new("RGB", size, (128, 128, 128))
    canvas.paste(im, (left, top))
    tiles = np.asarray(canvas).reshape(h // 16, 16, w // 16, 16, 3).transpose(0, 2, 1, 3, 4)
    pixels = tiles.reshape(1, -1, 768).astype(np.float32) * np.float32(1 / 255)
    H, W = frame.shape[:2]
    # Screen xy -> canvas xy. Rounded resize can have different scales.
    transform = np.array([im.width / W, im.height / H, left, top], np.float32)
    return pixels, transform


def weights(boxes, transform, shape, stride=16):
    """Fractional coverage of each cell. XYXY half open, no integer snap."""
    h, w = shape[:2]
    sx, sy, x, y = transform
    boxes = (np.asarray(boxes, np.float32).reshape(-1, 4) * [sx, sy, sx, sy] + [x, y, x, y]) / stride

    def overlap(a, b, n):
        cells = np.arange(n)
        return np.maximum(0, np.minimum(b[:, None], cells + 1) - np.maximum(a[:, None], cells))

    l, t, r, b = boxes.T
    a = overlap(t, b, h)[:, :, None] * overlap(l, r, w)[:, None, :]
    a = a.reshape(len(boxes), h * w)
    if np.any(a.sum(1) <= 0):
        raise ValueError("empty or out of bounds ROI")
    return (a / a.sum(1, keepdims=True)).astype(np.float32)


def region(features, name, boxes, transform):
    x = features[name]
    if name == "Global":
        return np.repeat(x, len(boxes), axis=0)
    stride = 48 if name in ("Pool", "Slots", "LM") else 16
    return unit(weights(boxes, transform, x.shape, stride) @ x.reshape(-1, x.shape[-1]))


class Tower:
    def __init__(self, size=(480, 288), threads=6, root=ROOT, *, backend=None, lean=False):
        start = perf_counter()
        self.verified = verify(root)
        self.verify_ms = elapsed(start)
        self.size = size
        self.calls = 0
        self.root = root / BASE
        t = perf_counter()
        spec = importlib.util.spec_from_file_location("worldseek_ref", self.root / "embed.py")
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        self.ref = ref
        path = self.root / V
        model = onnx.load(path) if size == (960, 672) else onnx.load_from_string(small_grid(path, *size))
        params = {p.name: p for p in model.graph.initializer}

        def param(name):
            return onnx.numpy_helper.to_array(params[name]).copy()

        np.testing.assert_array_equal(load_projection(root / "vision_bridge.safetensors"), param("onnx::MatMul_6669"))
        self.proj = param("onnx::MatMul_7270")
        self.scale = param("/pooler/Constant_13_output_0")
        self.eps = param("/projector/embedding_pre_projection_norm/Constant_2_output_0")
        self.div = param("/Constant_2_output_0")
        self.taps = {} if lean else TAPS
        build = backend or session
        self.vision = build(expose(model, self.taps.values()), threads)
        params.clear()
        del model
        self.language = build(expose(onnx.load(self.root / ref.TEXT), [LM]), threads)
        self.load_ms = elapsed(t)

    def text(self, names):
        out = []
        for name in names:
            x, mask, _, _ = self.ref.prepare(self.root, name)
            out.append(self.language.run(["embedding"], {"inputs_embeds": x, "attention_mask": mask})[0][0])
        return unit(np.stack(out))

    def project(self, x):
        v = x * self.scale
        return (v / np.sqrt((v * v).mean(-1, keepdims=True) + self.eps) @ self.proj) / self.div

    def language_slots(self, slots):
        n, count, _ = slots.shape
        ids = np.array([2, 255999, *([258880] * count), 258882, 1], np.int64)
        x = np.repeat(self.ref.lookup(ids, self.root / "native-embedding.bin"), n, axis=0)
        x[:, 2:-2] = slots
        embedding, tokens = self.language.run(
            None, {"inputs_embeds": x, "attention_mask": np.ones(x.shape[:2], np.int64)}
        )
        np.testing.assert_allclose(unit(tokens.mean(1)), embedding, atol=1e-5)
        return unit(embedding), tokens[:, 2:-2]

    def repool(self, features, boxes, transform, grid=1):
        # Reuse the L16 map. One batch of short LM sequences, no additional vision passes.
        parts = []
        for l, t, r, b in boxes:
            xs, ys = np.linspace(l, r, grid + 1), np.linspace(t, b, grid + 1)
            parts.extend([xs[x], ys[y], xs[x + 1], ys[y + 1]] for y in range(grid) for x in range(grid))
        f = features["L16"]
        pooled = weights(parts, transform, f.shape) @ f.reshape(-1, 768)
        slots = self.project(pooled).reshape(len(boxes), grid * grid, 512)
        return self.language_slots(slots)[0]

    def forward(self, frame):
        start = perf_counter()
        pixels, transform = preprocess(frame, self.size)
        t = perf_counter()
        slots, *maps = self.vision.run(None, {"pixel_values": pixels})
        self.calls += 1
        v = elapsed(t)
        t = perf_counter()
        global_vector, tokens = self.language_slots(slots)
        lm = elapsed(t)
        w, h = self.size
        feats = {"RGB": pixels.reshape(h // 16, w // 16, 768)}
        for key, z in zip(self.taps, maps, strict=True):
            s = 48 if key == "Pool" else 16
            feats[key] = z.reshape(h // s, w // s, 768)
        feats["Slots"] = slots.reshape(h // 48, w // 48, 512)
        feats["LM"] = tokens.reshape(h // 48, w // 48, 768)
        feats["Global"] = global_vector
        return feats, transform, dict(vision=v, lm=lm, total=elapsed(start))
