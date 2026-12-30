"""Offline CPU adapter for the verified WorldSeek base of SonicDecision-Pro."""

import hashlib
import importlib.util
import json
import struct
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

HASHES = {
    "backbone.safetensors": "10d65cd1ffc26fda5330775919d81070d123c685d700c6381c79a4ab73c2a3c2",
    "vision_bridge.safetensors": "87c292b24253a7e50ec94bd0d3d71ac5e78ed41f73008f01000ddff11c794d4d",
    "WorldSeek-Embedding-Mini/model.safetensors": "3f05e6f0d8057967e485a924d54343fab6ac85f11566d3f36b082d8c50fe2c49",
}
BASE = "WorldSeek-Embedding-Mini-ONNX"
GRAPH = {
    "desktop-text-native34.onnx": "093a258ff4a50a127f0a5410a7913c6b567c26efe3e005f093ac4ee0aa87062a",
    "desktop-text-native34.weights": "c3e02958c57a461b83938b13fdd97bb3586f68e634b25134c571d327e9b91a69",
    "desktop-vision-native34-960x672.onnx": "25a07b5f8677e5c1e25b664ec17107bb8a2eaee965ec04e386ca73f90bd5495a",
    "native-embedding.bin": "2fe1b446c5d947b1783f74a76d278177554d551f43c3ccb509c76450efd7a7d1",
    "tokenizer.json.xz": "69d3f57f064ada637e7269fbd8cbe6ec6dca93f61bf4c2ed95770dddb571d355",
    "embed.py": "72a3912591844e7866b7ed1d599a7ada87796f49d75465044ca7176b4222b2ce",
}


def check_file(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Unexpected asset: {path.name}")


def tensor_digests(path):
    data = np.memmap(path, mode="r", dtype="uint8")
    start = 8 + struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:start].tobytes())
    result = {}
    for k, v in header.items():
        if k != "__metadata__":
            i, j = v["data_offsets"]
            result[k] = (v["dtype"], v["shape"], hashlib.sha256(data[start + i : start + j]).hexdigest())
    return result


def verify(root):
    for name, sha in HASHES.items():
        check_file(root / name, sha)
    for name, sha in GRAPH.items():
        check_file(root / BASE / name, sha)
    body, vision, base = (tensor_digests(root / name) for name in HASHES)
    if body.keys() & vision.keys() or {**body, **vision} != base:
        raise ValueError("Pro and base weights differ")
    return {"backbone": len(body), "bridge": len(vision), "matched": len(base)}


def small_grid(path, width, height):
    """Experimental only. Slice the original 60x42 positional grid and 3x3 pools."""
    import onnx
    from onnx import numpy_helper as nh

    if not (0 < width <= 960 and 0 < height <= 672 and width % 48 == height % 48 == 0):
        raise ValueError("Grid must consist of whole 48x48 pools")
    model = onnx.load(path)
    g = model.graph
    patch = np.arange(2520).reshape(42, 60)[: height // 16, : width // 16].ravel()
    pool = np.arange(280).reshape(14, 20)[: height // 48, : width // 48].ravel()
    changed = 0
    for t in g.initializer:
        if list(t.dims) == [1, 280, 2520]:
            weights = nh.to_array(t)[:, pool][:, :, patch]
            if not np.allclose(weights.sum(axis=-1), 1):
                raise ValueError("partial pool")
            t.CopyFrom(nh.from_array(weights, name=t.name))
        elif len(t.dims) == 3 and t.dims[1] == 2520:
            t.CopyFrom(nh.from_array(nh.to_array(t)[:, patch], name=t.name))
        else:
            continue
        changed += 1
    if changed != 5:
        raise ValueError("unexpected vision graph")
    g.input[0].type.tensor_type.shape.dim[1].dim_value = len(patch)
    g.output[0].type.tensor_type.shape.dim[1].dim_value = len(pool)
    del g.value_info[:]
    onnx.checker.check_model(model)
    return model.SerializeToString()


class Encoder:
    def __init__(self, root: Path, size=(960, 672), threads=6):
        self.verified = verify(root)
        start = time.perf_counter()
        self.root = root / BASE
        spec = importlib.util.spec_from_file_location("worldseek_reference", self.root / "embed.py")
        self.ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ref)
        self.size = size
        self.text = self.ref.session(self.root / self.ref.TEXT, "cpu", threads)
        vis = self.root / self.ref.VISION
        if size == (960, 672):
            self.vision = self.ref.session(vis, "cpu", threads)
        else:
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            self.vision = ort.InferenceSession(small_grid(vis, *size), options, providers=["CPUExecutionProvider"])
            self.vision.disable_fallback()
        self.load_ms = (time.perf_counter() - start) * 1000

    def encode(self, text="", frames=()):
        if not frames:
            x, mask, _, _ = self.ref.prepare(self.root, text)
        else:
            # Images are BGR numpy arrays. Stack oldest at the top in the montage arm.
            bgr = np.vstack(frames) if len(frames) > 1 else frames[0]
            src = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
            w, h = self.size
            im = ImageOps.contain(src, (w, h), Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (w, h), (128, 128, 128))
            canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
            patches = np.asarray(canvas).reshape(h // 16, 16, w // 16, 16, 3).transpose(0, 2, 1, 3, 4)
            pixels = patches.reshape(1, -1, 768).astype(np.float32) * np.float32(1 / 255)
            (slots,) = self.vision.run(["visual_slots"], {"pixel_values": pixels})
            n = (w // 48) * (h // 48)
            body = self.ref.load_tokenizer(self.root).encode(text, add_special_tokens=False).ids if text else []
            ids = np.array([2, *body, 255999, *([258880] * n), 258882, 1], dtype=np.int64)
            x = self.ref.lookup(ids, self.root / "native-embedding.bin")
            x[:, len(body) + 2 : len(body) + 2 + n] = slots
            mask = np.ones((1, len(ids)), dtype=np.int64)
        (vector,) = self.text.run(["embedding"], {"inputs_embeds": x, "attention_mask": mask})
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0 or vector.shape != (1, 768):
            raise ValueError("invalid embedding")
        return vector[0] / norm
