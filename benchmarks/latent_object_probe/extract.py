"""One vision call per frame. Export the two embeddings, all residuals, pool, slots and LM."""

import argparse
import importlib.util
import platform
from lab import (
    ASSETS,
    TMP,
    SIZES,
    KEYS,
    EXTRA,
    WORDS,
    MAPS,
    LAYERS,
    np,
    cv,
    canvas,
    pixels,
    save,
    dump,
    session,
    digest,
    image,
    timing,
    perf_counter,
    unit,
)
import onnx
from onnx import numpy_helper as nh
import onnxruntime as ort
import psutil
from encoder import BASE, GRAPH, verify, small_grid, check_file
from delta import load_projection

DINO_SHA = "dfce54a839b491f395c516350ebb4a78f947e9170a6beac0f2bc5638e0f09d61"
TAPS = [
    "/patch_embedder/input_proj/MatMul_output_0",
    "/patch_embedder/Add_1_output_0",
    *[f"/layers.{i}/Add_1_output_0" for i in range(16)],
    "/pooler/MatMul_output_0",
]
LM = "/lm/embedding_projection/MatMul_output_0"


def expose(m, names):
    have = {a for n in m.graph.node for a in n.output}
    for name in names:
        if name not in have:
            raise KeyError(name)
        m.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [None, None, 768]))
    onnx.checker.check_model(m)
    return m.SerializeToString()


def randomize(m, seed):
    """Fresh same-topology vision tower, quantized Gaussian matrices, unit RMS gains."""
    rng = np.random.default_rng(seed)
    touched = {}
    for p in m.graph.initializer:
        n = p.name
        a = nh.to_array(p)
        if n.endswith(".codes"):
            # Nibbles, zero point 8. Same layout as MatMulNBits, no learned scales.
            z = np.clip(np.rint(2 * rng.standard_normal((*a.shape, 2))), -8, 7).astype(np.int16) + 8
            b = (z[..., 0] + 16 * z[..., 1]).astype(np.uint8)
        elif n.endswith(".zeros"):
            b = np.full_like(a, 0x88)
        elif n.endswith(".scales"):
            b = np.full_like(a, 0.01)
        elif n.startswith("onnx::Mul_") and a.size in (64, 768):
            b = np.ones_like(a)
        elif n in ("onnx::MatMul_6669", "onnx::MatMul_7270", "/patch_embedder/Where_output_0"):
            b = rng.normal(0, 0.02, a.shape).astype(a.dtype)
        else:
            continue
        p.CopyFrom(nh.from_array(b, n))
        touched[n] = digest(b)
    if sum(n.endswith(".codes") for n in touched) != 112 or sum(n.startswith("onnx::Mul_") for n in touched) != 96:
        raise ValueError(("missing weights", list(touched)[:10], len(touched)))
    return digest("".join(touched.values()).encode())


class Vision:
    def __init__(self, size, threads, random_seed=None, language=False):
        self.root = ASSETS / BASE
        self.language = language
        self.size = size
        name = "desktop-vision-native34-960x672.onnx"
        file = self.root / name
        model = onnx.load(file) if size == SIZES["real"] else onnx.load_from_string(small_grid(file, *size))
        self.init_hash = None
        if random_seed is not None:
            self.init_hash = randomize(model, random_seed)
        p = {i.name: i for i in model.graph.initializer}

        def get(n, params=p):
            return nh.to_array(params[n]).copy()

        self.w = get("onnx::MatMul_6669")
        self.abspos = get("/patch_embedder/Where_output_0")
        self.v = get("onnx::MatMul_7270")
        self.eps = get("/projector/embedding_pre_projection_norm/Constant_2_output_0")
        self.scale = get("/pooler/Constant_13_output_0")
        self.div = get("/Constant_2_output_0")
        if random_seed is None:
            np.testing.assert_array_equal(self.w, load_projection(ASSETS / "vision_bridge.safetensors"))
        self.s = session(expose(model, TAPS), threads)
        del model, p, get
        if language:
            spec = importlib.util.spec_from_file_location("reference", self.root / "embed.py")
            self.ref = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.ref)
            self.text = session(expose(onnx.load(self.root / self.ref.TEXT), [LM]), threads)

    def menu(self):
        out = []
        for word in WORDS:
            x, mask, _, _ = self.ref.prepare(self.root, word)
            out.append(self.text.run(["embedding"], {"inputs_embeds": x, "attention_mask": mask})[0][0])
        return unit(np.stack(out))

    def run(self, bgr):
        t = perf_counter()
        w, h = self.size
        view, xy = canvas(bgr, self.size)
        x = pixels(view)
        start = perf_counter()
        slots, *z = self.s.run(None, {"pixel_values": x})
        vtime = timing(start)
        f = {}
        for name, y in zip(MAPS[:-1], [x, *z, slots], strict=True):
            s = 16 if name in LAYERS else 48
            f[name] = y.reshape(h // s, w // s, 512 if name == "Slots" else 768)
        lm_ms = None
        if self.language:
            lt = perf_counter()
            ids = np.array([2, 255999, *([258880] * slots.shape[1]), 258882, 1], np.int64)
            xlm = self.ref.lookup(ids, self.root / "native-embedding.bin")
            xlm[:, 2:-2] = slots
            result, local = self.text.run(
                None, {"inputs_embeds": xlm, "attention_mask": np.ones(xlm.shape[:2], np.int64)}
            )
            lm_ms = timing(lt)
            f["Global"] = result
            f["LM"] = local[0, 2:-2].reshape(h // 48, w // 48, 768)
            np.testing.assert_allclose(unit(local.mean(1)), result, atol=1e-5)
        log = dict(vision_ms=vtime, lm_ms=lm_ms, end_ms=timing(t))
        pool = f["L16"].reshape(h // 48, 3, w // 48, 3, 768).mean((1, 3))
        u = pool * self.scale
        check = u / np.sqrt((u * u).mean(-1, keepdims=True) + self.eps) @ self.v / self.div
        errors = [
            np.max(np.abs(((x - 0.5) * 2 @ self.w) - z[0])),
            np.max(np.abs(z[0] + self.abspos - z[1])),
            np.max(np.abs(pool - f["Pool"])),
            np.max(np.abs(check - f["Slots"])),
        ]
        if np.any(np.array(errors) > [0.0001, 0.0001, 0.003, 0.0001]):
            raise ValueError(errors)
        log["max_errors"] = errors
        return dict(f, xy=xy), log


class Dino:
    def __init__(self, size, threads):
        file = TMP / "dinov2-int8.onnx"
        check_file(file, DINO_SHA)
        self.s = session(str(file), threads)
        self.size = size
        self.init_hash = DINO_SHA

    def run(self, bgr):
        t = perf_counter()
        w, h = self.size
        rgb, xy = canvas(bgr, self.size)
        # Identical field of view, padding and token count. 14x14 instead of 16x16.
        rgb = cv.resize(rgb, (w * 7 // 8, h * 7 // 8), interpolation=cv.INTER_CUBIC)
        x = (rgb.astype(np.float32) / 255 - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        tic = perf_counter()
        z = self.s.run(None, {"pixel_values": np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0]
        return dict(DINO=z[0, 1:].reshape(h // 16, w // 16, 384), xy=xy), dict(vision_ms=timing(tic), end_ms=timing(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["real", "syn", "dino", "dinosyn", "rand", "rand2", "rand3", "randreal"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--extra", action="store_true")
    a = ap.parse_args()
    arm = a.arm
    t = perf_counter()
    real = arm in ("real", "dino", "randreal")
    size = SIZES["real" if real else "syn"]
    seed = {"rand": 71, "rand2": 72, "rand3": 73, "randreal": 71}.get(arm)
    verify_log = verify(ASSETS)
    if arm.startswith("dino"):
        e = Dino(size, a.threads)
    else:
        e = Vision(size, a.threads, seed, arm == "real")
    log = dict(
        arm=arm,
        seed=seed,
        weights=verify_log,
        graph_hashes=GRAPH,
        control_sha=e.init_hash,
        versions=[platform.python_version(), np.__version__, cv.__version__, onnx.__version__, ort.__version__],
        size=size,
        threads=a.threads,
        provider=e.s.get_providers(),
        init_ms=timing(t),
        rows={},
    )
    if arm == "real":
        dump(arm, "words", "menu", e.menu())
        log["words"] = WORDS
        log["scale_eps_div"] = [float(v.item()) for v in (e.scale, e.eps, e.div)]
    if real:
        keys = EXTRA if a.extra else KEYS
        if arm == "randreal":
            keys = ["A2-385", "A2-437", "A2-490", "A2-545", "A2-605", "R-0", "R-477", "R-523", "R-0x"]
    else:
        from scenes_probe import N

        keys = [f"S{k}" for k in range(N)]
    dst = arm + ("-extra" if a.extra else "") + ".json"
    for key in keys:
        bgr = image(key)
        f, stats = e.run(bgr)
        stats.update(sha256=digest(bgr), peak_mib=round(psutil.Process().memory_info().peak_wset / 2**20, 1))
        log["rows"][key] = stats
        if "shapes" not in log:
            log["shapes"] = {k: v.shape for k, v in f.items()}
        for name, z in f.items():
            dump(arm, key, name, z)
        print(arm, key, stats, flush=True)
        save(dst, log)
        del f


if __name__ == "__main__":
    main()
