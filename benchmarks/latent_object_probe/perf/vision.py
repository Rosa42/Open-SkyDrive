"""Offline CPU timings. Use --task native for the unchanged desktop vision graph."""

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks/arena_edge/layers"))
sys.path.insert(0, str(ROOT / "benchmarks/sonic_spatial/load"))

import cv2 as cv  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import psutil  # noqa: E402
from early import BASE, VISION, prefix, small_grid, verify  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from run import gpu_sampler  # noqa: E402

cv.setNumThreads(1)
TEMP = Path(os.getenv("TEMP", "."))
ASSETS = Path(os.getenv("SONIC_PRO_LAB", TEMP / "sky-sonic-pro-probe"))
DATA = Path(os.getenv("LATENT_FRAMES", TEMP / "sky-arena-study-1229/train"))
GRAPH = ASSETS / BASE / VISION
SIZE = (192, 144)
NATIVE = (960, 672)
DEPTHS = (0, 1, 4, 8, 16)
THREADS = 6
PROC = psutil.Process()


def metadata():
    return dict(
        verified=verify(ASSETS),
        cpu=platform.processor(),
        threads=THREADS,
        logical_cpu=psutil.cpu_count(),
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            opencv=cv.__version__,
            onnx=onnx.__version__,
            ort=ort.__version__,
            psutil=psutil.__version__,
            pillow=Image.__version__,
        ),
        clock="perf_counter",
        provider="CPUExecutionProvider",
    )


def save(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")


def image(task, i):
    data = (DATA / task / f"{i:05d}.jpg").read_bytes()
    im = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    if im is None or im.shape != (800, 1280, 3):
        raise ValueError(f"Unexpected frame {task} {i}")
    return im


def session(source, threads=THREADS):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    runner = ort.InferenceSession(source, opts, providers=["CPUExecutionProvider"])
    runner.disable_fallback()
    return runner


def tap(depth):
    return (f"/layers.{depth - 1}" if depth else "/patch_embedder") + "/Add_1_output_0"


def expose(source, depths):
    model = onnx.load_from_string(source)
    g = model.graph
    names = {item.name for item in g.output}
    for depth in depths:
        if tap(depth) not in names:
            g.output.append(onnx.helper.make_tensor_value_info(tap(depth), onnx.TensorProto.FLOAT, [1, None, 768]))
    onnx.checker.check_model(model)
    return model.SerializeToString()


def pixels(bgr, size):
    src = Image.fromarray(cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
    im = ImageOps.contain(src, size, Image.Resampling.BICUBIC)
    w, h = size
    canvas = Image.new("RGB", size, (128, 128, 128))
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    patches = np.asarray(canvas).reshape(h // 16, 16, w // 16, 16, 3).transpose(0, 2, 1, 3, 4)
    return patches.reshape(1, -1, 768).astype(np.float32) * np.float32(1 / 255)


def summarize(measurements):
    if not measurements:
        return {"n": 0}
    return dict(n=len(measurements), p50_p95_p99=np.percentile(measurements, [50, 95, 99]).round(6).tolist())


def ms(t):
    return round((perf_counter() - t) * 1000, 6)


def cpu_time():
    cpu = PROC.cpu_times()
    return cpu.user + cpu.system


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def match(x, query):
    return (x @ query.T).argmax(axis=0)


def timing(im, size, source, iterations, gpu, *, bench_match=False):
    t = perf_counter()
    model = session(source)
    load_ms = ms(t)
    t = perf_counter()
    data = pixels(im, size)
    cold = model.run(None, {"pixel_values": data})
    cold_ms = ms(t)
    if not all(np.isfinite(arr).all() for arr in cold):
        raise ValueError("non-finite output")
    outputs = [o.name for o in model.get_outputs()]
    rows = []
    samples = []
    cpu = cpu_time()
    start = perf_counter()
    for _ in range(iterations):
        t = perf_counter()
        x = pixels(im, size)
        t1 = perf_counter()
        result = model.run(None, {"pixel_values": x})
        t2 = perf_counter()
        rows.append([round(v * 1000, 6) for v in (t1 - t, t2 - t1, t2 - t)])
        samples.append(gpu())
        del result
    cores = (cpu_time() - cpu) / (perf_counter() - start)
    mem = PROC.memory_info()
    valid = [a for a in samples if a is not None]
    report = dict(
        size=size,
        init_session_ms=load_ms,
        cold_ms=cold_ms,
        avg_cores=round(cores, 4),
        rss_mib=round(mem.rss / 2**20, 2),
        process_peak_mib=round(mem.peak_wset / 2**20, 2),
        output_shapes=[list(a.shape) for a in cold],
        raw_pre_run_total_ms=rows,
        gpu_after_frame=valid,
        **{k: summarize([row[i] for row in rows]) for i, k in enumerate(("prep", "run", "total"))},
    )
    if bench_match:
        x = cold[outputs.index(tap(8))][0]
        bank = unit(x)
        # Fixed source-frame anchors from A2-230. This measures arithmetic, not discovery.
        xy = np.asarray(
            [(1022, 496), (209, 551), (812, 623), (413, 330), (213, 142), (414, 141), (1080, 139), (1192, 139)]
        )
        scale = min(size[0] / im.shape[1], size[1] / im.shape[0])
        offset = (np.asarray(size) - np.asarray(im.shape[1::-1]) * scale) // 2
        ij = ((xy * scale + offset) // 16).astype(int)
        ids = ij[:, 0] + ij[:, 1] * (size[0] // 16)
        report["query_patch_ids"] = ids.tolist()
        report["norm_bytes"] = bank.nbytes
        report["matching"] = {}
        q = bank[ids]
        np.testing.assert_array_equal(match(bank, q), ids)
        for name, func in (
            ("normalize", lambda: unit(x)),
            ("one", lambda: match(bank, q[:1])),
            ("eight_loop", lambda: [match(bank, v[None]) for v in q]),
            ("eight", lambda: match(bank, q)),
            ("normalize_eight", lambda: match(unit(x), q)),
        ):
            func()
            times = []
            for _ in range(200):
                t = perf_counter()
                func()
                times.append(ms(t))
            report["matching"][name] = summarize(times)
    return report, dict(zip(outputs, cold, strict=True))


def profile(task, short):
    report = metadata()
    gpu = gpu_sampler()
    im = image("A2", 230)
    report.update(frame="A2-230", bgr_sha256=hashlib.sha256(im).hexdigest(), methods={})
    methods = report["methods"]
    if task == "native":
        methods["release"], _ = timing(im, NATIVE, str(GRAPH), 1 if short else 6, gpu)
        return report
    size = SIZE
    n = 2 if short else 16
    base = small_grid(GRAPH, *size)
    methods["slots"], slots = timing(im, size, base, n, gpu)
    methods["shared"], refs = timing(im, size, expose(base, DEPTHS), n, gpu, bench_match=True)
    methods["shared"]["slot_max_abs"] = float(np.abs(slots["visual_slots"] - refs["visual_slots"]).max())
    np.testing.assert_allclose(slots["visual_slots"], refs["visual_slots"], atol=5e-4, rtol=5e-4)
    for d in DEPTHS:
        info, output = timing(im, size, prefix(base, d, size), n, gpu)
        methods[f"L{d}"] = info
        info["shared_max_abs"] = float(np.abs(refs[tap(d)] - output[tap(d)]).max())
        np.testing.assert_allclose(refs[tap(d)], output[tap(d)], atol=5e-4, rtol=5e-4)
        print(f"L{d}", info["total"], flush=True)
    roi = im[514:586, 167:248]
    report["manual_crop_xyxy"] = [167, 514, 248, 586]
    tiny = (96, 96)
    graph = small_grid(GRAPH, *tiny)
    methods["crop_L8"], _ = timing(roi, tiny, prefix(graph, 8, tiny), n, gpu)
    methods["crop_slots"], _ = timing(roi, tiny, graph, n, gpu)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=("native", "local"), default="local")
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    save(args.output, profile(args.task, args.short))
