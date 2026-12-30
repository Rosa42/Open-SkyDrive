"""Offline CPU taps on a modified, truncated WorldSeek desktop ONNX graph."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import cv2 as cv  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import psutil  # noqa: E402

from stimuli import CASES, DEV, HERE, SIZE, TEST, annotations, predictive, real_view, triple  # noqa: E402

sys.path.insert(0, str(HERE.parents[1] / "arena_edge/layers"))
from early import BASE, GRAPH, VISION, patches, prefix, session, small_grid, verify  # noqa: E402

cv.setNumThreads(1)
TAPS = (1, 4, 8)
PRED_SPLITS = {"train": range(2000, 2048), "validation": range(3000, 3012), "test": range(4000, 4024)}
# First and last separated views, with one observation before the merge for velocity.
A1_BRIDGES = [(282, 286, 292), (344, 348, 353), (405, 409, 414)]
INTERVALS = {"A1": [(282, 296), (344, 358), (405, 419)], "E3": [(225, 265), (325, 365)]}


def key(im):
    return hashlib.sha256(cv.resize(im, SIZE, interpolation=cv.INTER_AREA).tobytes()).hexdigest()


def features(folder, image):
    return np.load(folder / (key(image) + ".npy"), allow_pickle=False)


def input_images(frames):
    fixtures = annotations()
    for game in ("A1", "E3"):
        rows = json.loads((frames / game / "frames.json").read_text(encoding="utf8"))
        for row in fixtures[game]:
            (f, _), _ = real_view(frames, game, int(Path(row["file"]).stem), rows, row)
            yield f.image
        for start, stop in INTERVALS[game]:
            for i in range(start, stop + 1):
                (f, _), _ = real_view(frames, game, i, rows)
                yield f.image
    for seed in (*DEV, *TEST):
        for case in CASES:
            for f, _ in triple(seed, case):
                yield f.image
    for split, seeds in PRED_SPLITS.items():
        for seed in seeds:
            for fault in ("none", "new", "miss") if split == "test" else ("none",):
                yield from predictive(seed, fault=fault)[0]


def multi_graph(assets):
    source = small_grid(assets / BASE / VISION, *SIZE)
    graph = prefix(source, max(TAPS), SIZE)
    del source
    model = onnx.load_from_string(graph)
    del model.graph.output[:]
    for depth in TAPS:
        name = f"/layers.{depth - 1}/Add_1_output_0"
        if not any(name in n.output for n in model.graph.node):
            raise ValueError(name)
        model.graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, SIZE[0] * SIZE[1] // 256, 768])
        )
    onnx.checker.check_model(model)
    return model.SerializeToString()


def main(assets, frames, folder):
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "verified": verify(assets),
        "vision_sha": GRAPH[VISION],
        "size": SIZE,
        "layers": TAPS,
        "python": sys.version,
        "ort": ort.__version__,
        "numpy": np.__version__,
        "cv2": cv.__version__,
        "onnx": onnx.__version__,
        "threads": 2,
    }
    graph = multi_graph(assets)
    report["graph_sha"] = hashlib.sha256(graph).hexdigest()
    runner = session(graph)
    del graph
    seen, timings, count = set(), [], 0
    for image in input_images(frames):
        count += 1
        digest = key(image)
        if digest in seen:
            continue
        seen.add(digest)
        start = perf_counter()
        pixels = patches(cv.resize(image, SIZE, interpolation=cv.INTER_AREA)) * np.float32(0.5)
        taps = runner.run(None, {"pixel_values": pixels[None]})
        z = np.stack(taps).reshape(len(TAPS), SIZE[1] // 16, SIZE[0] // 16, 768)
        timings.append(1000 * (perf_counter() - start))
        if not np.isfinite(z).all():
            raise ArithmeticError(digest)
        np.save(folder / (digest + ".npy"), z)
        if len(seen) % 50 == 0:
            print("encoded", len(seen), "median ms", np.median(timings), flush=True)
    proc = psutil.Process()
    m = proc.memory_info()
    ordered = sorted(seen)
    report.update(
        unique_images=len(seen),
        references=count,
        image_set_sha=hashlib.sha256("".join(ordered).encode()).hexdigest(),
        peak_build_included_mib=getattr(m, "peak_wset", m.rss) / 2**20,
        post_mib=m.rss / 2**20,
        p50_p95_p99_ms=np.percentile(timings, [50, 95, 99]).tolist(),
    )
    (folder / "run.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


def cli(desc):
    parser = argparse.ArgumentParser(description=desc)
    base = Path(os.environ.get("TEMP", "."))
    parser.add_argument("--frames", type=Path, default=base / "sky-arena-study-1229/train")
    parser.add_argument("--assets", type=Path, default=base / "sky-sonic-pro-probe")
    parser.add_argument("--cache", type=Path, default=Path(".scratch/latent-object-probe/motion/features"))
    parser.add_argument("--out", type=Path, default=HERE)
    return parser.parse_args()


if __name__ == "__main__":
    args = cli(__doc__)
    main(args.assets, args.frames, args.cache)
