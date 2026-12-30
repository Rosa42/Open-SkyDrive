"""Truncated graphs on a fixed frame, each measured in its own process. Wall clock in ms."""

import argparse
import subprocess
import json
import sys

from lab import ASSETS, HERE, OUT, TMP, np, canvas, image, pixels, digest, session, timing, perf_counter, save
import psutil
from encoder import BASE, small_grid, verify
from extract import expose, TAPS, onnx

sys.path.insert(0, str(HERE.parent / "arena_edge/layers"))
from early import prefix, VISION  # noqa: E402

SIZE = (192, 144)
THREADS = 6
N = 16


def run(depth):
    frame = image("A2-230")
    feed = {"pixel_values": pixels(canvas(frame, SIZE)[0])}
    base = small_grid(ASSETS / BASE / VISION, *SIZE)
    if depth < 0:
        model = session(expose(onnx.load_from_string(base), TAPS), THREADS)
        responses = model.run(None, feed)[2:-1]
        assert len(responses) == 17
        for i, z in enumerate(responses):
            np.save(TMP / f"depth-ref-{i}.npy", z, allow_pickle=False)
        return
    source = prefix(base, depth, SIZE)
    del base
    count = len(source)
    proc = psutil.Process()
    model = session(source, THREADS)
    del source
    cold = model.run(None, feed)[0]
    orig = np.load(TMP / f"depth-ref-{depth}.npy", allow_pickle=False)
    np.testing.assert_allclose(cold, orig, rtol=1e-5, atol=1e-4)
    raw = []
    for _ in range(N):
        t = perf_counter()
        model.run(None, feed)
        raw.append(timing(t))
    m = proc.memory_info()
    return dict(
        graph_bytes=count,
        bgr_sha256=digest(frame),
        output_bytes=cold.nbytes,
        max_error=np.abs(cold - orig).max(),
        peak_mib=m.peak_wset / 2**20,
        rss_mib=m.rss / 2**20,
        run_ms=raw,
        p50_p95_p99=np.percentile(raw, [50, 95, 99]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--one", type=int, choices=range(-1, 17))
    arg = parser.parse_args().one
    if arg is not None:
        row = run(arg)
        if row:
            print(json.dumps(row, default=lambda v: v.tolist(), allow_nan=False))
    else:
        TMP.mkdir(exist_ok=True, parents=True)
        OUT.mkdir(exist_ok=True, parents=True)
        order = np.random.default_rng(181).permutation(17).tolist()
        report = dict(
            size=SIZE, threads=THREADS, order=order, provider="CPUExecutionProvider", verified=verify(ASSETS), rows={}
        )
        for i in [-1, *order]:
            raw = subprocess.check_output([sys.executable, "-B", __file__, "--one", str(i)])
            if i >= 0:
                report["rows"][str(i)] = json.loads(raw)
                print(i, report["rows"][str(i)]["p50_p95_p99"], flush=True)
                save("depth.json", report)
