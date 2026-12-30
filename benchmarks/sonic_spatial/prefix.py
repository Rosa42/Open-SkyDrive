"""Isolated CPU prefix costs, one fresh interpreter per depth."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import psutil

from tower import DEPTHS, TAPS, V, ROOT, BASE, session, elapsed, preprocess, verify, small_grid
from capture_maps import SIZES, RESULTS, read, load, save, quant


def cut(source, depth):
    model = onnx.load_from_string(source)
    g = model.graph
    target = TAPS["P" if not depth else "L" + str(depth)]
    live = {target}
    nodes = []
    for n in reversed(g.node):
        if live.intersection(n.output):
            nodes.append(n)
            live.update(n.input)
    if sum(n.op_type == "Softmax" for n in nodes) != depth:
        raise ValueError(target)
    tensors = [v for v in g.initializer if v.name in live]
    del g.output[:], g.initializer[:], g.node[:]
    g.node.extend(reversed(nodes))
    g.initializer.extend(tensors)
    g.output.append(onnx.helper.make_tensor_value_info(target, onnx.TensorProto.FLOAT, [1, None, 768]))
    onnx.checker.check_model(model)
    return model.SerializeToString()


def measure(depth):
    proc = psutil.Process()
    size = SIZES["main"]
    key = "A2-230"
    pixels, _ = preprocess(read(key), size)
    name = "L" + str(depth) if depth else "P"
    ref = load(key)[0][name]
    start = perf_counter()
    graph = cut(small_grid(ROOT / BASE / V, *size), depth)
    build = elapsed(start)
    t = perf_counter()
    runner = session(graph, 6)
    init = elapsed(t)
    graph_size = len(graph)
    del graph

    def step():
        start = perf_counter()
        y = runner.run(None, {"pixel_values": pixels})[0]
        return elapsed(start), y

    cold, y = step()
    err = float(np.max(np.abs(y.reshape(ref.shape) - ref)))
    np.testing.assert_allclose(y.reshape(ref.shape), ref, atol=5e-4, rtol=5e-4)
    a = proc.cpu_times()
    start = perf_counter()
    raw = [step()[0] for _ in range(12)]
    wall = elapsed(start)
    b = proc.cpu_times()
    info = proc.memory_info()
    return dict(
        depth=depth,
        build_ms=build,
        init_ms=init,
        cold_ms=cold,
        graph_bytes=graph_size,
        raw=raw,
        **quant(raw),
        avg_cores=1000 * (b.user + b.system - a.user - a.system) / wall,
        peak_mib=info.peak_wset / 2**20,
        post_mib=info.rss / 2**20,
        check_error=err,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(int(sys.argv[1]))))
    else:
        out = {"verified": verify(ROOT), "size": SIZES["main"], "threads": 6, "depths": []}
        for depth in DEPTHS:
            raw = subprocess.check_output([sys.executable, "-B", str(Path(__file__)), str(depth)], env=os.environ)
            row = json.loads(raw)
            print(depth, row["p50_p95_p99"], flush=True)
            out["depths"].append(row)
            save(RESULTS / "prefix.json", out)
