"""Compare the same replay alone and with an explicit local Qwen + Pro text load."""

import argparse
import hashlib
import json
import lzma
import threading
from pathlib import Path
from time import perf_counter

from vision import (
    ASSETS,
    BASE,
    GRAPH,
    PROC,
    ROOT,
    SIZE,
    cpu_time,
    cv,
    gpu_sampler,
    image,
    match,
    metadata,
    ms,
    np,
    pixels,
    prefix,
    psutil,
    save,
    session,
    small_grid,
    summarize,
    unit,
)
from encoder import check_file
from run import qwen, snapshot

PRO = ROOT / ".scratch/latent-object-probe/perf/onnx"
HASHES = {
    "backbone_wasm_q4.onnx": "90c8f58aa43e9eff3d734b6231ad1c429b860fbaecf799a19c226cc2652d9c07",
    "heads.onnx": "27c6fe4f0043b3b38b65f6904cbc5e31b66c82f7e52d28a97e9a5e32591c8156",
    "tokenizer.json": "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
    "heads.safetensors": "f6e75f3dc1dd20578f85d93fdf71531235b1df73f0f1f9fd396fd84d132ebc94",
}
MENU = ("继续观察", "重新定位", "目标跟踪", "证据不足")


def sonic(pro):
    from tokenizers import Tokenizer
    from safetensors import safe_open

    for name in ("backbone_wasm_q4.onnx", "heads.onnx"):
        check_file(pro / name, HASHES[name])
    weights = ASSETS / "heads.safetensors"
    check_file(weights, HASHES[weights.name])
    with safe_open(str(weights), framework="numpy") as f:
        prototypes = unit(f.get_tensor("meta.train_protos").astype(np.float32))
        meta = json.loads(f.metadata()["meta"])
    with lzma.open(ASSETS / BASE / "tokenizer.json.xz") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != HASHES["tokenizer.json"]:
        raise ValueError("Pro tokenizer digest mismatch")
    tokenizer = Tokenizer.from_str(data.decode("utf8"))
    del data
    bb = session(str(pro / "backbone_wasm_q4.onnx"), 2)
    heads = session(str(pro / "heads.onnx"), 2)

    def encode(text):
        ids = np.array([tokenizer.encode(text).ids], np.int64)
        if ids[0, 0] != 2 or ids[0, -1] != 1:
            raise ValueError("unexpected BOS/EOS")
        return unit(bb.run(["embedding"], {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0])

    def predict(z, labels):
        predicted, route, sims = heads.run(["z_pred", "route", "sims"], {"zx": z, "z_menu": labels})
        if not np.isfinite(predicted).all() or not np.isfinite(sims).all():
            raise ValueError("invalid Pro output")
        return unit(predicted), int(route.item()), sims

    # Diagnostic inputs exercise routing, outside live co-load. These are artificial menus.
    menu = np.concatenate([encode(item) for item in MENU], axis=0)
    checks = []
    for vector in prototypes:
        _, route, sims = predict(menu[:1], vector[None])
        checks.append(dict(route=route, max_similarity=round(float(sims.max()), 6)))
    _, route, sims = predict(menu[:1], menu)
    info = dict(
        hashes=HASHES,
        threads=2,
        menu=MENU,
        metadata=meta,
        prototype_checks=checks,
        menu_route=route,
        sims=sims.tolist(),
        safetensors_sims=(prototypes @ unit(menu.mean(0))).tolist(),
    )

    def infer(i):
        begin = perf_counter()
        z = encode(f"第{i}帧，一处候选目标向右移动，另一个物体被遮挡。")
        backbone_ms = ms(begin)
        begin = perf_counter()
        pred, route, _ = predict(z, menu)
        scores = (pred @ menu.T)[0] / np.float32(0.06325)
        prob = np.exp(scores - scores.max())
        prob /= prob.sum()
        return dict(choice=int(prob.argmax()), route=route, backbone_ms=backbone_ms, head_and_score_ms=ms(begin))

    return infer, info


def measure(out, model, work, server, n):
    # Create queries before timing. All trials use exactly the same frame indices.
    prev = image("E3", 230)
    query = unit(model.run(None, {"pixel_values": pixels(prev, SIZE)})[0][0][[21, 24, 37, 42, 54, 65, 76, 82]])
    gpu = gpu_sampler()
    samples = []
    barrier = threading.Barrier(len(work) + 1)
    stop = threading.Event()
    failures = []
    traces = {name: [] for name in work}

    def run(name, step):
        barrier.wait()
        try:
            while not stop.is_set():
                begin = ms(origin)
                value = step(len(traces[name]) + 1)
                traces[name].append([begin, ms(origin), value])
        except Exception as exc:
            failures.append([name, type(exc).__name__])
            stop.set()

    threads = [threading.Thread(target=run, args=(name, fn)) for name, fn in work.items()]
    for t in threads:
        t.start()
    cpu = cpu_time()
    first = snapshot(server) if server else None
    digest = hashlib.sha256(prev)
    rows = []
    origin = perf_counter()
    barrier.wait()
    try:
        for i in range(231, 231 + n):
            im = image("E3", i)
            digest.update(im)
            t = perf_counter()
            mask = cv.inRange(cv.absdiff(prev, im), (0, 0, 0), (20, 20, 20))
            changed = mask.size - cv.countNonZero(mask)
            diff_ms = ms(t)
            t = perf_counter()
            z = model.run(None, {"pixel_values": pixels(im, SIZE)})[0][0]
            idx = match(unit(z), query)
            cost = ms(t)
            rows.append([i, diff_ms, cost, idx.tolist(), changed])
            samples.append(
                [
                    ms(origin),
                    gpu(),
                    round(psutil.virtual_memory().available / 2**20, 1),
                    snapshot(PROC),
                    snapshot(server) if server else None,
                ]
            )
            prev = im
    finally:
        span = ms(origin)
        cpu_cores = 1000 * (cpu_time() - cpu) / span
        last = snapshot(server) if server else None
        stop.set()
        for t in threads:
            t.join()
    if failures or any(len(trace) < 1 for trace in traces.values()):
        raise RuntimeError(f"Invalid co-load {failures}")
    util = [a[1] for a in samples if a[1] is not None]
    out.update(
        frame_bgr_sha256=digest.hexdigest(),
        span_ms=span,
        traces=traces,
        raw_i_diff_vision_top_changed=rows,
        raw_t_gpu_free_worker_server=samples,
        diff=summarize([r[1] for r in rows]),
        vision=summarize([r[2] for r in rows]),
        avg_process_cores=round(cpu_cores, 4),
        avg_server_cores=round(1000 * (last[0] - first[0]) / span, 4) if first and last else None,
        peak_worker_mib=max(a[3][2] for a in samples),
        max_sampled_server_rss_mib=max(a[4][1] for a in samples if a[4]) if server else None,
        min_available_mib=min(a[2] for a in samples),
        avg_gpu_pct=round(float(np.mean([a[0] for a in util])), 3) if util else None,
        max_gpu_mib=max(a[1] for a in util) if util else None,
    )
    for name, trace in traces.items():
        out[name] = dict(
            overlap_pct=round(100 * sum(max(0, min(end, span) - start) for start, end, _ in trace) / span, 3),
            duration_ms=summarize([e - b for b, e, _ in trace]),
        )
    if "pro" in traces:
        for key in ["backbone_ms", "head_and_score_ms"]:
            out["pro"][key] = summarize([v[key] for _, _, v in traces["pro"]])
    return out


def benchmark(active, pro, n):
    out = metadata()
    out.update(active=active, size=SIZE, depth=8)
    model = session(prefix(small_grid(GRAPH, *SIZE), 8, SIZE))
    work = {}
    server = None
    if active:
        # An incomplete pack should fail before any inference request is sent.
        for path in (pro / "backbone_wasm_q4.onnx", pro / "heads.onnx", ASSETS / "heads.safetensors"):
            if not path.is_file():
                raise FileNotFoundError(path)
        # Reuse the project helper's process, executable, argv, and model alias checks.
        work["qwen"], _, server = qwen()
        out["qwen_warm_tokens"] = work["qwen"](0)
        work["pro"], out["pro_config"] = sonic(pro)
        out["pro_warm"] = work["pro"](0)
    return measure(out, model, work, server, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--active", action="store_true", help="Run both Qwen on verified project loopback and offline Pro ONNX"
    )
    p.add_argument("--pro", type=Path, default=PRO)
    p.add_argument("--frames", type=int, default=48, choices=range(1, 201))
    args = p.parse_args()
    report = benchmark(args.active, args.pro, args.frames)
    save(args.output, report)
    print(report["diff"], report["vision"], flush=True)
