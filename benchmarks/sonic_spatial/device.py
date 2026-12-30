"""End-to-end per-device measurement, including readback, proposals, relations, ROI and state."""

import argparse
from collections import Counter
import json
from time import perf_counter
from pathlib import Path

import numpy as np
import psutil
import onnxruntime as ort
from capture_maps import RESULTS, CACHE, SIZES, read, load, quant, save
import tower
from stream import Stream
from load.run import gpu_sampler


def providers(graph, threads, ep, trace):
    if ep not in ort.get_available_providers():
        raise RuntimeError("Requested EP not installed: " + ep)
    opts = ort.SessionOptions()
    opts.enable_profiling = trace
    opts.profile_file_prefix = str(CACHE / "nodes")
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if ep == "DmlExecutionProvider":
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    engines = [ep] if ep == "CPUExecutionProvider" else [ep, "CPUExecutionProvider"]
    result = ort.InferenceSession(graph, opts, providers=engines)
    result.disable_fallback()
    if result.get_providers()[0] != ep:
        raise RuntimeError("EP fallback during load")
    return result


def summary(sess):
    trace = Path(sess.end_profiling())
    events = json.loads(trace.read_text(encoding="utf8"))
    counts = Counter()
    for item in events:
        a = item.get("args", {})
        if "provider" in a:
            counts[a["provider"] + "." + a["op_name"]] += 1
    return dict(counts=counts, providers=sess.get_providers())


def run(mode, device, n, tag):
    ep = {"cpu": "CPU", "dml": "Dml", "cuda": "CUDA"}[device] + "ExecutionProvider"
    gpu = gpu_sampler()
    proc = psutil.Process()
    info = dict(ort=ort.__version__, mode=mode, ep=ep, before=gpu(), samples=[])
    tower.session = lambda graph, threads: providers(graph, threads, ep, True)
    model = tower.Tower(SIZES[mode])
    info.update(load_ms=model.load_ms, verified=model.verified, verify_ms=model.verify_ms, loaded=gpu())
    cold, tr, ms = model.forward(read("A2-230"))
    info.update(first_profiled_ms=ms, first_gpu=gpu(), vision=summary(model.vision), language=summary(model.language))
    ref, _ = load("A2-230", mode)
    info["comparison"] = {}
    for k in ref:
        a, b = ref[k], cold[k]
        if not np.isfinite(b).all():
            raise ValueError(k + " contains non-finite outputs")
        cos = (tower.unit(a) * tower.unit(b)).sum(-1)
        info["comparison"][k] = dict(
            cos_min=float(cos.min()), cos_mean=float(cos.mean()), max_abs=float(np.abs(a - b).max())
        )
    del ref, cold
    print(device, mode, info["comparison"]["LM"], info["first_gpu"], flush=True)
    menu = json.loads((tower.HERE / "evaluation/menu.json").read_text())
    z = model.text(menu.values())
    frames = [read(k) for k in ["A2-230", "E3-230", "A2-590", "E3-810", "level"]]
    net_times = []

    def timed(frame):
        vec, xy, stats = tower.Tower.forward(model, frame)
        net_times.append(stats)
        return vec, xy, stats

    model.forward = timed
    for i in range(n + 1):
        image = frames[i % len(frames)]
        monitor = Stream(tower=model, menu=(list(menu), z))
        a = proc.cpu_times()
        start = perf_counter()
        packet = monitor.feed(image, i, i * 16, key=True)
        duration = tower.elapsed(start)
        b = proc.cpu_times()
        if packet["vision_passes"] != 1:
            raise RuntimeError("expected a single pass")
        info["samples"].append(
            dict(
                ms=duration,
                model_ms=net_times[-1],
                gpu=gpu(),
                rss=round(proc.memory_info().rss / 2**20, 1),
                cpu_ms=round((b.user + b.system - a.user - a.system) * 1000, 3),
                count=len(packet["objects"]),
                predictions=[o["candidate"]["top"] for o in packet["objects"]],
            )
        )
    rows = info["samples"][1:]
    info.update(
        peak_mib=proc.memory_info().peak_wset / 2**20,
        cores=sum(x["cpu_ms"] for x in rows) / sum(x["ms"] for x in rows),
        warm_ms=quant([x["ms"] for x in rows]),
        stages_ms={k: quant([x["model_ms"][k] for x in rows]) for k in ms},
    )
    print(info["warm_ms"], info["stages_ms"], flush=True)
    save(RESULTS / f"{device}_{mode}{tag}.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=list(SIZES))
    p.add_argument("device", choices=["cpu", "dml", "cuda"])
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    run(args.mode, args.device, args.n, args.tag)
