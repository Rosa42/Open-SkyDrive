"""Time a direct child process under optional local inference workloads (Windows).

No model download, microphone, action dispatch or service management.
"""

import argparse
import ctypes as ct
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import threading
from pathlib import Path
from time import perf_counter as now

ROOT = Path(__file__).resolve().parents[3]
TEMP = Path(os.environ["TEMP"])
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "benchmarks/sonic_temporal")]
sys.path.append(str(TEMP / "sky-sonic-lab/pydeps"))

import psutil  # noqa: E402


def qwen():
    import local_llama as ll

    # Do not request anything until the process owning the socket has been checked.
    found = [
        c.pid for c in psutil.net_connections(kind="tcp4") if c.status == "LISTEN" and c.laddr == (ll.HOST, ll.PORT)
    ]
    if len(found) != 1 or not found[0]:
        raise RuntimeError("No unique project Qwen listener")
    server = psutil.Process(found[0])
    args = server.cmdline()
    if not ll.EXE.samefile(server.exe()) or str(ll.MODEL) not in args or ll.ALIAS not in args:
        raise RuntimeError("Unexpected Qwen listener")
    models = ll.request("/v1/models", timeout=90)
    if not any(m["id"] == ll.ALIAS for m in models["data"]):
        raise RuntimeError("Model alias mismatch")

    def step(i):
        if not server.is_running():
            raise RuntimeError("Qwen exited")
        payload = {
            "model": ll.ALIAS,
            "temperature": 0,
            "max_tokens": 96,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": f"第{i}轮。对象1向右移动，对象2暂时不可见。用中文列出四步观察计划并逐步说明理由。仅输出文字。",
                }
            ],
        }
        response = ll.request("/v1/chat/completions", payload, timeout=90)
        if not response["choices"][0]["message"]["content"].strip():
            raise RuntimeError("Empty generation")
        return int(response["usage"]["completion_tokens"])

    return step, 0, server


def voice():
    import numpy as np
    import pill_voice

    engine = pill_voice.recognizer()
    stream = engine.create_stream()
    rng = np.random.default_rng(20261229)

    def step(_):
        stream.accept_waveform(16000, rng.normal(0, 0.002, 1600).astype(np.float32))
        decodes = 0
        while engine.is_ready(stream):
            engine.decode_stream(stream)
            decodes += 1
        engine.get_result(stream)
        if engine.is_endpoint(stream):
            engine.reset(stream)
        return decodes

    return step, 0.1, None


def sonic():
    """WorldSeek text ONNX and real Pro prototype gate. No expert inference."""
    import numpy as np
    from safetensors import safe_open
    import encoder

    lab = TEMP / "sky-sonic-pro-probe"
    base = lab / encoder.BASE
    encoder.verify(lab)
    heads = lab / "heads.safetensors"
    encoder.check_file(heads, "f6e75f3dc1dd20578f85d93fdf71531235b1df73f0f1f9fd396fd84d132ebc94")
    with safe_open(str(heads), framework="numpy") as f:
        prototypes = f.get_tensor("meta.train_protos").astype(np.float32)
        threshold = json.loads(f.metadata()["meta"])["gate_thr"]
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
    spec = importlib.util.spec_from_file_location("worldseek_reference", base / "embed.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    session = ref.session(base / ref.TEXT, "cpu", threads=2)

    def encode(text):
        x, mask, _, _ = ref.prepare(base, text)
        z = session.run(["embedding"], {"inputs_embeds": x, "attention_mask": mask})[0][0]
        return z / np.linalg.norm(z)

    menu = np.stack([encode(t) for t in ("继续观察", "重新定位", "目标跟踪", "证据不足")])
    center = menu.mean(axis=0)
    gate = float(np.max(prototypes @ (center / np.linalg.norm(center))))
    if not gate < threshold:
        raise RuntimeError("Expert route required, unsupported")

    def step(i):
        z = encode(f"第{i}帧，一处候选目标向右移动，另一个物体被遮挡。")
        scores = menu @ z
        if not np.all(np.isfinite(scores)):
            raise RuntimeError("Invalid scores")
        return int(scores.argmax())

    return step, 0, None


def gpu_sampler():
    """Poll NVML directly to avoid a CLI subprocess per sample."""
    try:
        lib = ct.CDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvml.dll"))
        handle = ct.c_void_p()
        if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle)):
            return lambda: None
    except (OSError, AttributeError, KeyError):
        return lambda: None

    def sample():
        usage = (ct.c_uint * 2)()
        memory = (ct.c_ulonglong * 3)()
        if lib.nvmlDeviceGetUtilizationRates(handle, usage) or lib.nvmlDeviceGetMemoryInfo(handle, memory):
            return None
        return [usage[0], round(memory[2] / 2**20, 1)]

    return sample


def snapshot(proc):
    try:
        cpu, mem = proc.cpu_times(), proc.memory_info()
    except psutil.NoSuchProcess:
        return None
    return [round(cpu.user + cpu.system, 4), round(mem.rss / 2**20, 1), round(mem.peak_wset / 2**20, 1)]


def monitor(args, cmd):
    gpu = gpu_sampler()
    jobs = {}
    report = {"logical_cpus": psutil.cpu_count(), "workloads": {}, "samples": []}
    for name, factory in [("qwen", qwen), ("voice", voice), ("sonic", sonic)]:
        if not getattr(args, name):
            continue
        start = now()
        step, interval, server = factory()
        built = now()
        step(0)  # Warm every model before starting the foreground run.
        jobs[name] = (step, interval, server)
        report["workloads"][name] = {
            "init_ms": round((built - start) * 1000, 2),
            "warm_ms": round((now() - built) * 1000, 2),
            "rows": [],
        }
    stop = threading.Event()
    gate = threading.Barrier(1 + len(jobs))

    def ms():
        return round((now() - origin) * 1000, 3)

    def worker(name, step, interval, _):
        data = report["workloads"][name]
        gate.wait()
        try:
            while not stop.is_set():
                start = ms()
                result = step(len(data["rows"]) + 1)
                data["rows"].append([start, ms(), result])
                stop.wait(max(0, interval - (ms() - start) / 1000))
        except Exception as exc:
            data["error"] = type(exc).__name__

    threads = [threading.Thread(target=worker, args=(name, *job)) for name, job in jobs.items()]
    for thread in threads:
        thread.start()
    wrapper = psutil.Process()
    first = {"wrapper": wrapper}
    if "qwen" in jobs:
        first["server"] = jobs["qwen"][2]
    origin = now()
    gate.wait()
    try:
        child = subprocess.Popen(cmd, shell=False)
        first["target"] = psutil.Process(child.pid)
        while True:
            if first["target"].pid == child.pid:
                direct = first["target"].children()
                if len(direct) == 1 and direct[0].name().lower() == "python.exe":
                    first["target"] = direct[0]  # Windows venv launcher
            row = {"t_ms": ms(), "gpu": gpu(), "available_MiB": round(psutil.virtual_memory().available / 2**20)}
            row.update({role: snapshot(proc) for role, proc in first.items()})
            report["samples"].append(row)
            try:
                report["target_exit"] = child.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass
    finally:
        report["wall_ms"] = ms()
        stop.set()
        for thread in threads:
            thread.join()
    for data in report["workloads"].values():
        span = report["wall_ms"]
        busy = sum(max(0, min(b, span) - a) for a, b, _ in data["rows"])
        data["overlap_pct"] = round(busy / span * 100, 2)
    summary = {"wall_ms": report["wall_ms"], "target_exit": report["target_exit"]}
    for role in first:
        samples = [(s["t_ms"], s[role]) for s in report["samples"] if s[role]]
        if len(samples) < 2:
            continue
        (t0, a), (t1, b) = samples[0], samples[-1]
        summary[role] = {
            "avg_cores": round(1000 * (b[0] - a[0]) / (t1 - t0), 3),
            "rss_max_MiB": max(v[1] for _, v in samples),
        }
    cards = [s["gpu"] for s in report["samples"] if s["gpu"]]
    if cards:
        summary["gpu0"] = {
            "avg_pct": round(statistics.mean(v[0] for v in cards), 2),
            "used_max_MiB": max(v[1] for v in cards),
        }
    report["summary"] = summary
    args.out.write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
    print(json.dumps(summary), flush=True)
    return report["target_exit"] or int(any(v.get("error") for v in report["workloads"].values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ["qwen", "voice", "sonic"]:
        p.add_argument("--" + flag, action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    options = p.parse_args()
    if options.cmd[:1] != ["--"] or len(options.cmd) < 2:
        p.error("Expected -- <executable> [arguments]")
    if not options.out.parent.is_dir():
        p.error("Output directory does not exist")
    sys.exit(monitor(options, options.cmd[1:]))
