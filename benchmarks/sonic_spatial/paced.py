"""Wall-clock JPEG replay, using only local inputs. No labels in the inference path."""

from argparse import ArgumentParser
from collections import defaultdict, Counter
from contextlib import contextmanager
import gc
import gzip
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter, sleep

import cv2 as cv
import numpy as np
import psutil
from PIL import Image

from capture_maps import DATA, quant, save
from demo import DEVICES, SCALES, engine, local_menu
from live import Live
from tower import elapsed


@contextmanager
def trace_buffer():
    # The benchmark retains a large acyclic trace. Keep cyclic GC scans of the
    # archive out of the timed window, leave normal reference counting enabled.
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def full_units(row):
    """Offline units conversion only, for JPEGs of even width and height."""
    for key in ["roi", "dominant_translation_px"]:
        if row.get(key) is not None:
            row[key] = [2 * a for a in row[key]]
    for key in ["recent", "middle_only"]:
        if key in row:
            row[key] = [[2 * a for a in box] for box in row[key]]
    for event in row["events"]:
        if "boxes" in event:
            event["boxes"] = [[2 * a for a in box] for box in event["boxes"]]
    for obj in row.get("objects", []):
        for key in ["bounds", "position", "velocity"]:
            if obj[key] is not None:
                obj[key] = [2 * a for a in obj[key]]
        if "polygon" in obj:
            obj["polygon"] = [[2 * a for a in xy] for xy in obj["polygon"]]
    for rel in row.get("relations", []):
        for key in ["delta_px", "gap_px"]:
            rel[key] = [2 * a for a in rel[key]]


def run_scene(path, model, menu, args):
    rows = json.loads((path / "frames.json").read_text(encoding="utf8"))[args.start :][: args.count]
    if len(rows) < 2:
        raise ValueError("expected at least two recorded images")
    frames = [(r["i"], r["arrival_ms"], np.frombuffer((path / r["file"]).read_bytes(), np.uint8)) for r in rows]
    if args.half:
        for _, _, buf in frames:
            with Image.open(BytesIO(buf)) as im:
                if im.format != "JPEG" or im.width % 2 or im.height % 2:
                    raise ValueError("--half requires even JPEG dimensions")
    mode = cv.IMREAD_REDUCED_COLOR_2 if args.half else cv.IMREAD_COLOR
    first, last = frames[0][1], frames[-1][1]
    log = defaultdict(list)
    start = perf_counter()

    def clock():
        return round(first + (perf_counter() - start) * 1000, 4)

    with (
        trace_buffer(),
        Live(
            model,
            menu,
            clock,
            hz=args.hz,
            track_hz=args.track_hz,
            period=args.period,
            warm=args.worker_warm,
            record=lambda key, row: log[key].append(row),
        ) as pipeline,
    ):
        start = perf_counter()
        i = 0
        while i < len(frames):
            seq, ms, jpeg = frames[i]
            delay = ms - clock()
            if delay > 0:
                sleep(delay / 1000)
            begin = clock()
            if args.lag_ms and begin - ms > args.lag_ms:
                # Simulate a bounded capture ring after a scheduling stall. Do not
                # pass missing frames to the detector as a seamless sequence.
                while i + 1 < len(frames) and frames[i + 1][1] <= begin:
                    log["dropped"].append(seq)
                    i += 1
                    seq, ms, jpeg = frames[i]
            i += 1
            image = cv.imdecode(jpeg, mode)
            if image is None:
                raise ValueError(f"unreadable JPEG at {seq}")
            decoded = clock()
            delta = pipeline.feed(image, seq, ms)
            log["pixels"].append(dict(delta, started_ms=begin, decoded_ms=decoded))
            log["event_seqs"].extend(item["seq"] for item in pipeline.drain())
        # Allow the final offered position and last inference to drain. Exclude this
        # tail from the numerator, so an offline flush never inflates throughput.
        sleep(0.15)
    result = {k: log[k] for k in ["pixels", "event_seqs", "states", "calls", "rejected_positions", "skipped"]}
    result.update(
        worker_warmup=pipeline.warmup,
        dropped=log["dropped"],
        first_ms=first,
        last_ms=last,
        closed_ms=clock(),
        overflow=pipeline.overflow,
        positions_replaced=pipeline.positions.replaced,
        semantic_replaced=pipeline.semantic.replaced,
        positions_cancelled=pipeline.positions.cancelled,
        semantic_cancelled=pipeline.semantic.cancelled,
    )
    result["states"].sort(key=lambda r: r["published_ms"])
    if args.half:
        for key in ("states", "pixels"):
            for row in result[key]:
                full_units(row)
    return result


def stats(scenes):
    span = sum(s["last_ms"] - s["first_ms"] for s in scenes) / 1000
    fields = defaultdict(list)
    counts = Counter()
    for s in scenes:
        end = s["last_ms"]
        counts.update(
            inputs=len(s["pixels"]),
            dropped=len(s.get("dropped", [])),
            overflow=s["overflow"],
            event_packets=len(s["event_seqs"]),
            positions_replaced=s["positions_replaced"],
            positions_cancelled=s["positions_cancelled"],
            rejected_positions=len(s["rejected_positions"]),
            semantic_replaced=s["semantic_replaced"],
            semantic_cancelled=s["semantic_cancelled"],
            skipped=len(s["skipped"]),
        )
        for p in s["pixels"]:
            fields["decode"].append(p["decoded_ms"] - p["started_ms"])
            fields["source_lag"].append(p["started_ms"] - p["ms"])
            fields["pixel_age"].append(p["published_ms"] - p["ms"])
            counts["pixels"] += p["published_ms"] <= end
            counts["input_resets"] += int(p["reset"] not in (None, "initial"))
        for row in s["states"]:
            if row["reason"] == "position":
                counts["positions"] += row["published_ms"] <= end
                fields["position_age"].append(row["published_ms"] - row["ms"])
                fields["refresh" if row["refreshed"] else "propagate"].append(row["published_ms"] - row["started_ms"])
                counts["track_resets"] += int(bool(row["reset"]) and row["reset"] != "initial")
                counts["with_features"] += int(
                    row["published_ms"] <= end and any(o["feature_seq"] is not None for o in row["objects"])
                )
        published = []
        for c in s["calls"]:
            counts["calls_total"] += 1
            counts["completed"] += c["done_ms"] <= end
            counts["status_" + c["status"]] += 1
            fields["start_age"].append(c["started_ms"] - c["ms"])
            fields["inference"].append(c["done_ms"] - c["started_ms"])
            fields["vision"].append(c["model"]["vision"])
            fields["lm"].append(c["model"]["lm"])
            if c["status"] == "ok" and c["published_ms"] <= end:
                age = c["published_ms"] - c["ms"]
                fields["semantic_age"].append(age)
                published.append(c["published_ms"])
                counts["published"] += 1
                counts["within_200"] += age <= 200
                counts["within_333"] += age <= 1000 / 3
                counts["attached"] += c["attached"]
                counts["attempted"] += c["candidates"]
        fields["interval"].extend(np.diff(published).tolist())
        fields["longest_gap"].append(float(max(np.diff([s["first_ms"], *published, end]))))
        # Full one-second buckets, anchored to source start. No partial last bucket.
        for j in range(int((end - s["first_ms"]) // 1000)):
            lo = s["first_ms"] + j * 1000
            n = sum(lo <= t < lo + 1000 for t in published)
            counts["seconds"] += 1
            counts["seconds_ge_5"] += n >= 5
            counts["seconds_ge_3"] += n >= 3
    rates = {k: round(counts[k] / span, 3) for k in ("pixels", "positions", "completed", "published")}
    return dict(
        span_s=round(span, 4),
        counts=counts,
        hz=rates,
        ms={k: quant(a) for k, a in fields.items()},
        max_gap_ms=round(max(fields["longest_gap"]), 3),
    )


def run(args):
    proc = psutil.Process()
    if args.fixed:
        from fixed import FixedTower

        model = FixedTower(SCALES[args.size])
    else:
        model = engine(args.size, args.device)
    t = perf_counter()
    menu = local_menu(model, args.menu)
    cold = dict(load_ms=model.load_ms, verify_ms=model.verify_ms, menu_ms=elapsed(t))
    # Synthetic warmup contains no future content.
    if not args.worker_warm:
        _, _, cold["warmup"] = model.forward(np.zeros((800, 1280, 3), np.uint8))
    print("ready", cold, flush=True)
    scenes = {}
    for scene in args.scenes:
        before = proc.cpu_times()
        t = perf_counter()
        row = run_scene(args.root / scene, model, menu, args)
        after = proc.cpu_times()
        row["cores"] = round(1000 * (after.system + after.user - before.system - before.user) / elapsed(t), 4)
        scenes[scene] = row
        summary = stats([row])
        print(
            scene,
            summary["hz"],
            "age",
            summary["ms"].get("semantic_age"),
            "gap",
            summary["max_gap_ms"],
            "cores",
            row["cores"],
            flush=True,
        )
    config = dict(
        hz=args.hz,
        track_hz=args.track_hz,
        period=args.period,
        size=args.size,
        device=args.device,
        fixed=args.fixed,
        half=args.half,
        lag_ms=args.lag_ms,
        worker_warm=args.worker_warm,
        menu=list(menu[0]) if menu else None,
        start=args.start,
        count=args.count,
    )
    preheats = len(scenes) if args.worker_warm else 1
    cold["workers"] = {name: s["worker_warmup"] for name, s in scenes.items()}
    report = dict(config=config, cold=cold, peak_mib=proc.memory_info().peak_wset / 2**20, calls=model.calls - preheats)
    report["scenes"] = {name: dict(stats([row]), cores=row["cores"]) for name, row in scenes.items()}
    continuous = [s for s in scenes.values() if np.median(np.diff([p["ms"] for p in s["pixels"]])) <= 120]
    if continuous:
        report["continuous"] = stats(continuous)
        summary = report["continuous"]
        print("total", summary["hz"], summary["counts"], flush=True)
    assert report["calls"] == sum(len(s["calls"]) for s in scenes.values())
    save(args.out.with_suffix(".json"), report)
    with gzip.open(args.out.with_suffix(".json.gz"), "wt", encoding="utf8", compresslevel=4) as f:
        json.dump(dict(config=config, scenes=scenes), f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DATA)
    p.add_argument("--scenes", nargs="+", default=["A1", "A2", "B3", "E3", "B1"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--menu", type=Path)
    p.add_argument("--size", choices=list(SCALES), default="main")
    p.add_argument("--device", choices=list(DEVICES), default="cuda")
    p.add_argument("--fixed", action="store_true")
    p.add_argument("--half", action="store_true")
    p.add_argument("--worker-warm", action="store_true")
    p.add_argument(
        "--lag-ms", type=float, default=0, help="skip to most recent available JPEG after this lag (0 = FIFO)"
    )
    p.add_argument("--hz", type=float, default=5)
    p.add_argument("--track-hz", type=float, default=30)
    p.add_argument("--period", type=int, default=4)
    a = p.parse_args()
    if a.fixed and a.device != "cuda":
        p.error("--fixed requires cuda")
    if (
        a.start < 0
        or not np.isfinite(a.lag_ms)
        or a.lag_ms < 0
        or (a.count is not None and a.count < 2)
        or len(set(a.scenes)) != len(a.scenes)
    ):
        p.error("need a valid interval and unique scene names")
    run(a)
