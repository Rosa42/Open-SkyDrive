"""One real lean forward per annotated still. Resolve labels only after inference."""

import argparse
import json
from time import perf_counter
import cv2 as cv
import numpy as np
import psutil
from capture_maps import HERE, RESULTS, DATA, DEVELOPMENT, quant, save
from demo import Stream, engine, elapsed, local_menu
from evaluate import match
from load.run import gpu_sampler


def check(device, mode, tag):
    gpu = gpu_sampler()
    proc = psutil.Process()
    status = dict(mode=mode, device=device, before=gpu(), rows=[])
    model = engine(mode, device)
    start = perf_counter()
    menu = local_menu(model, HERE / "evaluation/menu.json")
    status.update(verify_ms=model.verify_ms, load_ms=model.load_ms, menu_ms=elapsed(start), loaded=gpu())
    frames = {**DEVELOPMENT, "B1": range(1, 7)}
    for scene, ids in frames.items():
        for seq in ids:
            data = (DATA / scene / f"{seq:05d}.jpg").read_bytes()
            a = proc.cpu_times()
            t = perf_counter()
            image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
            begin = perf_counter()
            observer = Stream(tower=model, menu=menu)
            state = observer.feed(image, seq, 0, key=True)
            warm = elapsed(begin)
            whole = elapsed(t)
            b = proc.cpu_times()
            if state["vision_passes"] != 1:
                raise ValueError("wrong network count")
            status["rows"].append(
                dict(
                    scene=scene,
                    seq=seq,
                    bgr_ms=warm,
                    jpeg_ms=whole,
                    gpu=gpu(),
                    cpu_ms=round((b.user + b.system - a.user - a.system) * 1000, 3),
                    proposals=[
                        dict(box=o["bounds"], name=o["candidate"]["top"], group=o["cluster"]) for o in state["objects"]
                    ],
                )
            )
    ann = json.loads((HERE / "evaluation/labels.json").read_text(encoding="utf8"))
    refs = {(scene, int(row["file"][:5])): row["objects"] for scene, rows in ann.items() for row in rows}
    for row in status["rows"]:
        gold = refs[row["scene"], row["seq"]]
        pred = row["proposals"]
        hits = match(gold, pred)
        row.update(
            total=len(gold),
            located=len(hits),
            named=sum(gold[i]["label"] == pred[j]["name"] for i, (j, _) in hits.items()),
        )
    rows = status["rows"][1:]
    bgr = quant([r["bgr_ms"] for r in rows])
    jpg = quant([r["jpeg_ms"] for r in rows])
    status.update(
        calls=model.calls,
        peak_mib=proc.memory_info().peak_wset / 2**20,
        avg_cores=sum(x["cpu_ms"] for x in rows) / sum(x["jpeg_ms"] for x in rows),
        bgr_ms=bgr,
        jpeg_ms=jpg,
        totals={name: sum(r[name] for r in status["rows"]) for name in ("total", "located", "named")},
    )
    save(RESULTS / f"lean_{device}_{mode}{tag}.json", status)
    print(mode, status["totals"], bgr, jpg, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("device", choices=["cuda", "dml", "cpu"])
    p.add_argument("mode", choices=["tiny", "main", "mid", "native"])
    p.add_argument("--tag", default="")
    a = p.parse_args()
    check(a.device, a.mode, a.tag)
