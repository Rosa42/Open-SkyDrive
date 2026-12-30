"""Check graph capture and reduced JPEG separately using distinct local images."""

from argparse import ArgumentParser
from collections import Counter
import json
from threading import Thread

import cv2 as cv
import numpy as np
from capture_maps import DATA, DEVELOPMENT, RESULTS, HERE, load, save, quant
from demo import local_menu, SCALES
from fixed import FixedTower
from evaluate import match
from regions import discover
from tower import region, unit


def check(model, menu, size):
    names, z = menu
    baseline = json.loads((RESULTS / f"lean_cuda_{size}.json").read_text(encoding="utf8"))
    predictions = {(r["scene"], r["seq"]): r["proposals"] for r in baseline["rows"]}
    scenes = {**DEVELOPMENT, "B1": range(1, 7)}
    rows = []
    first = None
    for scene, ids in scenes.items():
        for seq in ids:
            raw = np.frombuffer((DATA / scene / f"{seq:05d}.jpg").read_bytes(), np.uint8)
            row = dict(scene=scene, seq=seq)
            rows.append(row)
            for kind, mode, scale in (("full", cv.IMREAD_COLOR, 1), ("half", cv.IMREAD_REDUCED_COLOR_2, 2)):
                im = cv.imdecode(raw, mode)
                boxes = [x["box"] for x in discover(im)]
                f, tr, times = model.forward(im)
                if first is None:
                    first = (im, {k: v.copy() for k, v in f.items()})
                vectors = region(f, "LM", boxes, tr)
                top = (vectors @ z.T).argmax(axis=1)
                pred = [dict(box=[scale * x for x in b], name=names[i]) for b, i in zip(boxes, top, strict=True)]
                record = dict(times=times, pred=pred)
                row[kind] = record
                if kind == "full":
                    old = predictions[scene, seq]
                    assert [x["box"] for x in pred] == [x["box"] for x in old]
                    record["same"] = sum(x["name"] == y["name"] for x, y in zip(pred, old))
                    if size == "main":
                        ref, _ = load(f"{scene}-{seq}", size)
                        record["min_cos"] = {k: float((unit(f[k]) * unit(ref[k])).sum(-1).min()) for k in f}
    back, _, _ = model.forward(first[0])
    repeat = {k: float(np.max(np.abs(back[k] - first[1][k]))) for k in back}
    for k in back:
        np.testing.assert_allclose(back[k], first[1][k], atol=1e-5)
    labels = json.loads((HERE / "evaluation/labels.json").read_text(encoding="utf8"))
    stats = {}
    for kind in ("full", "half"):
        c = Counter()
        for row in rows:
            label = next(x for x in labels[row["scene"]] if int(x["file"][:5]) == row["seq"])
            gold = label["objects"]
            data = row[kind]
            pred = data["pred"]
            hits = match(gold, pred)
            correct = sum(gold[i]["label"] == pred[j]["name"] for i, (j, _) in hits.items())
            data.update(located=len(hits), correct=correct)
            c.update(targets=len(gold), located=len(hits), correct=correct, proposals=len(pred))
            if kind == "full":
                c["same_as_dynamic"] = c["same_as_dynamic"] + data["same"]
        stats[kind] = dict(counts=c, forward_ms=quant([r[kind]["times"]["total"] for r in rows]))
    return dict(stats=stats, rows=rows, repeat_max_abs=repeat)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("size", choices=["main", "mid", "native"])
    a = p.parse_args()
    tower = FixedTower(SCALES[a.size])
    terms = local_menu(tower, HERE / "evaluation/menu.json")
    tower.forward(np.zeros((400, 640, 3), np.uint8))
    # Capture on the calling thread, then replay from a worker just like Live.
    results = []
    worker = Thread(target=lambda: results.append(check(tower, terms, a.size)))
    worker.start()
    worker.join()
    result = results[0]
    print(result["stats"], result["repeat_max_abs"])
    save(RESULTS / "live" / f"fixed_{a.size}.json", result)
