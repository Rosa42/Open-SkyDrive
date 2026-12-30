"""Offline CPU comparison. Fixed third-party graph, no custom operations or prompts."""

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter as now

import cv2
import numpy as np
import onnxruntime as ort
import psutil


HERE = Path(__file__).resolve().parent
TEMP = Path(os.environ.get("TEMP", "/tmp"))
WEIGHT = "yoloe-11s-seg-object365_fp16.onnx"
DIGEST = "fbbcc90ddd68fd2f81ef01f5951811a7a57ea03f7f1527ee124982a7c2b6c162"
SOURCE = (
    "https://huggingface.co/wide-video/yoloe-11-Objects365-v1.0.0/"
    "resolve/93d84d557920494a1070fe0dbd71a87be339d89a/" + WEIGHT
)
THRESHOLDS = (0.25, 0.01)
NMS = 0.7
LIMIT = 32
IOU = 0.50
# Literal file list only. Do not pass labels, region hints or category lists to inference.
FRAMES = {
    "A1": [335, 343, 350, 358, 365],
    "A2": [385, 437, 490, 545, 605],
    "B3": [308, 320, 332, 345, 356, 385],
    "E3": [180, 198, 216, 234, 252],
    "B1": [1, 2, 3, 4, 5, 6],
}


def session(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unrecognized ONNX file")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    names = ast.literal_eval(meta.pop("names"))
    assert meta["task"] == "detect" and set(names) == set(range(365))
    assert sess.get_inputs()[0].shape == [1, 3, 640, 640]
    assert sess.get_outputs()[0].shape == [1, 369, 8400]
    return sess, names, meta


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / max(area - w * h, 1e-9)


def detect(sess, names, bgr):
    start = now()
    h, w = bgr.shape[:2]
    scale = 640 / max(h, w)
    tw, th = round(w * scale), round(h * scale)
    left, top = (640 - tw) // 2, (640 - th) // 2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top : top + th, left : left + tw] = cv2.resize(bgr, (tw, th))[:, :, ::-1]
    x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], np.float32)
    x = (x / 255).astype(np.float16)
    before = now()
    raw = sess.run(None, {"images": x})[0][0].astype(np.float32)
    after = now()
    if not np.isfinite(raw).all() or raw[4:].min() < 0 or raw[4:].max() > 1:
        raise ValueError("Invalid activations")
    conf = raw[4:].max(axis=0)
    ids = np.flatnonzero(conf >= min(THRESHOLDS))
    kept = []
    for j in ids[np.argsort(-conf[ids], kind="stable")]:
        cx, cy, bw, bh = map(float, raw[:4, j])
        cx, cy = cx - left, cy - top
        box = [
            max(0, (cx - bw / 2) * w / tw),
            max(0, (cy - bh / 2) * h / th),
            min(w, (cx + bw / 2) * w / tw),
            min(h, (cy + bh / 2) * h / th),
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        if any(iou(box, other["box"]) > NMS for other in kept):
            continue
        label = names[int(raw[4:, j].argmax())]
        kept.append(dict(box=box, label=label, score=float(conf[j])))
        if len(kept) == LIMIT:
            break
    end = now()
    times = dict(pre=before - start, ort=after - before, post=end - after, total=end - start)
    return kept, {k: round(v * 1000, 4) for k, v in times.items()}


def score(frames, annotations, names, threshold):
    by_scene, by_label = defaultdict(Counter), defaultdict(Counter)
    pairs = []
    for frame in frames:
        scene, file = frame["scene"], frame["file"]
        ref = next(x for x in annotations[scene] if x["file"] == file)
        assert frame["sha256"] == ref["sha256"]
        gt = ref["objects"]
        pred = [x for x in frame["pred"] if x["score"] >= threshold]
        by_scene[scene].update(targets=len(gt), boxes=len(pred), frames=1)
        for g in gt:
            by_label[g["label"]]["targets"] += 1
        ranks = sorted((-iou(g["box"], p["box"]), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred))
        taken_g, taken_p = set(), set()
        for neg, i, j in ranks:
            if -neg < IOU or i in taken_g or j in taken_p:
                continue
            taken_g.add(i)
            taken_p.add(j)
            g, p = gt[i], pred[j]
            exact = p["label"].casefold() == g["label"].casefold()
            by_scene[scene].update(located=1, named=int(exact))
            by_label[g["label"]].update(located=1, named=int(exact))
            pairs.append(
                dict(
                    scene=scene,
                    file=file,
                    gt_id=g["id"],
                    gt_label=g["label"],
                    pred_index=j,
                    proposed=p["label"],
                    iou=round(-neg, 5),
                )
            )
    vocab = {n.casefold() for n in names.values()}
    in_vocab = sorted(k for k in by_label if k.casefold() in vocab)
    totals = Counter()
    for counters in (by_scene, by_label):
        for row in counters.values():
            row.setdefault("located", 0)
            row.setdefault("named", 0)
    for row in by_scene.values():
        totals.update(row)
    return dict(totals=totals, by_scene=by_scene, by_label=by_label, in_vocab=in_vocab, pairs=pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=TEMP / WEIGHT)
    parser.add_argument("--frames", type=Path, default=TEMP / "sky-arena-study-1229/train")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    proc = psutil.Process()
    start = now()
    sess, names, meta = session(args.weights)
    load_ms = 1000 * (now() - start)
    warm = cv2.imread(str(args.frames / "A1/00335.jpg"))
    cold_ms = [detect(sess, names, warm)[1] for _ in range(3)]
    rows = []
    for scene, nums in FRAMES.items():
        for num in nums:
            file = f"{num:05}.jpg"
            data = (args.frames / scene / file).read_bytes()
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            t0 = proc.cpu_times()
            pred, ms = detect(sess, names, bgr)
            t1 = proc.cpu_times()
            cpu_ms = 1000 * ((t1.user + t1.system) - (t0.user + t0.system))
            rows.append(
                dict(scene=scene, file=file, sha256=sha256(data).hexdigest(), pred=pred, ms=ms, cpu_ms=round(cpu_ms, 4))
            )
    mem = proc.memory_info()
    labels = (HERE.parent / "evaluation/labels.json").read_bytes()
    stats = {k: np.percentile([r["ms"][k] for r in rows], [50, 95, 99]).round(3).tolist() for k in rows[0]["ms"]}
    cpu_cores = sum(r["cpu_ms"] for r in rows) / sum(r["ms"]["total"] for r in rows)
    result = dict(
        source=SOURCE,
        sha256=DIGEST,
        bytes=args.weights.stat().st_size,
        metadata=meta,
        python=sys.version,
        cv2=cv2.__version__,
        numpy=np.__version__,
        ort=ort.__version__,
        providers=sess.get_providers(),
        ort_threads=2,
        nms=NMS,
        limit=LIMIT,
        iou=IOU,
        thresholds=THRESHOLDS,
        labels_sha256=sha256(labels).hexdigest(),
        load_ms=load_ms,
        warmups_ms=cold_ms,
        p50_p95_p99_ms=stats,
        mean_cpu_cores=cpu_cores,
        rss_bytes=mem.rss,
        peak_working_set_bytes=getattr(mem, "peak_wset", None),
        scores={str(t): score(rows, json.loads(labels), names, t) for t in THRESHOLDS},
        frames=rows,
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(stats, {t: s["totals"] for t, s in result["scores"].items()}, mem)


if __name__ == "__main__":
    main()
