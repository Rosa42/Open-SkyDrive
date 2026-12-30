"""Exploratory follow-up. Eliminate the patch-grid phase by re-encoding each candidate."""

from time import perf_counter
import json

from extract import TAPS, cli, key, multi_graph, patches, session, verify
from stimuli import CASES, TEST, triple
from association import solve, unit
from evaluate import association_scores, summarize
import cv2 as cv
import numpy as np


def canonical(frame, center):
    im = np.full((96, 192, 3), 128, np.uint8)
    crop = cv.getRectSubPix(frame.image, frame.wh, tuple(center))
    im[16:80, 64:128] = cv.resize(crop, (64, 64), interpolation=cv.INTER_LINEAR)
    return im


def run(args):
    verify(args.assets)
    runner = session(multi_graph(args.assets))
    cache, times, metrics = {}, [], {}

    def encode(frame, center):
        im = canonical(frame, center)
        digest = key(im)
        if digest not in cache:
            start = perf_counter()
            taps = runner.run(None, {"pixel_values": (patches(im) * np.float32(0.5))[None]})
            cache[digest] = np.stack(taps).reshape(len(TAPS), 6, 12, 768)[:, 1:5, 4:8].copy()
            times.append((perf_counter() - start) * 1000)
        return cache[digest]

    aggregate = []
    for case in CASES:
        if case in ("appear", "disappear", "hidden_swap", "hidden_stay"):
            continue
        rows = []
        for seed in TEST:
            seq = triple(seed, case)
            a, m, b = [f for f, _ in seq]
            left = m if len(m.xy) == 2 else a
            tags = seq[1][1] if left is m else seq[0][1]
            z1, z2 = (np.stack([encode(f, p) for p in f.xy]) for f in (left, b))
            sim = {}
            for j, depth in enumerate(TAPS):
                for method, pool in (("mean", lambda x: x.mean((1, 2))), ("flat", lambda x: x.reshape(2, -1))):
                    sim[f"L{depth}_{method}"] = unit(pool(z1[:, j])) @ unit(pool(z2[:, j])).T
            pred = {k: solve(1 - v) for k, v in sim.items()}
            scores = association_scores(pred, sim, (tags, seq[2][1]))
            rows.append(scores)
            aggregate.append(scores)
        metrics[case] = summarize(rows)
        print(case, len(cache), flush=True)
    out = {
        "observable": summarize(aggregate),
        "by_case": metrics,
        "unique": len(cache),
        "p50_p95_p99_ms": np.percentile(times, [50, 95, 99]).tolist(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "crops.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(out["observable"], out["by_case"]["swap"])


if __name__ == "__main__":
    run(cli(__doc__))
