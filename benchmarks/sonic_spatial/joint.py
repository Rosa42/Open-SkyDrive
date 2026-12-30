"""Synchronous end-to-end counterexample, one pass on each 10th frame, no future input."""

import json
from time import perf_counter

import cv2 as cv
import numpy as np

from demo import Stream, engine, local_menu
from capture_maps import DATA, HERE, RESULTS, save, quant
from tower import elapsed
from evaluate import match


def run():
    net = engine("main", "cuda")
    menu = local_menu(net, HERE / "evaluation/menu.json")
    start = perf_counter()
    output = {}
    for name, first, last in [("E3", 180, 252), ("A2", 385, 605)]:
        s = Stream(tower=net, menu=menu)
        stamps = json.loads((DATA / name / "frames.json").read_text())
        frames = []
        end = 0.0
        for seq in range(first, last + 1):
            r = stamps[seq]
            raw = (DATA / name / r["file"]).read_bytes()
            t = perf_counter()
            im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
            state = s.feed(im, seq, r["arrival_ms"], key=(seq - first) % 10 == 0)
            wall = elapsed(t)
            # Idealized FIFO. Excludes disk and queue administration, includes JPEG and state.
            end = max(end, r["arrival_ms"]) + wall
            frames.append(
                dict(
                    seq=seq,
                    ms=wall,
                    arrival=r["arrival_ms"],
                    key=state["vision_passes"],
                    simulated_age_ms=round(end - r["arrival_ms"], 3),
                    n=len(s.vectors),
                    reset=state["reset"],
                    tracks=[
                        dict(
                            box=o["bounds"],
                            id=o["id"],
                            age_frames=seq - o["feature_seq"] if o["feature_seq"] is not None else None,
                            proposed=o["candidate"]["top"] if o["candidate"] else None,
                        )
                        for o in state["objects"]
                    ],
                )
            )
        output[name] = dict(
            rows=frames,
            all_ms=quant([x["ms"] for x in frames]),
            key_ms=quant([x["ms"] for x in frames if x["key"]]),
            other_ms=quant([x["ms"] for x in frames if not x["key"]]),
            total_compute_ms=round(sum(x["ms"] for x in frames), 3),
            source_span_ms=frames[-1]["arrival"] - frames[0]["arrival"],
            age_over_150=sum(r["simulated_age_ms"] > 150 for r in frames),
        )
    wall = elapsed(start)
    annotations = json.loads((HERE / "evaluation/labels.json").read_text(encoding="utf8"))
    for scene, run in output.items():
        hit = correct = total = fresh = available = stable = changed = miss = 0
        previous = {}
        for gt in annotations[scene]:
            record = next(row for row in run["rows"] if row["seq"] == int(gt["file"][:5]))
            pred = record["tracks"]
            idx = match(gt["objects"], pred)
            current = {}
            for i, ob in enumerate(gt["objects"]):
                item = pred[idx[i][0]] if i in idx else None
                total += 1
                if item:
                    hit += 1
                    available += int(item["proposed"] is not None)
                    correct += int(item["proposed"] == ob["label"])
                    fresh += int(item["age_frames"] == 0)
                ident = ob["id"]
                current[ident] = item["id"] if item else None
                if ident in previous:
                    if current[ident] is None or previous[ident] is None:
                        miss += 1
                    elif previous[ident] == current[ident]:
                        stable += 1
                    else:
                        changed += 1
            previous = current
        run.update(
            targets=total,
            hit=hit,
            correct=correct,
            fresh=fresh,
            available=available,
            stable=stable,
            changed=changed,
            miss=miss,
        )
        print(scene, {k: v for k, v in run.items() if k != "rows"}, flush=True)
        for row in run["rows"]:
            if not any(row["seq"] == int(g["file"][:5]) for g in annotations[scene]):
                del row["tracks"]
    save(RESULTS / "joint.json", dict(calls=net.calls, wall_ms=wall, scenes=output))


if __name__ == "__main__":
    run()
