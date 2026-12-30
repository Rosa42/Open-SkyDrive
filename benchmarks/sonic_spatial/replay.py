"""Same causal code for every stream. Decode every frame between annotation anchors."""

import argparse
from collections import Counter, defaultdict
import json
import sys
from time import perf_counter
import cv2 as cv
import numpy as np
import psutil
from stream import Stream
from capture_maps import DATA, RESULTS, HERE, save, quant
from evaluate import match
from tower import elapsed

sys.path.insert(0, str(HERE.parents[1] / "src"))
from freefall.perception.stream import ChangeStream  # noqa: E402


def replay(period, tag=""):
    labels = json.loads((HERE / "evaluation/labels.json").read_text(encoding="utf8"))
    costs = defaultdict(list)
    scenes = {}
    proc = psutil.Process()
    before = proc.cpu_times()
    started = perf_counter()
    for scene, items in labels.items():
        marks = {int(x["file"][:5]): x["objects"] for x in items}
        frames = json.loads((DATA / scene / "frames.json").read_text(encoding="utf8"))
        stream = Stream(period=period)
        watch = ChangeStream("pixels")
        previous = {}
        timing = []
        counters = Counter()
        pairs = []
        snapshots = {}
        for i in range(min(marks), max(marks) + 1):
            raw = (DATA / scene / frames[i]["file"]).read_bytes()
            ms = frames[i]["arrival_ms"]
            start = perf_counter()
            image = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
            t = perf_counter()
            change = watch.feed(image, ms, seq=i)
            change_ms = elapsed(t)
            t = perf_counter()
            state = stream.feed(image, i, ms)
            track_ms = elapsed(t)
            end_ms = elapsed(start)
            costs["pixel"].append(change_ms)
            costs["track"].append(track_ms)
            costs["refresh" if state["refreshed"] else "incremental"].append(track_ms)
            costs["jpeg_to_state"].append(end_ms)
            counters.update(frames=1, refresh=int(state["refreshed"]), resets=int(bool(state["reset"])))
            timing.append(
                [
                    i,
                    round(ms, 4),
                    change_ms,
                    track_ms,
                    end_ms,
                    len(state["objects"]),
                    state["refreshed"],
                    len(change["recent"]),
                ]
            )
            if i in marks:
                gold = marks[i]
                obs = state["objects"]
                paired = match(gold, [dict(box=o["bounds"]) for o in obs])
                counters.update(gt=len(gold), found=len(paired))
                now = {}
                for k, o in enumerate(gold):
                    hit = obs[paired[k][0]] if k in paired else None
                    ident = hit["id"] if hit else None
                    if not o.get("ambiguous"):
                        now[o["id"]] = ident
                        if o["id"] in previous and scene != "B1":
                            old = previous[o["id"]]
                            status = "miss" if ident is None or old is None else "stable" if old == ident else "changed"
                            counters[status] += 1
                            pairs.append([i, o["id"], old, ident, status])
                previous = now
                snapshots[i] = {g["id"]: obs[paired[k][0]]["id"] if k in paired else None for k, g in enumerate(gold)}
            if (
                not tag
                and period == 3
                and (
                    (scene == "B3" and i in (326, 327))
                    or (scene == "E3" and i in (215, 216))
                    or (scene == "A2" and i == 437)
                )
            ):
                save(RESULTS / "examples" / f"{scene}-{i}.json", dict(observation=state, change=change))
        scenes[scene] = dict(counts=counters, pairs=pairs, snapshots=snapshots, timing=timing)
    wall = elapsed(started)
    after = proc.cpu_times()
    return dict(
        period=period,
        scenes=scenes,
        ms={k: quant(v) for k, v in costs.items()},
        wall_ms=wall,
        cpu_cores=(after.user + after.system - before.user - before.system) * 1000 / wall,
        peak_mib=proc.memory_info().peak_wset / 2**20,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="")
    a = p.parse_args()
    for period in [1, 3]:
        info = replay(period, a.tag)
        print(period, info["ms"], [r["counts"] for r in info["scenes"].values()], flush=True)
        save(RESULTS / f"track{period}{a.tag}.json", info)
