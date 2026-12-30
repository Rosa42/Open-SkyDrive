"""Causal readout of a recorded async experiment. No models or model caches."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path


from capture_maps import HERE, save, quant
from evaluate import match
from paced import stats


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def observe(states, pixels, now):
    state = next((s for s in reversed(states) if s["published_ms"] <= now), None)
    if state is None or now > state["expires_ms"]:
        return None
    last = next((p for p in reversed(pixels) if p["published_ms"] <= now), None)
    if not last or last["epoch"] != state["pixel_epoch"]:
        return None
    return state


def status(a, b):
    if not a or not b:
        return "miss"
    return "stable" if a == b else "changed"


def score(name, scene, labels):
    pixels, states = scene["pixels"], scene["states"]
    snapshots = {}
    previous = {}
    counts = Counter()
    rows = []
    for label in labels:
        seq = int(label["file"][:5])
        t = label["arrival_ms"]
        if not scene["first_ms"] <= t <= scene["last_ms"]:
            continue
        discrete = name == "B1"
        # No meaningful prior position for discrete stills. Observe exactly 150 ms
        # after that image, with the same expiration rule and no next-frame input.
        now = t + 150 if discrete else t
        state = observe(states, pixels, now)
        if discrete and state and state["seq"] != seq:
            state = None
        counts["labeled_frames"] += 1
        counts["available_frames"] += int(state is not None)
        pred = state["objects"] if state else []
        paired = match(label["objects"], [dict(box=o["bounds"]) for o in pred])
        current = {}
        detail = []
        for i, o in enumerate(label["objects"]):
            counts["targets"] += 1
            item = pred[paired[i][0]] if i in paired else None
            track = (state["epoch"], item["id"]) if item else None
            counts["located"] += int(item is not None)
            c = None
            age = None
            if item and item["feature_seq"] is not None and now <= item["feature_ms"] + 500:
                counts["represented"] += 1
                age = round(now - item["feature_ms"], 3)
                c = item["candidate"]
                if c:
                    counts["named"] += 1
                    counts["correct"] += int(c["top"] == o["label"])
                    counts["wrong"] += int(c["top"] != o["label"])
                    if not c["defer"]:
                        counts["non_deferred"] += 1
                        counts["non_deferred_correct"] += int(c["top"] == o["label"])
            if not o.get("ambiguous"):
                current[o["id"]] = track
                if o["id"] in previous and not discrete:
                    counts[status(previous[o["id"]], track)] += 1
            detail.append(
                dict(
                    target=o["id"],
                    label=o["label"],
                    track=track,
                    iou=paired[i][1] if i in paired else None,
                    feature_age_ms=age,
                    candidate=c,
                )
            )
        snapshots[seq] = current
        previous = current
        rows.append(
            dict(
                seq=seq,
                observed_ms=now,
                source=state["seq"] if state else None,
                age_ms=round(now - state["ms"], 3) if state else None,
                objects=detail,
            )
        )
    result = dict(counts=counts, rows=rows)
    if name == "A1" and {343, 358} <= snapshots.keys():
        result["occlusion"] = {i: status(snapshots[343][i], snapshots[358][i]) for i in ("c1", "c2")}
    if name == "B3":
        a, b = [next((p for p in pixels if p["seq"] == seq), None) for seq in (326, 327)]
        consecutive = bool(a and b and a["epoch"] == b["epoch"])
        # Evaluation-only screen region from the full-resolution pixel reference.
        overlap = (
            []
            if not b
            else [
                box
                for box in b["recent"]
                if min(720, box[2]) > max(560, box[0]) and min(200, box[3]) > max(160, box[1])
            ]
        )
        result["transient"] = dict(
            adjacent=consecutive,
            drained=327 in scene["event_seqs"],
            overlap=overlap,
            age_ms=round(b["published_ms"] - b["ms"], 3) if b else None,
            hit=bool(consecutive and overlap and 327 in scene["event_seqs"]),
        )
    return result


def verify(scene):
    pixels, states, calls = scene["pixels"], scene["states"], scene["calls"]
    assert [p["seq"] for p in pixels if p["recent"] or p["middle_only"] or p["events"]] == scene["event_seqs"]
    assert not scene["overflow"]
    assert len(pixels) == sum(p["reason"] == "position" for p in states) + scene["positions_replaced"] + scene[
        "positions_cancelled"
    ] + len(scene["rejected_positions"])
    assert len(calls) == sum(p["reason"] == "position" and bool(p["objects"]) for p in states) - scene[
        "semantic_replaced"
    ] - scene["semantic_cancelled"] - len(scene["skipped"])
    assert not set(scene.get("dropped", [])).intersection(p["seq"] for p in pixels)
    assert all(a["published_ms"] <= b["published_ms"] for a, b in zip(states, states[1:]))
    assert all(a["done_ms"] <= b["started_ms"] and a["seq"] < b["seq"] for a, b in zip(calls, calls[1:]))
    success = {c["seq"]: c for c in calls if c["status"] == "ok"}
    assert len(success) == sum(s["reason"] == "semantic" for s in states)
    for packet in states:
        now = packet["published_ms"]
        assert packet["ms"] <= now <= packet["expires_ms"] == packet["ms"] + 150
        for o in packet["objects"]:
            if o["feature_seq"] is None:
                assert o["candidate"] is None
                continue
            c = success[o["feature_seq"]]
            assert o["feature_ms"] == c["ms"] <= packet["ms"] and c["published_ms"] <= now <= c["ms"] + 500
    for c in success.values():
        assert c["ms"] <= c["started_ms"] <= c["done_ms"] <= c["published_ms"] <= c["ms"] + 500


def occupancy(scene):
    # Read once per scheduled input, including dropped frames. Exact receipt
    # times of skipped frames are provided by the evaluation manifest below.
    pixels, states = scene["pixels"], scene["states"]
    c = Counter()
    ages = []
    for t in scene["sample_times"]:
        c["samples"] += 1
        p = observe(states, pixels, t)
        if p:
            c["current_position_packet"] += 1
            stamps = [o["feature_ms"] for o in p["objects"] if o["feature_seq"] is not None]
            if stamps and t - max(stamps) <= 500:
                c["with_any_feature"] += 1
                ages.append(t - max(stamps))
    return c, ages


def audit(path):
    from capture_maps import DATA

    with gzip.open(path, "rt", encoding="utf8") as f:
        data = json.load(f)
    labels = read(HERE / "evaluation/labels.json")
    summary = read(path.with_suffix(""))
    total, occ = Counter(), Counter()
    ages = []
    scores = {}
    continuous = []
    for name, scene in data["scenes"].items():
        verify(scene)
        scores[name] = score(name, scene, labels[name])
        if name != "B1":
            continuous.append(scene)
            total.update(scores[name]["counts"])
            manifest = read(DATA / name / "frames.json")
            times = {
                p["i"]: p["arrival_ms"] for p in manifest if scene["first_ms"] <= p["arrival_ms"] <= scene["last_ms"]
            }
            assert sorted(times) == sorted([p["seq"] for p in scene["pixels"]] + scene.get("dropped", []))
            assert all(times[p["seq"]] == p["ms"] for p in scene["pixels"])
            scene["sample_times"] = list(times.values())
            counters, values = occupancy(scene)
            occ.update(counters)
            ages.extend(values)
    if continuous:
        measured = stats(continuous)
        assert measured["hz"] == summary["continuous"]["hz"]
        assert measured["ms"] == summary["continuous"]["ms"]
    assert sum(len(s["calls"]) for s in data["scenes"].values()) == summary["calls"]
    return dict(continuous=total, coverage=occ, read_age_ms=quant(ages), scenes=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for path in args.traces:
        output = audit(path)
        target = path.with_suffix("").with_suffix(".audit.json")
        if args.check:
            assert read(target) == json.loads(json.dumps(output))
        else:
            save(target, output)
        print(path.name, output["continuous"], output["coverage"], output["scenes"].get("B3", {}).get("transient"))
