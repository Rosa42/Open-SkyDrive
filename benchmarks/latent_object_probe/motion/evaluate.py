"""Offline identity, event and ambiguity probes. Extraction must run first."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json

from extract import A1_BRIDGES, INTERVALS, TAPS, cli, features
from association import aligned, associate, camera, distance, events, solve, state, timeline
from stimuli import CASES, DEV, TEST, annotations, real_view, triple
import numpy as np

# Only this scorer reads target ids, disturbance names or event labels.
REFERENCE = {
    "translate": {"moved"},
    "partial": {"occluded"},
    "covered": {"occluded", "revealed"},
    "cross": {"moved", "relation"},
    "swap": {"moved", "relation"},
    "appear": {"appeared"},
    "disappear": {"disappeared"},
    "toggle": {"state"},
    "blink": {"transient"},
    "hidden_swap": {"occluded", "revealed", "uncertain"},
    "hidden_stay": {"occluded", "revealed", "uncertain"},
}
ALERT = {"occluded", "revealed", "uncertain", "appeared", "disappeared", "state", "relation"}


def association_scores(assignment, sim, labels, skip=()):
    first, last = labels
    valid = [i for i, tag in enumerate(first) if tag in last and tag not in skip]
    truth = [last.index(first[i]) for i in valid]
    scores = {}
    for k, idx in assignment.items():
        scores[k] = {
            "hits": 0 if idx is None else int(sum(idx[valid] == truth)),
            "abstain": len(valid) if idx is None else 0,
            "n": len(valid),
        }
        if k in sim:
            s = sim[k][valid]
            pos = s[np.arange(len(valid)), truth]
            mask = np.ones_like(s, dtype=bool)
            mask[np.arange(len(valid)), truth] = False
            neg = s[mask].reshape(len(valid), -1).max(1)
            scores[k].update(same=float(pos.mean()), hardest_other=float(neg.mean()))
    return scores


def summarize(rows):
    stats = {}
    for k in rows[0]:
        stats[k] = {n: sum(row[k][n] for row in rows) for n in ("hits", "abstain", "n")}
        if "same" in rows[0][k]:
            for metric in ("same", "hardest_other"):
                stats[k][metric] = round(sum(row[k][metric] * row[k]["n"] for row in rows) / stats[k]["n"], 5)
    return stats


def direction(p, q, index):
    if index is None:
        return None
    return (q.xy[index, 0] - p.xy[:, 0]).round(2).tolist()


def link(a, b, c, z):
    # First frame supplies a velocity reference. For a fully missing middle frame
    # this is retrieval across a gap, with the two endpoints only.
    src = 1 if len(b.xy) == len(a.xy) else 0
    first = (a, b)[src]
    assoc, sim = associate(a if src else None, first, c, z[src], z[2])
    if src:
        initial = solve(distance(a.xy, b.xy, a.wh))
        assoc = {k: v[initial] if initial is not None and v is not None else None for k, v in assoc.items()}
        if initial is None:
            raise ValueError("ambiguous starting association")
        sim = {k: v[initial] for k, v in sim.items()}
    return assoc, sim


def norm_diff(z, y):
    return float(np.sqrt(np.mean((z - y) ** 2)))


def translated(z, dx):
    low = int(np.floor(dx))
    frac = dx - low
    return (1 - frac) * np.roll(z, low, axis=1) + frac * np.roll(z, low + 1, axis=1)


def changes(frames, layers, assignment):
    a, m, b = frames
    z = [v[TAPS.index(4)] for v in layers]
    px = [f.image.astype(np.float32) / 255 for f in frames]
    scores = {}
    intervals = [(0, 1), (1, 2), (0, 2)]
    scores["pixel"] = max(norm_diff(px[i], px[j]) for i, j in intervals)
    scores["patch_L4"] = max(norm_diff(z[i], z[j]) for i, j in intervals)
    scores["last_L4"] = norm_diff(z[0], z[2])
    # Estimate horizontal background translation from the upper strip.
    scores["compensated_L4"] = max(
        norm_diff(translated(z[i], camera(frames[i], frames[j]) / 16), z[j]) for i, j in intervals
    )
    # Count changes have no full pairing. Use zero contribution in score-only arms,
    # so these are not silently successful or labelled by the candidate provider.
    scores.update(object_L4=0.0, state=0.0, relation=0.0)
    if assignment is not None:
        u = aligned(a, z[0])
        v = aligned(b, z[2])[assignment]
        scores["object_L4"] = float((1 - np.sum(u * v, axis=1)).max())
        scores["state"] = float(abs(state(b)[assignment] - state(a)).max())
        scores["relation"] = float((b.xy[assignment][1, 0] - b.xy[assignment][0, 0]) * (a.xy[1, 0] - a.xy[0, 0]) < 0)
    return scores


def thresholds(records):
    out = {}
    for key in records[0]["diff"]:
        y = np.array([s["alert"] for s in records])
        x = np.array([s["diff"][key] for s in records])

        def objective(t, x=x, y=y):
            return float((x[y] > t).mean() + (x[~y] <= t).mean()), float(t)

        out[key] = max(objective(t) for t in np.unique(x))[1]
    return out


def confusion(y, p):
    return {k: int(np.sum(a & b)) for k, a, b in [("tp", y, p), ("fp", ~y, p), ("fn", y, ~p), ("tn", ~y, ~p)]}


def controlled(folder):
    dev, test, scores = [], [], defaultdict(list)
    for seed in (*DEV, *TEST):
        for case in CASES:
            seq = triple(seed, case)
            frames = [f for f, _ in seq]
            a, m, b = frames
            z = [features(folder, f.image) for f in frames]
            match, sim = {}, {}
            if len(a.xy) == len(b.xy):
                match, sim = link(a, m, b, z)
                if seed in TEST:
                    scores[case].append(association_scores(match, sim, (seq[0][1], seq[2][1])))
            emitted = {k: sorted(events(frames, match.get(k))) for k in ("joint", "joint_norm", "RGB", "L4")}
            truth = REFERENCE.get(case, set())
            row = dict(
                seed=seed,
                case=case,
                seq_ms_counts=[[f.seq, f.ms, len(f.xy)] for f in frames],
                truth=sorted(truth),
                alert=bool(truth & ALERT),
                observed=emitted,
                joint_timeline=timeline(frames, match.get("joint")),
                diff=changes(frames, z, match.get("joint")),
                dx=direction(a, b, match.get("joint")) if "uncertain" not in emitted["joint"] else None,
            )
            (dev if seed in DEV else test).append(row)

    cut = thresholds(dev)
    y = np.array([r["alert"] for r in test])
    alarms = {k: confusion(y, np.array([s["diff"][k] > t for s in test])) for k, t in cut.items()}
    types = {}
    for mode in test[0]["observed"]:
        pred = [r["observed"][mode] for r in test]
        alarms[mode] = confusion(y, np.array([bool(set(p) & ALERT) for p in pred]))
        types[mode] = {}
        for event in sorted(set.union(*REFERENCE.values())):
            types[mode][event] = confusion(
                np.array([event in r["truth"] for r in test]), np.array([event in p for p in pred])
            )
    failures = [r for r in test if any(v != r["truth"] for v in r["observed"].values())]
    observable = [row for k, seq in scores.items() if not k.startswith("hidden") for row in seq]
    return {
        "dev_seeds": list(DEV),
        "test_seeds": list(TEST),
        "test_n": len(test),
        "thresholds": cut,
        "alarm_confusion": alarms,
        "event_confusion": types,
        "association": {k: summarize(v) for k, v in scores.items() if not k.startswith("hidden")},
        "forced_hidden_counterfactuals": {k: summarize(v) for k, v in scores.items() if k.startswith("hidden")},
        "observable": summarize(observable),
        "examples": [row for row in test if row["seed"] == TEST.start],
        "event_failures": failures,
    }


def independent(game, rows, frames, folder):
    samples = []
    for row in annotations()[game]:
        i = int(Path(row["file"]).stem)
        (view, labels), _ = real_view(frames, game, i, rows, row)
        excluded = [o["id"] for o in row["objects"] if o.get("ambiguous")]
        samples.append((view, labels, excluded, features(folder, view.image)))
    scores, pairs = [], []
    for i in range(1, len(samples)):
        a, tags, excluded, za = samples[i - 1]
        b, targets, ambiguous, zb = samples[i]
        prev = samples[i - 2][0] if i > 1 else None
        pred, sim = associate(prev, a, b, za, zb)
        scores.append(association_scores(pred, sim, (tags, targets), excluded + ambiguous))
        pairs.append(
            {
                "indices": [a.seq, b.seq],
                "skip": sorted(set(excluded + ambiguous)),
                "ms": round(b.ms - a.ms, 3),
                "scores": scores[-1],
            }
        )
    result = {"all": summarize(scores), "pairs": pairs}
    if game == "A1":
        a, tags, _, za = samples[1]
        b, targets, _, zb = samples[3]
        pred, sim = associate(samples[0][0], a, b, za, zb)
        result["343_to_358"] = association_scores(pred, sim, (tags, targets), ["c3"])
        result["dx"] = {k: direction(a, b, v) for k, v in pred.items()}
    return result


def continuous(game, rows, frames, folder):
    digest = hashlib.sha256()
    bridges, all_pairs, intervals = [], [], []
    for start, stop in INTERVALS[game]:
        window, times, low, energy, crossing = [], [], [], [], []
        indices = {p for inds in A1_BRIDGES for p in inds}
        selected = {}
        for i in range(start, stop + 1):
            (v, _), sha = real_view(frames, game, i, rows)
            digest.update(bytes.fromhex(sha))
            times.append(v.ms)
            if len(v.xy) != 3:
                low.append(i)
            if game == "A1" and i in indices:
                selected[i] = v
            z = features(folder, v.image)
            if window:
                a, old_z = window[-1]
                energy.append(norm_diff(old_z[TAPS.index(4)], z[TAPS.index(4)]))
                if len(a.xy) == len(v.xy) == 3:
                    prev = window[-2][0] if len(window) > 1 else None
                    # Reject extrapolation through a merge. Evaluate only local links.
                    pred, sim = associate(prev, a, v, old_z, z)
                    label_a = np.argsort(np.argsort(a.xy[:, 1])).tolist() if game == "E3" else [0, 1, 2]
                    label_b = np.argsort(np.argsort(v.xy[:, 1])).tolist() if game == "E3" else [0, 1, 2]
                    all_pairs.append(association_scores(pred, sim, (label_a, label_b)))
                    if game == "E3" and label_a != label_b:
                        crossing.append(dict(i=i, from_rows=label_a, to_rows=label_b))
            window = (window + [(v, z)])[-2:]
        intervals.append(
            {
                "span": [start, stop],
                "merge_or_loss": low,
                "arrival_gap_ms": np.round(np.percentile(np.diff(times), [0, 50, 100]), 3).tolist(),
                "peak_L4_diff_to_seq": start + 1 + int(np.argmax(energy)),
                "order_by_x_changed": crossing,
            }
        )
        if game == "A1":
            # Proxy path labels from visible depth order. Do not expose them to the solver.
            h, i, j = next(inds for inds in A1_BRIDGES if start <= inds[0] <= stop)
            prev, a, b = [selected[index] for index in (h, i, j)]
            pred, sim = associate(prev, a, b, features(folder, a.image), features(folder, b.image))
            target = {282: [0, 2, 1], 344: [1, 0, 2], 405: [2, 1, 0]}[h]
            bridges.append(
                {
                    "indices": [h, i, j],
                    "proxy": target,
                    "gap_ms": round(b.ms - a.ms, 3),
                    "scores": association_scores(pred, sim, ([0, 1, 2], target)),
                    "forced_dx": {k: direction(a, b, v) for k, v in pred.items()},
                    "identity_status": "uncertain",
                }
            )
    return {
        "sha_of_jpeg_digests": digest.hexdigest(),
        "windows": intervals,
        "local_proxy": summarize(all_pairs),
        "bridges": bridges,
    }


def run(args):
    info = json.loads((args.cache / "run.json").read_text(encoding="utf8"))
    if tuple(info["layers"]) != TAPS:
        raise ValueError("feature taps do not match")
    result = {"extract": info}
    for game in ("A1", "E3"):
        rows = json.loads((args.frames / game / "frames.json").read_text(encoding="utf8"))
        result[game] = {
            "sparse_labels": independent(game, rows, args.frames, args.cache),
            "continuous": continuous(game, rows, args.frames, args.cache),
        }
    result["synthetic"] = controlled(args.cache)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "motion.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("held-out association", result["synthetic"]["observable"])
    print("held-out alarms", result["synthetic"]["alarm_confusion"])


if __name__ == "__main__":
    run(cli(__doc__))
