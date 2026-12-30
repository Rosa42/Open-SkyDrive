"""Offline scoring. Labels are not exposed to the proposal or feature code."""

import hashlib
import json
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
from capture_maps import DATA, RESULTS, HERE, OLD, read, load, save, quant
from regions import pair_iou, graph, combine, discover, pixels, clusters
from tower import Tower, region, elapsed
from conditional import FIXTURE


def match(objects, pred, threshold=0.5):
    matrix = pair_iou([o["box"] for o in objects], [o["box"] for o in pred])
    result = {}
    used = set()
    for k in np.argsort(-matrix.ravel(), kind="stable"):
        i, j = map(int, divmod(k, len(pred)))
        if matrix[i, j] < threshold:
            break
        if i not in result and j not in used:
            result[i] = (j, round(float(matrix[i, j]), 4))
            used.add(j)
    return result


def pair_stats(pairs):
    if not pairs:
        return {}
    a = np.array(pairs)
    good = a[:, 0].astype(bool)
    same = a[good, 1]
    diff = a[~good, 1]
    active = a[:, 2].astype(bool)
    out = dict(pos=len(same), neg=len(diff), tp=int((active & good).sum()), fp=int((active & ~good).sum()))
    if len(same) and len(diff):
        rank = same[:, None] - diff[None, :]
        out.update(
            mean_same=float(same.mean()),
            mean_other=float(diff.mean()),
            auc=float(((rank > 0) + 0.5 * (rank == 0)).mean()),
        )
    return out


def pair_samples(v, idx, objects):
    cl = clusters(v)
    return [
        (
            objects[i]["label"] == objects[j]["label"],
            1.0 if np.array_equal(v[a], v[b]) else float(v[a] @ v[b]),
            cl[a] == cl[b],
        )
        for i, (a, _) in idx.items()
        for j, (b, _) in idx.items()
        if i < j
    ]


def join(boxes, scores, objects, idx, names):
    details = []
    for i, (j, iou) in sorted(idx.items()):
        o = objects[i]
        row = scores[j]
        gap = float(np.diff(np.sort(row)[-2:])[0])
        details.append(
            dict(
                id=o["id"],
                label=o["label"],
                index=j,
                box=boxes[j],
                iou=iou,
                top=names[row.argmax()],
                gap=round(gap, 5),
                sim=round(float(row.max()), 5),
            )
        )
    return details


def rcounts(objects, rows):
    return Counter(
        targets=len(objects),
        found=len(rows),
        right=sum(x["label"] == x["top"] for x in rows),
        accepted=sum(x["gap"] >= 0.03 for x in rows),
        accepted_right=sum(x["label"] == x["top"] and x["gap"] >= 0.03 for x in rows),
    )


def diagnose_old(net):
    """Use the old target boxes ONLY for scoring coverage. No forced correspondence on a miss."""
    result = {}
    for mode in ("main", "native"):
        for key in OLD[2:]:
            im = read(key)
            auto = discover(im)
            f, tr = load(key, mode)
            truth = [{"box": box} for box in FIXTURE["boxes"][key]]
            idx = match(truth, auto)
            rows = []
            vectors = region(f, "LM", [o["box"] for o in auto], tr)
            for i, gt in enumerate(truth):
                expected = i + (5 if key.startswith("E3") else 0)
                row = dict(
                    index=i,
                    expected=expected if expected < 8 and not (key == "level" and i >= 5) else None,
                    gt=gt["box"],
                )
                if i in idx:
                    j, iou = idx[i]
                    row.update(iou=iou, rank=j + 1, box=auto[j]["box"])
                    for lang, m in net.items():
                        scores = m @ vectors[j]
                        row[lang] = int(scores.argmax())
                        row[lang + "_scores"] = scores.round(5).tolist()
                rows.append(row)
            result[mode + "_" + key] = rows
    return result


def run():
    model = Tower((192, 144))
    words = json.loads((HERE / "evaluation/menu.json").read_text())
    names = list(words)
    t = perf_counter()
    menu = model.text(words.values())
    old = {lang: model.text(FIXTURE[lang]) for lang in ["en", "zh"]}
    info = dict(
        menu_ms=elapsed(t),
        old_auto=diagnose_old(old),
        rows=[],
        discovery=defaultdict(lambda: defaultdict(Counter)),
        by_method=defaultdict(lambda: defaultdict(Counter)),
        by_type=defaultdict(Counter),
        unknown=defaultdict(Counter),
    )
    labels = json.loads((HERE / "evaluation/labels.json").read_text(encoding="utf8"))
    external = json.loads((HERE / "external/results.json").read_text(encoding="utf8"))
    extra = {(r["scene"], r["file"]): r["pred"] for r in external["frames"]}
    pairs = defaultdict(lambda: defaultdict(list))
    reid = defaultdict(lambda: defaultdict(dict))
    costs = defaultdict(list)
    for scene, items in labels.items():
        for item in items:
            key = f"{scene}-{int(item['file'][:5])}"
            if hashlib.sha256((DATA / scene / item["file"]).read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(key)
            im = read(key)
            t = perf_counter()
            auto = discover(im)
            costs["auto"].append(elapsed(t))
            yolo = extra[(scene, item["file"])]
            gold = item["objects"]
            pred = {"edge": pixels(im), "auto": auto, "yolo": yolo}
            idx = match(gold, auto)
            record = {"key": key, "auto": [dict(box=x["box"], method=x["method"]) for x in auto], "matched": {}}
            for mode in ("main", "native"):
                f, tr = load(key, mode)
                if mode == "main":
                    for layer in ["RGB", "P", "L1", "L2", "L4", "L8", "L12", "L16"]:
                        t = perf_counter()
                        pred[layer] = graph(f[layer], tr, im.shape)
                        costs[layer].append(elapsed(t))
                    pred["mix8"] = combine(auto, pred["L8"])
                else:
                    pred["native8"] = graph(f["L8"], tr, im.shape)
                boxes = [o["box"] for o in auto]
                aligned = {name: region(f, name, boxes, tr) for name in f}
                if scene == "B1":
                    for name in f:
                        got = region(f, name, [o["box"] for o in gold], tr)
                        for i, o in enumerate(gold):
                            bank = reid[mode + "_" + name][o["id"]]
                            bank.setdefault("gt", []).append(got[i])
                            bank.setdefault("auto", []).append(aligned[name][idx[i][0]] if i in idx else None)
                for name, z in aligned.items():
                    samples = pair_samples(z, idx, gold)
                    pairs[mode + "_" + name][scene].extend(samples)
                for source in ["auto", "gt", "yolo"]:
                    rows = {"auto": auto, "gt": gold, "yolo": yolo}[source]
                    b = [o["box"] for o in rows]
                    matches = match(gold, rows)
                    choices = ["LM"]
                    if source == "auto":
                        choices += ["L8", "L16", "Global"]
                        if mode == "main":
                            t = perf_counter()
                            aligned["Short4"] = model.repool(f, b, tr, 2)
                            costs["Short4"].append(elapsed(t))
                            choices.append("Short4")
                    for method in choices:
                        tag = "_".join([mode, source, method])
                        z = aligned[method] if source == "auto" else region(f, method, b, tr)
                        details = join(b, z @ menu.T, gold, matches, names)
                        info["by_method"][tag][scene].update(rcounts(gold, details))
                        if source == "auto" and method == "LM":
                            record["matched"][mode] = details
                            # Remove the five holdout labels. All B1 targets are now out of vocabulary.
                            small = join(b, z @ menu[:10].T, gold, matches, names[:10])
                            info["unknown"][mode + "_" + scene].update(rcounts(gold, small))
                            if mode == "native":
                                for ob in gold:
                                    info["by_type"][ob["label"]]["targets"] += 1
                                for row in details:
                                    info["by_type"][row["label"]].update(found=1, right=int(row["label"] == row["top"]))
            for method, rows in pred.items():
                cnt = info["discovery"][method][scene]
                cnt.update(n=len(gold), proposals=len(rows))
                for k in [8, 16, 32]:
                    cnt[str(k)] += len(match(gold, rows[:k]))
            info["rows"].append(record)
            print(key, len(idx), flush=True)
    info["pairs"] = {
        tag: {
            **{s: pair_stats(p) for s, p in data.items()},
            "dev": pair_stats([q for s, p in data.items() if s != "B1" for q in p]),
        }
        for tag, data in pairs.items()
    }
    info["reid"] = {}
    for tag, groups in reid.items():
        check = {}
        for source in ["auto", "gt"]:
            for prefix in ["p", "m"]:
                group = [v[source] for k, v in groups.items() if k.startswith(prefix)]
                scores = np.array(
                    [[a[0] @ b[1] if a[0] is not None and b[1] is not None else -2 for b in group] for a in group]
                )
                scores = scores.round(5)
                unique = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1
                hits = int(((scores.argmax(1) == np.arange(len(group))) & unique & (scores.diagonal() > -2)).sum())
                check[source + prefix] = dict(
                    hits=hits, comparable=int((scores.diagonal() > -2).sum()), scores=scores.round(5).tolist()
                )
        info["reid"][tag] = check
    info["costs"] = {k: quant(v) for k, v in costs.items()}
    save(RESULTS / "evaluation.json", info)


if __name__ == "__main__":
    run()
