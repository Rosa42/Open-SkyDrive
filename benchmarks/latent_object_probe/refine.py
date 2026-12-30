"""Post-hoc rescue experiment. Per-class regression takes the same single-pass grid as the linear probe."""

from lab import np, load, grid, unit, timing, perf_counter, save
from measure import target, visible
from grounding import CLASSES, TRAIN, TEST, label_sets
from probes import ridge, apply, times
from discover import iou
from localize import build, score, decode

NEGATIVE = ["B1-6", "A1-235", "E3-180", "B3-308"]


def fit_threshold(s, gold):
    order = np.argsort(-s)
    stop = np.flatnonzero(np.r_[np.diff(s[order]) != 0, True])
    f = 2 * gold[order].cumsum()[stop] / (stop + 1 + gold.sum())
    return float(s[order[stop[f.argmax()]]])


def fit(arm, layer, boxes):
    xy = load(TRAIN[0], "xy", arm)
    x, y = [], []
    pairs = [[] for _ in CLASSES]
    for key in TRAIN:
        z = unit(load(key, layer, arm))
        use = visible(z, xy)
        pos = grid(z.shape, xy)
        x.append(z[use])
        y.append(build(z, boxes[key])[use])
        for i, name in enumerate(CLASSES):
            for bb in boxes[key][name]:
                m = target(z, xy, [bb])[0] & use
                pairs[i].append((z[m], np.float32((np.array(bb) - np.tile(pos[m], (1, 2))) / 64)))
    x = np.vstack(x)
    y = np.vstack(y)
    start = perf_counter()
    weights = ridge(x, y)
    offsets = [ridge(np.vstack(a), np.vstack(b)) for a, b in (zip(*q, strict=True) for q in pairs)]
    s = apply(x, weights)
    th = [fit_threshold(s[:, i], y[:, i]) for i in range(4)]
    return (weights, offsets, th, xy), timing(start)


def infer(f, params):
    weights, offsets, th, xy = params
    x = unit(f)
    pos = grid(f.shape, xy)
    use = visible(f, xy)
    s = apply(x, weights)
    out = []
    for i, name in enumerate(CLASSES):
        mask = (s[..., i] >= th[i]) & use
        ix = np.argsort(-s[..., i][mask], kind="stable")[:128]
        pred = np.tile(pos[mask][ix], (1, 2)) + 64 * apply(x[mask][ix], offsets[i])
        pred = pred.round().clip(0, [1280, 800, 1280, 800]).astype(int)
        keep = []
        for bb in pred:
            if np.any(bb[:2] >= bb[2:]):
                continue
            if not keep or iou(bb, keep).max() <= 0.35:
                keep.append(bb)
                out.append((name, bb))
                if len(keep) == 8:
                    break
    return out


def main():
    b = label_sets()
    out = {}
    for tag in ["real/RGB", "real/L4", "real/L8", "real/L12", "real/L16", "randreal/L12", "dino/DINO"]:
        arm, layer = tag.split("/")
        params, fit_ms = fit(arm, layer, b)
        w, _, th, xy = params
        rec = dict(thresholds=th, params=(len(w[0]) + 1) * 20, fit_ms=fit_ms, frames={})
        for key in list(TEST) + ["R-0x"] + ([] if arm == "randreal" else NEGATIVE):
            f = load(key, layer, arm)
            pred = infer(f, params)
            item = dict(pred=pred)
            if key in TEST:
                grid_pred = decode(apply(unit(f), w), np.array(th), xy)
                item.update(score=score(pred, b[key]), same_threshold_grid=score(grid_pred, b[key]))
            rec["frames"][key] = item
        rec["per_image_ms"] = times(lambda z, params=params: infer(z, params), load(TEST[-1], layer, arm))
        out[tag] = rec
        print(tag, th, flush=True)
        save("refine.json", out)


if __name__ == "__main__":
    main()
