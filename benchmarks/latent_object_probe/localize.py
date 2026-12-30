"""Additional diagnostics after inspecting AP. A ranked patch is not a box."""

from lab import load, save, read_json, OUT, np, cv, unit, perf_counter, timing, WORDS
from measure import target, visible, heat, scoremap
from grounding import CLASSES, TRAIN, TEST, label_sets
from annotations import BOXES, QUERIES
from discover import iou, match
from probes import apply, ridge


def upper(boxes, minimum):
    # Enumerate every possible rounded grid box overlapping each small fish.
    # Given an intersection, neither extending further nor covering >2x target area
    # helps at .5; the 4x4 bound is generous for a 31x17 object in the interior.
    rects = []
    for y in range(2, 40):
        for x in range(60):
            for h in range(1, 5):
                for w in range(1, 5):
                    if w * h >= minimum and x + w <= 60 and y + h <= 40:
                        rects.append([x, y, x + w, y + h])
    xy = np.array([0, 36, 0, 36])
    rects = ((np.array(rects) * 16 - xy) / 0.75).round()
    return dict(best=iou(boxes, rects).max(1), reachable=len(match(boxes, rects)))


def build(a, bb):
    y = np.zeros((42, 60, 4), np.float32)
    for i, k in enumerate(CLASSES):
        y[..., i] = target(a, np.float32([0.75, 0.75, 0, 36]), bb[k]).any(0)
    return y


def decode(z, threshold, xy):
    """All connected positive cells at fixed threshold. No GT, class counts or templates."""
    keep = visible(z, xy)
    out = []
    for i, name in enumerate(CLASSES):
        cutoff = np.broadcast_to(threshold, (len(CLASSES),))[i]
        mask = ((z[..., i] >= cutoff) & keep).astype(np.uint8)
        n, _, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=4)
        for x, y, w, h, _ in stats[1:n]:
            rect = (np.float32([x, y, x + w, y + h]) * 16 - np.tile(xy[2:], 2)) / np.tile(xy[:2], 2)
            rect = rect.round().clip(0, [1280, 800, 1280, 800]).astype(int)
            out.append([name, rect])
    return out


def compare(model, features, threshold, xy):
    if model is None:
        z = features
    else:
        z = apply(unit(features), model)
    return decode(z, threshold, xy)


def score(candidates, bb):
    by = {}
    for name in CLASSES:
        found = [r for label, r in candidates if label == name]
        by[name] = [len(match(bb[name], found)), len(bb[name]), len(found)]
    return by


def main():
    boxes = label_sets()
    xy = load("A2-385", "xy")
    z = load("A2-385", "P")
    valid = visible(z, xy)
    gold = np.stack([build(z, boxes[k]) for k in TRAIN])
    caps = {k: [upper(BOXES[k]["fish"], n) for n in (1, 2)] for k in ("R-0", *TEST)}
    out = {}
    for tag in ["position", "real/RGB", "real/L4", "real/L8", "real/L12", "real/L16", "randreal/L12", "dino/DINO"]:
        if tag == "position":
            w = None
        else:
            arm, layer = tag.split("/")
            x = np.vstack([unit(load(k, layer, arm)[valid]) for k in TRAIN])
            w = ridge(x, gold[:, valid, :].reshape(-1, 4))
        item = {}
        for key in (*TEST, "R-0x"):
            f = gold.mean(0) if w is None else load(key, layer, arm)
            begin = perf_counter()
            candidates = compare(w, f, 0.5, xy)
            elapsed = timing(begin)
            cc = score(candidates, BOXES[key])
            item[key] = dict(pred=candidates, count=cc, ms=elapsed)
            if w is not None:
                m = apply(unit(f), w)[..., 0]
                item[key]["fish_scores"] = {
                    name: [float(m[q].max()) for q in target(f, xy, b)]
                    for name, b in BOXES[key].items()
                    if name in ("hud", "fish", "decoy")
                }
        out[tag] = item
    save("boxes.json", dict(caps=caps, results=out))
    # Saliency can be strong in a blind spot. Count how the most similar hard negative ranks.
    audit = {}
    for layer in ["RGB", "P", "L1", "L4", "L8", "L11", "L12", "L16", "DINO"]:
        arm = "dino" if layer == "DINO" else "real"
        m, _ = heat("R-0", layer, QUERIES[0][2], "R-0x", arm)
        records = {}
        for tag in ["fish", "hud", "decoy", "penguin", "ice platform", "mountain"]:
            records[tag] = scoremap(m, xy, m, BOXES["R-0x"][tag])["best_ranks"]
        audit[layer] = records
    save("hard.json", audit)
    # Aggregate global vector cannot support spatial retrieval; rank the 5 B1 whole-scene icons by words.
    menu = ["mountain", "building", "lighthouse", "sailboat"]
    gold = [0, 0, 1, 2, 3]
    x = np.vstack([load("B1-" + str(i), "Global") for i in range(1, 6)])
    scores = x @ load("words", "menu")[[WORDS.index(k) for k in menu]].T
    save("whole.json", dict(menu=menu, gold=gold, scores=scores, correct=(scores.argmax(1) == gold).sum()))
    pp = read_json(OUT / "probes.json")
    k = read_json(OUT / "choice.json")["layer"]
    a = np.array(pp["syn"][k]["by_scene"])
    b = np.mean([pp[arm][k]["by_scene"] for arm in ["rand", "rand2", "rand3"]], axis=0)
    c = np.array(pp["dinosyn"]["DINO"]["by_scene"])
    idx = np.random.default_rng(769).integers(0, len(a), (5000, len(a)))
    save(
        "paired.json",
        {
            m: dict(per_scene_delta=x, mean=x.mean(), percentiles=np.percentile(x[idx].mean(1), [2.5, 97.5]))
            for m, x in [("random", a - b), ("dino", a - c)]
        },
    )


if __name__ == "__main__":
    main()
