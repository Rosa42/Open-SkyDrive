"""Four-label transfer, A2 train -> two L5 frames of a separate recording. Full grid and oracle."""

from lab import MAPS, WORDS, np, unit, load, regions, save, perf_counter, timing
from annotations import BOXES, QUERIES, prior, fish
from measure import visible, target, scoremap
from probes import ridge, apply, times

CLASSES = ["fish", "penguin", "ice platform", "button"]
TRAIN = ["A2-385", "A2-437", "A2-490", "A2-545", "A2-605"]
TEST = ["R-477", "R-523"]
SHARED = ["RGB", "P", "L1", "L2", "L4", "L8", "L12", "L16"]


def text_maps():
    vocab = load("words", "menu")
    result = {}
    for layer in [k for k in MAPS if k != "Slots"]:
        rows = []
        for word, src, _, key in QUERIES:
            for name in (src, key):
                z = load(name, layer)
                tr = load(name, "xy")
                m = unit(z) @ vocab[WORDS.index(word)]
                rows.append(dict(word=word, key=name, **scoremap(z, tr, m, BOXES[name][word])))
        result[layer] = rows
    save("text.json", result)


def label_sets():
    data = prior()
    boxes = {}
    for key in TRAIN:
        boxes[key] = {
            k: [o["box"] for o in data[key] if o["label"] == ("bank" if k == "ice platform" else k)] for k in CLASSES
        }
    # Keep individual fish on both sides of the recording split. Prior boxes enclose whole schools.
    boxes["A2-385"]["fish"] = BOXES["A2-385"]["fish"]
    boxes["A2-437"]["fish"] = fish((530, 478), (558, 475), (585, 483), (1022, 498), (1055, 495), (1088, 501))
    boxes["A2-490"]["fish"] = fish((530, 486), (558, 482), (585, 488), (1022, 492), (1055, 494), (1088, 495))
    boxes["A2-545"]["fish"] = fish((498, 485), (526, 475), (554, 480), (990, 498), (1023, 487), (1056, 495))
    boxes["A2-605"]["fish"] = fish((427, 479), (455, 478), (481, 486), (919, 498), (951, 496), (984, 501))
    for key in TEST:
        boxes[key] = BOXES[key]
    return boxes


def get_regions(keys, boxes, layer, arm, neg=False):
    allx, ally, tags = [], [], []
    pooled = layer in ["Pool", "Slots", "LM"]
    for key in keys:
        z = load(key, layer, arm)
        tr = load(key, "xy", arm)
        for name, bb in boxes[key].items():
            if name not in CLASSES and not neg:
                continue
            allx.extend(regions(z, tr, bb, 48 if pooled else 16))
            ally.extend([CLASSES.index(name) if name in CLASSES else -1] * len(bb))
            tags.extend([key + "/" + name] * len(bb))
    return np.stack(allx), np.array(ally), tags


def dense(layer, arm, boxes):
    """Approximate boxes supply weak patch labels. Background includes unmarked distractors."""
    train = []
    labels = []
    for key in TRAIN:
        f = load(key, layer, arm)
        tr = load(key, "xy", arm)
        valid = visible(f, tr)
        y = np.zeros((*valid.shape, 5), np.float32)
        for i, name in enumerate(CLASSES):
            y[..., i + 1] = target(f, tr, boxes[key][name]).any(0)
        # Partial boxes overlap, e.g. the HUD covers part of a bank.
        y[..., 0] = ~y[..., 1:].any(-1)
        train.append(unit(f[valid]))
        labels.extend(y[valid])
    X = np.vstack(train)
    y = np.asarray(labels)
    fit = perf_counter()
    w = ridge(X, y)
    ms = timing(fit)
    shuffle = ridge(X, np.random.default_rng(912).permutation(y))
    report = []
    for key in TEST:
        z = load(key, layer, arm)
        tr = load(key, "xy", arm)
        x = unit(z)
        pred = apply(x, w)
        bad = apply(x, shuffle)
        for i, name in enumerate(CLASSES):
            bb = boxes[key][name]
            main = scoremap(z, tr, pred[..., i + 1], bb)
            random = scoremap(z, tr, bad[..., i + 1], bb)
            report.append(dict(key=key, word=name, shuffle_ap=random["ap"], **main))
    return dict(
        classes=y.sum(0),
        fit_ms=ms,
        params=(X.shape[1] + 1) * 5,
        per_image_ms=times(lambda a: apply(a, w), x),
        scores=report,
    )


def evaluate(layer, arm, boxes):
    menu = load("words", "menu")[[WORDS.index(k) for k in CLASSES]]
    x, y, _ = get_regions(TRAIN, boxes, layer, arm)
    q, g, tags = get_regions(TEST, boxes, layer, arm, True)
    prototypes = unit(np.stack([x[y == k].mean(0) for k in range(4)]))
    start = perf_counter()
    head = ridge(x, np.eye(4, dtype=np.float32)[y])
    fit_ms = timing(start)
    shuffle = ridge(x, np.random.default_rng(167).permutation(np.eye(4, dtype=np.float32)[y]))
    sims = q @ prototypes.T
    match = unit(apply(q, head) @ menu) @ menu.T
    raw = {
        "nearest": np.stack([(q @ x[y == i].T).max(1) for i in range(4)], axis=1),
        "proto": sims,
        "linear": apply(q, head),
        "aligned": match,
        "joint": (sims + match) * 0.5,
        "permute": unit(apply(q, shuffle) @ menu) @ menu.T,
    }
    if q.shape[-1] == 768:
        raw["direct"] = q @ menu.T
    rec = dict(
        known=int((g >= 0).sum()),
        other=int((g < 0).sum()),
        training=len(x),
        tags=tags,
        gold=g,
        linear_ms=fit_ms,
        linear_params=(x.shape[1] + 1) * 4,
        alignment_rank_bound=4,
        alignment_params=(x.shape[1] + 1) * 4,
        frozen_text_values=4 * 768,
        methods={},
    )
    for name, s in raw.items():
        order = np.sort(s, axis=1)
        # Same diagnostic margin, not a calibrated operating point.
        gap = order[:, -1] - order[:, -2]
        accept = gap >= 0.05
        ok = s.argmax(1) == g
        rec["methods"][name] = dict(
            correct=ok.sum(),
            accepted_ok=(ok & accept).sum(),
            accepted_known=((g >= 0) & accept).sum(),
            false_accept=((g < 0) & accept).sum(),
            pred=s.argmax(1),
            margin=gap.round(5),
        )
    rec["dense"] = dense(layer, arm, boxes)
    # Aligned, supervised 4-name spatial search on the ENTIRE held frame, no GT candidates.
    heat = []
    for key in TEST:
        z = load(key, layer, arm)
        tr = load(key, "xy", arm)
        # Ridge to class codes followed by multiplication with the fixed word dictionary.
        a = unit(z)
        m = unit(apply(a, head) @ menu) @ menu.T
        v = a @ prototypes.T
        for i, word in enumerate(CLASSES):
            bb = boxes[key][word]
            heat.append(
                dict(
                    key=key,
                    word=word,
                    **{
                        n: scoremap(z, tr, h[..., i], bb)
                        for n, h in [("proto", v), ("aligned", m), ("joint", 0.5 * (v + m))]
                    },
                )
            )
    rec["grounding"] = heat
    return rec


def main():
    text_maps()
    boxes = label_sets()
    counts = np.zeros((42, 60, len(CLASSES)), np.float32)
    z = load(TRAIN[0], "RGB")
    xy = load(TRAIN[0], "xy")
    for k in TRAIN:
        for i, word in enumerate(CLASSES):
            counts[..., i] += target(z, xy, boxes[k][word]).any(0)
    fixed = [
        dict(word=word, key=k, **scoremap(z, xy, counts[..., i], boxes[k][word]))
        for k in TEST
        for i, word in enumerate(CLASSES)
    ]
    save("position.json", dict(scores=fixed, boxes=boxes))
    out = {}
    for arm, layers in [("real", SHARED + ["Pool", "Slots", "LM"]), ("dino", ["DINO"]), ("randreal", SHARED[1:])]:
        for layer in layers:
            a = evaluate(layer, arm, boxes)
            out[arm + "/" + layer] = a
            print(
                arm,
                layer,
                a["methods"]["linear"]["correct"],
                np.mean([r["ap"] for r in a["dense"]["scores"]]),
                flush=True,
            )
            save("grounding.json", out)


if __name__ == "__main__":
    main()
