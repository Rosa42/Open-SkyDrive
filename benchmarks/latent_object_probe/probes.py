"""Frozen grids; group split before fitting. Evaluate every held scene, including zero hits."""

from lab import np, load, save, unit, LAYERS, timing, perf_counter
from scenes_probe import N, TRAIN, DEV, TEST, LABELS, targets
from discover import iou, match
from measure import ap


def ridge(x, y, reg=1):
    """Closed-form L2; centered labels give an unpenalized bias."""
    a = x.mean(0)
    b = y.mean(0)
    x = x - a
    w = (
        x.T @ np.linalg.solve(x @ x.T + reg * np.eye(len(x), dtype=x.dtype), y - b)
        if len(x) < x.shape[1]
        else np.linalg.solve(x.T @ x + reg * np.eye(x.shape[1], dtype=x.dtype), x.T @ (y - b))
    )
    return w, b - a @ w


def apply(x, params):
    w, b = params
    return x @ w + b


def scale(x, mu):
    return unit(x - mu)


def metrics(y, s):
    pred = s.argmax(-1)
    conf = np.bincount((5 * y + pred).ravel(), minlength=25).reshape(5, 5)
    hit = conf.diagonal()
    union = conf.sum(0) + conf.sum(1) - hit
    scores = hit / np.maximum(union, 1)
    f = y > 0
    return dict(
        accuracy=np.mean(y == pred),
        fg_recall_by_class=[np.mean(pred[y == i] == i) for i in range(1, 5)],
        fg_miou=np.mean(scores[1:]),
        iou=scores,
        confusion=conf,
        binary_iou=((pred > 0) & f).sum() / ((pred > 0) | f).sum(),
        map=np.mean([ap(y == k, s[..., k]) for k in range(1, 5)]),
    )


def times(fn, x):
    fn(x)
    ts = []
    for _ in range(31):
        t = perf_counter()
        fn(x)
        ts.append(timing(t))
    return np.percentile(ts, [50, 95, 99])


def neighbors(x):
    h = x.reshape(-1, 15, 24, x.shape[-1])
    y = np.stack([np.pad(row, ((1, 1), (1, 1), (0, 0)), mode="edge") for row in h])
    avg = sum(y[:, i : i + 15, j : j + 24] for i in range(3) for j in range(3)) / 9
    return np.concatenate([x, avg.reshape(x.shape)], axis=-1)


def detect(x, y, boxes):
    d = x.shape[1]
    # Dense class scores and offsets in units of 64px to L,T,R,B. Background regression ignored.
    loc = np.indices((15, 24)).transpose(1, 2, 0)[..., ::-1].reshape(-1, 2) * 16 + 8
    fg = y[: len(TRAIN) * 360] > 0
    ref = np.array([(boxes[i // 360][int(y[i])] - np.tile(loc[i % 360], 2)) / 64 for i in np.where(fg)[0]], np.float32)
    t = perf_counter()
    cls = ridge(x[: len(fg)], np.eye(5, dtype=np.float32)[y[: len(fg)]])
    off = ridge(x[: len(fg)][fg], ref)
    train = timing(t)

    def infer(a):
        sc = apply(a, cls)
        bb = np.tile(loc, (1, 2)) + 64 * apply(a, off)
        bb = np.clip(bb, 0, [384, 240, 384, 240])
        keep = []
        for i in np.argsort(-sc[:, 1:].max(1)):
            if sc[i, 1:].max() < 0.20 or len(keep) == 8:
                break
            if np.any(bb[i, 2:] <= bb[i, :2]):
                continue
            if not keep or iou(bb[i], bb[keep]).max() < 0.35:
                keep.append(i)
        return bb[keep], sc[keep, 1:].argmax(1) + 1

    results = []
    for i in TEST:
        r, l = infer(x[i * 360 : (i + 1) * 360])
        m = match([boxes[i][k] for k in range(1, 5)], r)
        results.append([len(r), len(m), sum(int(l[b] == a + 1) for a, b, _ in m)])
    return dict(
        params=(d + 1) * 9,
        fit_ms=train,
        ms=times(infer, x[-360:]),
        proposed_hit_named=np.sum(results, 0),
        by_scene=results,
    )


def edge_ap(x, y):
    h = x.reshape(-1, 15, 24, x.shape[-1])
    labels = y.reshape(-1, 15, 24)
    return ap(
        np.concatenate([(np.diff(labels, axis=k) != 0).ravel() for k in (1, 2)]),
        np.concatenate([np.linalg.norm(np.diff(h, axis=k), axis=-1).ravel() for k in (1, 2)]),
    )


def test(arm, layer, extra):
    data = [targets(i) for i in range(N)]
    y = np.stack([a[0] for a in data]).ravel()
    boxes = [a[2] for a in data]
    x = np.stack([load(f"S{i}", layer, arm) for i in range(N)])
    d = x.shape[-1]
    x = x.reshape(-1, d)
    t = len(TRAIN) * 360
    v = (len(TRAIN) + len(DEV)) * 360
    raw = x
    x = scale(raw, raw[:t].mean(0))
    xt = x[:t]
    y1 = np.eye(len(LABELS), dtype=np.float32)[y[:t]]
    start = perf_counter()
    model = ridge(xt, y1)
    duration = timing(start)
    scores = apply(x, model)
    rec = dict(
        fit_ms=duration,
        ms=times(lambda a: apply(a, model), x[-360:]),
        params=(d + 1) * 5,
        test=metrics(y[v:], scores[v:]),
        dev=metrics(y[t:v], scores[t:v]),
        by_scene=[metrics(y[i * 360 : i * 360 + 360], scores[i * 360 : i * 360 + 360])["fg_miou"] for i in TEST],
        boundary_ap=edge_ap(unit(x[v:]), y[v:]),
    )
    rng = np.random.default_rng(117)
    rec["shuffle"] = [metrics(y[v:], apply(x[v:], ridge(xt, rng.permutation(y1))))["fg_miou"] for _ in range(3)]
    # True instance masks are given in this conditional feature test only.
    pooled = unit(
        np.stack(
            [
                a[b == k].mean(0)
                for a, b in zip(x.reshape(N, 360, d), y.reshape(N, 360), strict=True)
                for k in range(1, 5)
            ]
        )
    )
    sim = pooled[4 * TEST.start :] @ pooled[: 4 * TRAIN.stop].T
    truth = np.tile(np.arange(4), len(TEST))
    rec["oracle_nn"] = (sim.argmax(1) % 4 == truth).mean()
    rec["oracle_proto"] = (sim.reshape(len(truth), -1, 4).mean(1).argmax(1) == truth).mean()
    # Same masks as above. Decode held-out relative x without providing coordinates at inference.
    coords = np.float32([[(b[k][0] + b[k][2]) / 768, (b[k][1] + b[k][3]) / 480] for b in boxes for k in range(1, 5)])
    pred = apply(pooled[4 * TEST.start :], ridge(pooled[: 4 * TRAIN.stop], coords[: 4 * TRAIN.stop])).reshape(-1, 4, 2)
    gold = coords[4 * TEST.start :].reshape(-1, 4, 2)
    a, b = np.triu_indices(4, 1)
    rec["lr_of_60"] = np.count_nonzero((pred[:, a, 0] > pred[:, b, 0]) == (gold[:, a, 0] > gold[:, b, 0]))
    rec["xy_mae"] = abs(gold - pred).mean((0, 1))
    if extra:
        from sklearn.neural_network import MLPClassifier

        start = perf_counter()
        mlp = MLPClassifier(
            hidden_layer_sizes=(32,),
            random_state=167,
            solver="adam",
            max_iter=36,
            batch_size=192,
            learning_rate_init=0.004,
            tol=0,
            n_iter_no_change=40,
        )
        mlp.fit(xt, y[:t])
        rec["mlp"] = dict(
            fit_ms=timing(start),
            params=(d + 1) * 32 + 33 * 5,
            ms=times(mlp.predict_proba, x[-360:]),
            test=metrics(y[v:], mlp.predict_proba(x[v:])),
        )
        start = perf_counter()
        seg = ridge(neighbors(xt), y1)
        rec["seg"] = dict(
            fit_ms=timing(start),
            params=(d * 2 + 1) * 5,
            ms=times(lambda a: apply(neighbors(a), seg), x[-360:]),
            test=metrics(y[v:], apply(neighbors(x[v:]), seg)),
        )
        rec["det"] = detect(x, y, boxes)
        rec["shots"] = {}
        for i in (1, 4, 8, 16):
            mu = raw[: 360 * i].mean(0)
            reduced = ridge(scale(raw[: 360 * i], mu), y1[: 360 * i])
            rec["shots"][str(i)] = metrics(y[v:], apply(scale(raw[v:], mu), reduced))["fg_miou"]
    return rec


def main():
    out = {}
    for arm in ("syn", "rand", "rand2", "rand3", "dinosyn"):
        out[arm] = {}
        for layer in ["DINO"] if arm == "dinosyn" else LAYERS if arm == "syn" else LAYERS[1:]:
            m = test(
                arm,
                layer,
                arm in ("syn", "rand", "dinosyn") and layer in ("RGB", "P", "L4", "L8", "L12", "L16", "DINO"),
            )
            out[arm][layer] = m
            print(arm, layer, m["test"]["fg_miou"], flush=True)
            save("probes.json", out)
    # Select a layer by validation only. Controls evaluated at that same depth.
    choice = max(LAYERS[3:], key=lambda k: out["syn"][k]["dev"]["fg_miou"])
    save("choice.json", dict(layer=choice, criterion="maximum synthetic dev foreground macro IoU L1..L16"))


if __name__ == "__main__":
    main()
