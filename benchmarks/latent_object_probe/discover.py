"""Pixel-only anonymous proposals. No query, label menu, ROI, training or supplied K per image."""

from lab import KEYS, EXTRA, HERE, OUT, cv, np, perf_counter, timing, load, save, read_json, unit, grid
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    a = np.asarray(a, float).reshape(-1, 1, 4)
    b = np.asarray(b, float).reshape(1, -1, 4)
    wh = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    area_a = (a[..., 2:] - a[..., :2]).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).prod(-1)
    inter = wh.clip(min=0).prod(-1)
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def match(a, b, threshold=0.5):
    """First maximize cardinality above the IoU threshold, then overlap."""
    d = iou(a, b)
    r, c = linear_sum_assignment(-(d + (min(d.shape) + 1) * (d >= threshold)))
    return [(int(i), int(j), round(float(d[i, j]), 4)) for i, j in zip(r, c, strict=True) if d[i, j] >= threshold]


def nms(rows):
    if not rows:
        return []
    rows = sorted(rows, key=lambda r: -r[0])
    b = np.array([r[1] for r in rows])
    valid = np.ones(len(b), bool)
    out = []
    for i in range(len(b)):
        if valid[i]:
            out.append(b[i].tolist())
            if len(out) == 32:
                break
            valid &= iou(b[i], b)[0] <= 0.65
    return out


def kmeans(x, k):
    cv.setRNGSeed(41)
    return cv.kmeans(np.ascontiguousarray(x, np.float32), k, None, (3, 30, 0.0001), 2, cv.KMEANS_PP_CENTERS)[1].ravel()


def density(sim, threshold=0.76, min_pts=5):
    """DBSCAN via connected components of core points. Attach border to first adjacent core."""
    near = sim >= threshold
    core = near.sum(1) >= min_pts
    out = np.full(len(sim), -1, int)
    if core.any():
        graph = coo_matrix(near[core][:, core])
        out[core] = connected_components(graph, directed=False)[1]
        border = ~core & near[:, core].any(1)
        out[border] = out[core][near[border][:, core].argmax(1)]
    return out


def partitions(m):
    # Adaptations on residuals, NOT reproductions of LOST / TokenCut using DINO keys.
    x = m.reshape(-1, m.shape[2])
    sim = x @ x.T
    yield "kmeans", kmeans(x, 10)
    yield "dbscan", density(sim)
    degree = (sim > 0).sum(1)
    seed = degree.argmin()
    support = (degree <= np.percentile(degree, 5)) & (sim[seed] > 0)
    yield "lost_variant", (sim[support].sum(0) > 0).astype(int)
    edge = np.where(sim > 0.2, np.float32(1), np.float32(1e-5))
    scale = 1 / np.sqrt(edge.sum(1))
    edge *= scale[:, None] * scale[None, :]
    # LA on normalized adjacency, second-largest eigenvector = NCut relaxation.
    w, u = eigsh(edge, k=6, which="LA", tol=1e-4, v0=np.random.default_rng(1).normal(size=len(x)))
    u = u[:, np.argsort(-w)]
    v = u[:, 1] * scale
    side = v >= v.mean()
    if side.sum() > len(side) // 2:
        side = ~side
    yield "ncut_variant", side.astype(int)
    yield "spectral", kmeans(unit(u), 8)


def components(f, xy, full=True):
    """4-neighbour spatial constraint; candidate score uses boundary contrast, size and fill."""
    p = grid(f.shape, xy)
    ys = np.flatnonzero((p[:, 0, 1] >= 0) & (p[:, 0, 1] < 800))
    x = f[ys]
    h, w, d = x.shape
    x = unit(x - x.mean((0, 1)))
    ids = np.arange(h * w).reshape(h, w)
    a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
    b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
    flat = x.reshape(-1, d)
    dist = 1 - np.einsum("ij,ij->i", flat[a], flat[b])

    def labels(keep):
        g = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(h * w, h * w))
        return connected_components(g, directed=False)[1]

    def rects(labs, allowed=None):
        boundary = labs[a] != labs[b]
        borders = np.r_[labs[a[boundary]], labs[b[boundary]]]
        count = np.bincount(labs)
        strength = np.bincount(borders, np.tile(dist[boundary], 2), minlength=len(count)) / np.maximum(
            1, np.bincount(borders, minlength=len(count))
        )
        out = []
        for k in np.flatnonzero((count >= 2) & (count < 0.42 * h * w)):
            ix = np.flatnonzero(labs == k)
            if allowed is not None and not allowed[ix[0]]:
                continue
            v, u = np.divmod(ix, w)
            x0, y0, x1, y1 = u.min(), v.min(), u.max() + 1, v.max() + 1
            area = (x1 - x0) * (y1 - y0)
            fill = len(ix) / area
            if area > 0.44 * h * w or fill < 0.30:
                continue
            box = (np.array([x0, y0 + ys[0], x1, y1 + ys[0]]) * 16 - np.tile(xy[2:], 2)) / np.tile(xy[:2], 2)
            box = np.clip(box.round(), 0, [1280, 800, 1280, 800]).astype(int)
            out.append((strength[k] * np.sqrt(fill) * count[k] ** 0.2, box))
        return out

    rows = []
    for q in (25, 45, 65, 80):
        rows.extend(rects(labels(dist <= np.percentile(dist, q))))
    yield "graph", nms(rows)
    if full:
        for meth, lab in partitions(x):
            keep = lab >= 0
            if meth in ("lost_variant", "ncut_variant"):
                keep = lab > 0
            yield meth, nms(rects(labels(lab[a] == lab[b]), keep))


def pyramid(f):
    h, w, d = f.shape
    # Adjacent-resolution pooling from the SAME forward pass.
    base = f.reshape(h // 2, 2, w // 2, 2, d).mean((1, 3))
    lifted = np.repeat(np.repeat(base, 2, axis=0), 2, axis=1)
    return unit(f - f.mean((0, 1))) + unit(lifted - lifted.mean((0, 1)))


def run(keys):
    boxes = {}
    stats = {}
    for key in keys:
        by = {}
        stats[key] = {}
        for arm, layer in [
            ("real", "RGB"),
            ("real", "P"),
            ("real", "L4"),
            ("real", "L8"),
            ("real", "L12"),
            ("real", "L16"),
            ("dino", "DINO"),
        ]:
            f = load(key, layer, arm)
            xy = load(key, "xy", arm)
            start = perf_counter()
            for method, proposals in components(f, xy, layer in ("L8", "RGB", "DINO")):
                by[layer + "/" + method] = proposals
            stats[key][layer] = timing(start)
            if layer in ("L8", "DINO"):
                by[layer + "/multiscale"] = next(components(pyramid(f), xy, False))[1]
        boxes[key] = by
        print(key, len(by), flush=True)
    save("proposals.json", boxes)
    save("proposal-ms.json", stats)


def score():
    from annotations import prior, BOXES

    ann = prior()
    boxes = read_json(OUT / "proposals.json")
    # Re-score prior detector output using identical matching. It was trained with labels.
    previous = read_json(HERE.parent / "sonic_spatial/external/results.json")
    for r in previous["frames"]:
        key = r["scene"] + "-" + str(int(r["file"][:-4]))
        if key not in ann or len(r["pred"]) > 32:
            raise ValueError(key)
        boxes[key]["YOLOE/.01"] = [p["box"] for p in r["pred"]]
        boxes[key]["YOLOE/.25"] = [p["box"] for p in r["pred"] if p["score"] >= 0.25]
    output = {}
    for method in boxes["A1-335"]:
        rec = {}
        total = {}
        for key, obj in ann.items():
            pred = boxes[key][method]
            gt = [b["box"] for b in obj]
            idx = match(gt, pred)
            chosen = {i for i, _, _ in idx}
            rec[key] = dict(hits=idx, miss=[o["id"] for j, o in enumerate(obj) if j not in chosen], proposals=len(pred))
            split = "B1" if key.startswith("B1") else "dev"
            for group in ["all", split, "scene_" + key[:2]]:
                entry = total.setdefault(group, [0, 0, 0, 0])
                entry[0] += len(chosen)
                entry[1] += len(obj)
                entry[2] += len(pred)
                entry[3] += len(match(gt, pred[:8]))
            for j, o in enumerate(obj):
                l, t, r, b = o["box"]
                names = ["class_" + o["label"]]
                if (r - l) * (b - t) < 4096:
                    names.append("small")
                for group in names:
                    entry = total.setdefault(group, [0, 0])
                    entry[0] += j in chosen
                    entry[1] += 1
        if not method.startswith("YOLO"):
            for key in ("R-0", "R-477", "R-523"):
                bb = BOXES[key]["fish"]
                total[key] = [len(match(bb, boxes[key][method])), len(bb), len(boxes[key][method])]
        output[method] = dict(totals=total, frames=rec)
    save("discovery.json", output)


if __name__ == "__main__":
    run([k for k in KEYS + EXTRA if k not in ("A1-235", "A1-0", "R-0x", "blank", "shift")])
    score()
