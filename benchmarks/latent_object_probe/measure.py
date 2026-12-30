"""Point retrieval on held frames, positional controls and distribution diagnostics."""

from lab import OUT, MAPS, np, coverage, grid, save, load, unit
from annotations import QUERIES, CROSS, BOXES


def ap(truth, score):
    """Step AP with tied scores grouped. No positives is undefined, not 0."""
    truth = np.asarray(truth, bool).ravel()
    score = np.asarray(score).ravel()
    if truth.size != score.size or not np.isfinite(score).all():
        raise ValueError("invalid scores")
    if not truth.any():
        return None
    ix = np.argsort(-score, kind="stable")
    stop = np.flatnonzero(np.r_[np.diff(score[ix]) != 0, True])
    tp = truth[ix].cumsum()[stop]
    return float(np.diff(np.r_[0, tp]) @ (tp / (stop + 1)) / tp[-1])


def target(z, xy, bb):
    step = 16 if z.shape[0] == 42 else 48
    areas = coverage(z.shape, xy, bb, step)
    # Include a cell at least half covered OR the single best cell for a small object.
    mask = areas >= 0.5
    for m, a in zip(mask, areas, strict=True):
        if not m.any():
            if a.max() <= 0:
                raise ValueError("outside frame")
            m.flat[a.argmax()] = True
    return mask


def cell(z, xy, point):
    step = 16 if z.shape[0] == 42 else 48
    return tuple(np.floor((np.asarray(point) * xy[:2] + xy[2:]) / step).astype(int)[::-1])


def visible(z, xy):
    p = grid(z.shape, xy, 16 if z.shape[0] == 42 else 48)
    return (p[:, :, 1] >= 0) & (p[:, :, 1] < 800)


def heat(key, layer, coord, dest, arm="real", center=False):
    q = load(key, layer, arm)
    xy = load(key, "xy", arm)
    z = load(dest, layer, arm)
    p = cell(q, xy, coord)
    if center:
        q = q - q.mean((0, 1))
        z = z - z.mean((0, 1))
    return (unit(z) @ unit(q[p])), p


def scoremap(z, xy, m, boxes, exclude=None):
    valid = visible(z, xy)
    if exclude is not None:
        valid[exclude] = False
    gold = target(z, xy, boxes)
    pos = gold.any(0)
    best = np.unravel_index(np.argmax(np.where(valid, m, -np.inf)), valid.shape)
    return dict(
        ap=ap(pos[valid], m[valid]),
        top=bool(pos[best]),
        yx=best,
        peak=m[best],
        positives=int(pos[valid].sum()),
        n=int(valid.sum()),
        best_ranks=[
            int(np.count_nonzero(m[valid] > m[a & valid].max()) + 1) if (a & valid).any() else None for a in gold
        ],
    )


def retrieval(arm, layers):
    result = []
    for label, key, point, dest in QUERIES + CROSS:
        row = dict(label=label, source=key, point=point, dest=dest, layers={})
        for layer in layers:
            z = load(dest, layer, arm)
            xy = load(dest, "xy", arm)
            m, ij = heat(key, layer, point, dest, arm)
            rec = scoremap(z, xy, m, BOXES[dest][label])
            rec["query_yx"] = ij
            mc, _ = heat(key, layer, point, dest, arm, True)
            rec["centered_ap"] = scoremap(z, xy, mc, BOXES[dest][label])["ap"]
            if label == "fish":
                rec["max_by_region"] = {
                    k: [float(m[b].max()) for b in target(z, xy, v)] for k, v in BOXES[dest].items()
                }
                rec["hud_rank"] = 1 + int((m[visible(z, xy)] > rec["max_by_region"]["hud"][0]).sum())
            # Remove every patch touching the query instance. If it was the only object, no recall claim.
            b = BOXES[key][label]
            src = load(key, layer, arm)
            tr = load(key, "xy", arm)
            ids = [i for i, (a, t, c, d) in enumerate(b) if a <= point[0] < c and t <= point[1] < d]
            if len(ids) != 1:
                raise ValueError((key, point))
            own = ids[0]
            ownmask = coverage(src.shape, tr, [b[own]], 16 if src.shape[0] == 42 else 48)[0] > 0
            same = unit(src) @ unit(src[ij])
            if len(b) > 1:
                rec["others"] = scoremap(src, tr, same, b[:own] + b[own + 1 :], ownmask)
            if label == "fish":
                hud = target(src, tr, BOXES[key]["hud"])[0]
                rec["same_hud"] = float(same[hud].max())
                rec["same_hud_rank"] = int(1 + (same[visible(src, tr) & ~ownmask] > same[hud].max()).sum())
            row["layers"][layer] = rec
        result.append(row)
    return result


def histsets(z, xy):
    a = BOXES["R-0"]
    flat = unit(z).reshape(-1, z.shape[-1])
    dist = {"inside": [], "same_class": [], "different": [], "outside": []}
    domain = visible(z, xy).ravel()
    mats = [target(z, xy, a[k]).reshape(len(a[k]), -1) for k in ("fish", "penguin", "ice platform", "button", "text")]
    bg = domain & ~np.vstack(mats).any(0)
    for k, ms in enumerate(mats):
        for i, m in enumerate(ms):
            ids = np.flatnonzero(m)
            if len(ids) > 1:
                vals = (flat[ids] @ flat[ids].T)[np.triu_indices(len(ids), 1)]
                dist["inside"].extend(vals)
            for name, rest in [
                ("same_class", ms[i + 1 :]),
                ("different", np.vstack([q for j, q in enumerate(mats) if j != k])),
                ("outside", [bg]),
            ]:
                if len(rest):
                    sel = np.asarray(rest).any(0) & ~m
                    vals = (flat[ids] @ flat[sel].T).ravel()
                    dist[name].extend(vals)
    return {
        k: dict(
            n=len(a),
            bins=np.histogram(a, bins=50, range=(-1.00001, 1.00001))[0],
            q10_50_90=np.percentile(a, [10, 50, 90]) if a else None,
        )
        for k, a in dist.items()
    }


def pca(z, valid):
    a = z[valid].astype(np.float64)
    mu = a.mean(0)
    a -= mu
    e, v = np.linalg.eigh(a.T @ a)
    e = np.maximum(e[::-1], 0)
    p = e[e > 0] / e.sum()
    # Stabilize the sign for display, components are independently fitted for each map.
    v = v[:, -3:][:, ::-1]
    v *= np.sign(v[np.argmax(abs(v), axis=0), np.arange(3)])
    return (z - mu) @ v, dict(
        effective_rank=np.exp(-np.dot(p, np.log(p))), pc1=p[0], pc3=p[:3].sum(), pc10=p[:10].sum()
    )


def diagnostics():
    from scipy.stats import spearmanr

    out = {}
    xy = load("R-0", "xy")
    for layer in MAPS + ["Global"]:
        z = load("R-0", layer)
        norm = np.linalg.norm(z, axis=-1)
        row = dict(
            shape=z.shape,
            bytes=z.nbytes,
            min=float(z.min()),
            max=float(z.max()),
            mean=float(z.mean()),
            std=float(z.std()),
            norm_q=np.percentile(norm, [1, 50, 99]),
        )
        out[layer] = row
        if layer == "Global":
            continue
        valid = visible(z, xy)
        _, stats = pca(z, valid)
        row.update(stats)
        row["pairs"] = histsets(z, xy)
        blank = load("blank", layer)
        row["blank_spatial_rms"] = np.sqrt(blank[valid].var(axis=0).mean())
        row["scene_spatial_rms"] = np.sqrt(z[valid].var(axis=0).mean())
        step = 16 if z.shape[0] == 42 else 48
        dy, dx = -48 // step, 96 // step
        p = grid(z.shape, xy, step)
        sub = valid & (p[:, :, 1] > 96) & (p[:, :, 0] < 1110)
        moved = unit(load("shift", layer))
        same = (unit(z) * moved).sum(-1)
        aligned = (unit(z) * np.roll(moved, (-dy, -dx), axis=(0, 1))).sum(-1)
        row["translation"] = dict(
            same_xy=same[sub].mean(), same_content=aligned[sub].mean(), win=(aligned[sub] > same[sub]).mean()
        )
        rgb = load("R-0", "RGB")
        if step == 48:
            rgb = rgb.reshape(14, 3, 20, 3, -1).transpose(0, 2, 1, 3, 4).reshape(14, 20, -1)
        texture = rgb.reshape(*rgb.shape[:2], -1, 3).std(2).mean(-1)
        row["texture_norm_spearman"] = spearmanr(texture[valid], norm[valid]).statistic
        # Box transition proxy. A partial label set is not a contour mask.
        ids = np.zeros(z.shape[:2], int)
        for j, m in enumerate(target(z, xy, [b for v in BOXES["R-0"].values() for b in v]), 1):
            ids[m] = j
        flags, dist = [], []
        for axis in [0, 1]:
            sl = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
            use = (valid & np.roll(valid, 1, axis))[sl]
            flags.extend((np.diff(ids, axis=axis) != 0)[use])
            dist.extend((np.linalg.norm(np.diff(unit(z), axis=axis), axis=-1))[use])
        row["box_edge_ap"] = ap(flags, dist)
        row["edge_prior"] = float(np.mean(flags))
        print(layer, round(row["effective_rank"], 1), flush=True)
    save("layers.json", out)


def main():
    diagnostics()
    save("query.json", retrieval("real", MAPS))
    if (OUT / "dino.json").exists():
        save("dino-query.json", retrieval("dino", ["DINO"]))


if __name__ == "__main__":
    main()
