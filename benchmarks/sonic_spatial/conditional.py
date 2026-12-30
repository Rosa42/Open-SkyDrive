"""Diagnostic with external boxes and closed words. Never imported by inference."""

import json
from time import perf_counter

import numpy as np
from capture_maps import RESULTS, OLD, SIZES, AUG, affine, read, save, load, quant
from tower import HERE, Tower, region, unit, elapsed

FIXTURE = json.loads((HERE / "evaluation/conditional.json").read_text(encoding="utf8"))


def score(ref, query, known):
    sim = query @ ref.T
    choice = sim.argmax(1)
    gap = -np.diff(np.sort(sim, axis=1)[:, [-1, -2]]).ravel()
    return dict(
        hits=int((choice[:known] == np.arange(known)).sum()),
        n=known,
        top1=choice.tolist(),
        gap=gap.round(5).tolist(),
        scores=sim.round(5).tolist(),
    )


def evaluate(z, menus):
    ref, test, level = z[:8], z[8:16], z[16:]
    targets = {"prototype": ref}
    if z.shape[1] == 768:
        targets.update(menus)
    return {method: {"later": score(menu, test, 8), "level": score(menu, level, 5)} for method, menu in targets.items()}


def geometry(key, f, transform, boxes):
    out = {}
    for variant in AUG:
        other, tr = load(key + "_" + variant)
        if variant == "edit":
            equal = np.all(other["RGB"] == f["RGB"], axis=-1)
            pooled = equal.reshape(equal.shape[0] // 3, 3, equal.shape[1] // 3, 3).all((1, 3))
            out[variant] = {}
            for name, x in f.items():
                if name == "Global":
                    continue
                mask = equal if x.shape[:2] == equal.shape else pooled
                u = x[mask]
                v = other[name][mask]
                diff = np.linalg.norm(u - v, axis=1) / np.maximum(1e-8, np.linalg.norm(u, axis=1))
                out[variant][name] = dict(
                    unchanged_pixels=len(u),
                    changed_features=int((diff > 1e-5).sum()),
                    relative_l2_p50_p95_max=np.percentile(diff, [50, 95, 100]).tolist(),
                )
            continue
        mat = affine(variant, read(key).shape)
        dst = []
        for l, t, r, b in boxes:
            xy = np.array([[l, t, 1], [r, t, 1], [l, b, 1], [r, b, 1]]) @ mat.T
            dst.append([*xy.min(0), *xy.max(0)])
        out[variant] = {}
        for name in f:
            a = region(f, name, boxes, transform)
            b = region(other, name, dst, tr)
            out[variant][name] = (a * b).sum(1).round(6).tolist()
    return out


def aligned(f, boxes, tr):
    # 3x3 bilinear samples per ROI, cell centres at (i+.5,j+.5).
    sx, sy, px, py = tr
    h, w, c = f.shape
    z = []
    for l, t, r, b in boxes:
        q = (np.arange(3) + 0.5) / 3
        x = np.clip(((l + (r - l) * q) * sx + px) / 16 - 0.5, 0, w - 1)
        y = np.clip(((t + (b - t) * q) * sy + py) / 16 - 0.5, 0, h - 1)
        wx = np.maximum(0, 1 - abs(x[:, None] - np.arange(w))).mean(0)
        wy = np.maximum(0, 1 - abs(y[:, None] - np.arange(h))).mean(0)
        z.append(np.outer(wy, wx).ravel())
    return unit(np.asarray(z, dtype=np.float32) @ f.reshape(-1, c))


def run():
    net = Tower(SIZES["tiny"])
    t = perf_counter()
    menus = {lang: net.text(FIXTURE[lang]) for lang in ("en", "zh")}
    out = dict(menu_ms=elapsed(t), results={}, stability={}, timings={})
    crops = []
    cost = []
    for key in OLD:
        im = read(key)
        for l, t, r, b in FIXTURE["boxes"][key]:
            feats, _, m = net.forward(im[t:b, l:r])
            crops.append(feats["Global"][0])
            cost.append(m["total"])
    out["crops"] = evaluate(np.stack(crops), menus)
    out["crop_ms"] = dict(raw=cost, **quant(cost))
    for mode in SIZES:
        vectors = {}
        rows = []
        for key in OLD:
            f, tr = load(key, mode)
            boxes = FIXTURE["boxes"][key]
            if mode == "main" and key in OLD[2:4]:
                out["stability"][key] = geometry(key, f, tr, boxes)
            ms = {"key": key, "n": len(boxes)}
            for name in [*f, "Align16", "Short1", "Short4"]:
                t = perf_counter()
                if name == "Align16":
                    vec = aligned(f["L16"], boxes, tr)
                elif name.startswith("Short"):
                    vec = net.repool(f, boxes, tr, 1 if name == "Short1" else 2)
                else:
                    vec = region(f, name, boxes, tr)
                ms[name] = elapsed(t)
                vectors.setdefault(name, []).append(vec)
            rows.append(ms)
        out["timings"][mode] = rows
        out["results"][mode] = {k: evaluate(np.vstack(v), menus) for k, v in vectors.items()}
        print(
            mode,
            {
                k: [(m, d["later"]["hits"], d["level"]["hits"]) for m, d in scores.items()]
                for k, scores in out["results"][mode].items()
            },
            flush=True,
        )
        save(RESULTS / "conditional.json", out)


if __name__ == "__main__":
    run()
