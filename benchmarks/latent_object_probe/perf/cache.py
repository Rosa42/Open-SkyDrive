"""Estimate the cost and error of skipping visually unchanged tokens in a ViT."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from vision import (
    DATA,
    GRAPH,
    PROC,
    SIZE,
    cv,
    expose,
    image,
    metadata,
    ms,
    np,
    onnx,
    prefix,
    save,
    session,
    small_grid,
    summarize,
    tap,
    unit,
)
from early import SOURCES, encode

DEPTHS = (0, 1, 4, 8)
# (start, manual query XY on the first source frame)
STREAMS = {"A1": (330, (299, 414)), "E3": (230, (979, 274))}


def sparse_graph(source, size=SIZE):
    """Retain absolute positions and RoPE for selected rows. Attention sees only those rows."""
    model = onnx.load_from_string(source)
    g = model.graph
    count = size[0] * size[1] // 256
    del g.value_info[:]
    for arg in [g.input[0], *g.output]:
        arg.type.tensor_type.shape.dim[1].dim_param = "selected"
    g.input.append(onnx.helper.make_tensor_value_info("indices", onnx.TensorProto.INT64, ["selected"]))
    gathers = []
    for w in g.initializer:
        if len(w.dims) == 3 and w.dims[1] == count:
            old = w.name
            w.name = old + "_full"
            gathers.append(onnx.helper.make_node("Gather", [w.name, "indices"], [old], axis=1))
    # prefix() prunes the validity mask used only by the pooler.
    if {n.output[0] for n in gathers} != {
        "/patch_embedder/Where_output_0",
        "/rotary_emb/Concat_output_0",
        "/rotary_emb/Concat_1_output_0",
    }:
        raise ValueError(f"Unexpected positional tables {[n.output[0] for n in gathers]}")
    for node in gathers:
        g.node.insert(0, node)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def foreground(crop, task):
    if task == "A1":
        b, g, r = cv.split(crop)
        return (r > 120) & (cv.subtract(r, g) > 45) & (cv.subtract(r, b) > 45)
    return cv.cvtColor(crop, cv.COLOR_BGR2GRAY) > 145


def fraction(mask):
    return cv.resize(mask.astype(np.float32), (SIZE[0] // 16, SIZE[1] // 16), interpolation=cv.INTER_AREA).ravel()


def retrieval(z, q):
    return np.stack([unit(x) @ v for x, v in zip(z, q, strict=True)])


def average_precision(scores, labels):
    if not labels.any():
        return None
    actual = labels[np.argsort(-scores, kind="stable")]
    return round(float((np.cumsum(actual) / np.arange(1, len(labels) + 1))[actual].mean()), 6)


def evaluate(fresh, candidate, base, fixed, scores, labels, changed, active):
    abs_error = np.max(np.abs(fresh - candidate), axis=1)
    peak = int(scores.argmax())
    return dict(
        max_abs=round(float(abs_error.max()), 7),
        max_clean_abs=round(float(abs_error[~changed].max(initial=0)), 7),
        clean_drift=int((abs_error[~changed] > 1e-5).sum()),
        rel_l2=round(float(np.linalg.norm(candidate - fresh) / np.linalg.norm(fresh)), 7),
        ap=average_precision(scores, labels),
        top1=peak,
        hit=bool(labels[peak]),
        peak_changed=bool(fixed.argmax() != peak),
        motion_hit=bool(active[np.linalg.norm(candidate - base, axis=1).argmax()]) if active.any() else None,
    )


def first_pass(task, frame_count, dense, sparse):
    start, (qx, qy) = STREAMS[task]
    (x, y, w, h), _ = SOURCES[task]
    q = (qy - y) * (SIZE[1] // 16) // h * (SIZE[0] // 16) + (qx - x) * (SIZE[0] // 16) // w
    log = json.loads((DATA / task / "frames.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    rows = []
    names = [tap(d) for d in DEPTHS]
    for i in range(start, start + frame_count):
        crop = image(task, i)[y : y + h, x : x + w].copy()
        digest.update(crop)
        if log[i]["i"] != i:
            raise ValueError("frame index mismatch")
        fg = foreground(crop, task)
        labels = fraction(fg) >= 0.25
        tic = perf_counter()
        rgb = encode(crop, SIZE, None)
        fresh = [v[0] for v in dense.run(names, {"pixel_values": rgb[None]})]
        if i == start:
            if not labels[q]:
                raise ValueError("query not on the designated foreground proxy")
            query = [unit(z[q]) for z in fresh]
            check = sparse.run(names, {"pixel_values": rgb[None], "indices": np.arange(len(rgb), dtype=np.int64)})
            for a, b in zip(fresh, check, strict=True):
                np.testing.assert_allclose(a, b[0], atol=5e-4, rtol=5e-4)
            stale = old = fresh
            previous = rgb
            previous_fg = fg
            continue
        target = retrieval(fresh, query)
        cost = ms(tic)
        tic = perf_counter()
        x_now = encode(crop, SIZE, None)
        dirty = np.any(x_now != previous, axis=1)
        ids = np.flatnonzero(dirty).astype(np.int64)
        approx = [z.copy() for z in stale]
        if len(ids):
            partial = sparse.run(names, {"pixel_values": x_now[None, ids], "indices": ids})
            for z, p in zip(approx, partial, strict=True):
                z[ids] = p[0]
        predicted = retrieval(approx, query)
        sparse_cost = ms(tic)
        # Counterfactual: give the cache exact dirty rows, no speed claim.
        oracle = [np.where(dirty[:, None], a, b) for a, b in zip(fresh, old, strict=True)]
        active = fraction(fg != previous_fg) >= 0.005
        row = dict(
            i=i,
            gap_ms=round(log[i]["arrival_ms"] - log[i - 1]["arrival_ms"], 3),
            selected=len(ids),
            clean=int((~dirty).sum()),
            positive=int(labels.sum()),
            dense_ms=cost,
            sparse_ms=sparse_cost,
            layers={},
        )
        for j, d in enumerate(DEPTHS):
            layer = {}
            for method, feat, prior, scores in (
                ("full", fresh[j], old[j], target[j]),
                ("oracle", oracle[j], old[j], unit(oracle[j]) @ query[j]),
                ("sparse", approx[j], stale[j], predicted[j]),
            ):
                layer[method] = evaluate(fresh[j], feat, prior, target[j], scores, labels, dirty, active)
            row["layers"][str(d)] = layer
        rows.append(row)
        if row["layers"]["0"]["sparse"]["max_abs"] > 1e-4:
            raise ValueError("P should be pointwise")
        previous = x_now
        previous_fg = fg
        stale = approx
        old = fresh
    return dict(
        start=start,
        query_xy=[qx, qy],
        patch=q,
        roi_xywh=[x, y, w, h],
        bgr_sha256=digest.hexdigest(),
        summary=aggregate(rows),
        rows=rows,
    )


def aggregate(rows):
    summary = {k: summarize([r[k] for r in rows]) for k in ("dense_ms", "sparse_ms", "selected", "gap_ms")}
    summary["clean_rows"] = sum(r["clean"] for r in rows)
    for depth in DEPTHS:
        block = {}
        for name in ("full", "oracle", "sparse"):
            data = [r["layers"][str(depth)][name] for r in rows]
            ap = [r["ap"] for r in data if r["ap"] is not None]
            motion = [r["motion_hit"] for r in data if r["motion_hit"] is not None]
            block[name] = dict(
                max_abs=max(r["max_abs"] for r in data),
                max_clean_abs=max(r["max_clean_abs"] for r in data),
                clean_drift=sum(r["clean_drift"] for r in data),
                rel_l2=summarize([r["rel_l2"] for r in data]),
                ap_n=len(ap),
                mean_ap=round(float(np.mean(ap)), 5) if ap else None,
                changed=sum(r["peak_changed"] for r in data),
                hits=sum(r["hit"] for r in data),
                motion_n=len(motion),
                motion_hits=sum(motion),
            )
        summary[f"L{depth}"] = block
    return summary


def benchmark(n):
    out = metadata()
    out.update(size=SIZE, depths=DEPTHS)
    source = expose(prefix(small_grid(GRAPH, *SIZE), max(DEPTHS), SIZE), DEPTHS)
    dense = session(source)
    sparse = session(sparse_graph(source))
    for task in STREAMS:
        out[task] = first_pass(task, n, dense, sparse)
        print(task, out[task]["summary"]["dense_ms"], out[task]["summary"]["sparse_ms"], flush=True)
    out["peak_mib"] = round(PROC.memory_info().peak_wset / 2**20, 2)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    save(args.output, benchmark(3 if args.short else 37))
