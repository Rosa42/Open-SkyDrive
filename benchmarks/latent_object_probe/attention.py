"""Attention rollout without CLS: use uniform output weights. Extra, coarse-grid sanity check."""

from lab import np, cv, ASSETS, KEYS, EXTRA, session, canvas, image, pixels, save, perf_counter, timing
from encoder import verify, BASE, small_grid
from discover import nms, match
import onnx

SIZE = (384, 240)


def make():
    verify(ASSETS)
    m = onnx.load_from_string(small_grid(ASSETS / BASE / "desktop-vision-native34-960x672.onnx", *SIZE))
    g = m.graph
    layers = [n.output[0] for n in g.node if n.op_type == "Softmax"]
    assert len(layers) == 16
    del g.output[:]
    for i, name in enumerate(layers):
        out = f"headmean_{i + 1}"
        if next(p.version for p in m.opset_import if not p.domain) >= 18:
            axis = out + "_axis"
            g.initializer.append(onnx.numpy_helper.from_array(np.int64([1]), axis))
            g.node.append(onnx.helper.make_node("ReduceMean", [name, axis], [out], keepdims=0))
        else:
            g.node.append(onnx.helper.make_node("ReduceMean", [name], [out], axes=[1], keepdims=0))
        g.output.append(onnx.helper.make_tensor_value_info(out, onnx.TensorProto.FLOAT, [1, 360, 360]))
    onnx.checker.check_model(m)
    return session(m.SerializeToString(), 3)


def rollout(weights):
    z = np.full(360, 1 / 360, np.float32)
    for a in weights[::-1]:
        np.testing.assert_allclose(a[0].sum(-1), 1.0, atol=0.0001)
        z = 0.5 * (z + z @ a[0])
    return z.reshape(15, 24)


def boxes(z):
    rows = []
    for q in (65, 80, 90, 95):
        n, labels, stats, _ = cv.connectedComponentsWithStats(
            (z > np.percentile(z, q)).astype(np.uint8), connectivity=4
        )
        for j in range(1, n):
            x, y, w, h, count = stats[j]
            if count >= 2 and w * h < 0.44 * z.size:
                box = np.rint(np.array([x, y, x + w, y + h]) * 16 / 0.3).astype(int)
                rows.append((z[labels == j].mean() * count**0.2, box))
    return nms(rows)


def main():
    s = make()
    rows = {}
    for k in KEYS + EXTRA:
        if k in ("blank", "shift", "A1-0", "A1-235", "R-0x"):
            continue
        data = pixels(canvas(image(k), SIZE)[0])
        t = perf_counter()
        ws = s.run(None, {"pixel_values": data})
        z = rollout(ws)
        pred = boxes(z)
        rows[k] = dict(pred=pred, ms=timing(t), map=z)
        print(k, len(pred), flush=True)
    from annotations import prior, BOXES

    ann = prior()
    for k, row in rows.items():
        gt = [o["box"] for o in ann[k]] if k in ann else BOXES[k]["fish"]
        row["hits"] = match(gt, row["pred"])
    save("attention.json", rows)


if __name__ == "__main__":
    main()
