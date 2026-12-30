"""Predict projected L4 with a small residual model. Commands are synthetic and known."""

from time import perf_counter
import json

from extract import PRED_SPLITS, TAPS, cli, features
from stimuli import predictive
import cv2 as cv
import numpy as np

DIM, HIDDEN = 16, 64
COLUMNS = slice(1, -1)


def make_data(folder, seeds, fault, projection):
    rows, actions, flows = [], [], []
    for seed in seeds:
        images, action = predictive(seed, fault=fault)
        z = np.stack([features(folder, im)[TAPS.index(4)] @ projection for im in images])
        rows.append(z)
        actions.append(action / 16)
        # Backward flow from current to previous, sampled as a constant-speed extrapolator.
        old, now = [cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in images[:2]]
        flow = cv.calcOpticalFlowFarneback(now, old, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        flows.append(cv.resize(flow, (12, 6), interpolation=cv.INTER_AREA) / 16)
    return np.stack(rows), np.asarray(actions, np.float32), np.stack(flows)


def samples(z, actions, use_action):
    first, current, actual = z.transpose(1, 0, 2, 3, 4)
    candidates = [u[:, :, c : c + 10] for u in (first, current) for c in range(3)]
    a = np.broadcast_to(actions[:, None, None, None], (*candidates[0].shape[:-1], 1))
    x = np.concatenate([*candidates, a if use_action else np.zeros_like(a)], -1)
    y = (actual - current)[:, :, COLUMNS]
    return x.reshape(-1, x.shape[-1]), y.reshape(-1, DIM)


def forward(x, weights):
    w, b, u, c = weights
    return np.tanh(x @ w + b) @ u + c


def fit(x, y):
    start = perf_counter()
    rng = np.random.default_rng(997)

    def init(r, c):
        return rng.standard_normal((r, c), dtype=np.float32) / np.float32(r**0.5)

    params = [init(x.shape[1], HIDDEN), np.zeros(HIDDEN, np.float32), init(HIDDEN, DIM), np.zeros(DIM, np.float32)]
    m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    t = 0
    for _ in range(80):
        for ids in np.array_split(rng.permutation(len(x)), 6):
            t += 1
            w, b, u, c = params
            h = np.tanh(x[ids] @ w + b)
            e = (h @ u + c - y[ids]) / len(ids)
            g = (e @ u.T) * (1 - h * h)
            gradients = [x[ids].T @ g, g.sum(0), h.T @ e, e.sum(0)]
            for i, grad in enumerate(gradients):
                m[i] = 0.9 * m[i] + 0.1 * grad
                v[i] = 0.999 * v[i] + 0.001 * grad**2
                params[i] -= 0.005 * (m[i] / (1 - 0.9**t)) / ((v[i] / (1 - 0.999**t)) ** 0.5 + 1e-8)
    elapsed = (perf_counter() - start) * 1000
    times = []
    for _ in range(100):
        tic = perf_counter()
        forward(x[:60], params)
        times.append((perf_counter() - tic) * 1000)
    return params, {
        "n_params": sum(p.size for p in params),
        "fit_ms": elapsed,
        "forward_p50_p95_p99_ms": np.percentile(times, [50, 95, 99]).tolist(),
    }


def errors(z, action, flow, models):
    old, now, truth = z.transpose(1, 0, 2, 3, 4)
    xy = np.stack(np.meshgrid(np.arange(12), np.arange(6)), axis=-1).astype(np.float32)
    shifted = np.stack(
        [
            cv.remap(item, xy + f, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            for item, f in zip(now, flow, strict=True)
        ]
    )
    commanded = np.stack([np.roll(item, int(dx), axis=1) for item, dx in zip(now, action, strict=True)])
    pred = {"constant": now, "velocity": 2 * now - old, "flow": shifted, "command_warp": commanded}
    pred = {k: v[:, :, COLUMNS] for k, v in pred.items()}
    for name, model in models.items():
        x, _ = samples(z, action, name == "mlp_action")
        pred[name] = pred["constant"] + forward(x, model).reshape(pred["constant"].shape)
    return {k: np.mean((v - truth[:, :, COLUMNS]) ** 2, axis=(1, 2, 3)) for k, v in pred.items()}


def run(folder):
    rng = np.random.default_rng(741)
    projection = rng.choice([-1, 1], (768, DIM)).astype(np.float32) / np.float32(768**0.5)
    train, a, _ = make_data(folder, PRED_SPLITS["train"], "none", projection)
    mu = train.mean(axis=(0, 1, 2, 3))
    sd = train.std(axis=(0, 1, 2, 3)).clip(min=1e-6)
    train = (train - mu) / sd
    models, costs = {}, {}
    for name in ("mlp", "mlp_action"):
        models[name], costs[name] = fit(*samples(train, a, name == "mlp_action"))
    result = {"costs": costs, "n": {k: len(v) for k, v in PRED_SPLITS.items()}, "split": {}}
    thresholds = {}
    for label in ("validation", "test", "new", "miss"):
        clean = label in PRED_SPLITS
        data = make_data(folder, PRED_SPLITS[label if clean else "test"], "none" if clean else label, projection)
        z, actions, flow = data
        summary = {}
        for name, error in errors((z - mu) / sd, actions, flow, models).items():
            if label == "validation":
                thresholds[name] = float(np.percentile(error, 95))
            summary[name] = {
                "mean_mse": float(error.mean()),
                "threshold": thresholds[name],
                "above": int(np.sum(error > thresholds[name])),
                "errors": error.round(6).tolist(),
            }
        result["split"][label] = summary
    return result


if __name__ == "__main__":
    args = cli(__doc__)
    args.out.mkdir(parents=True, exist_ok=True)
    report = run(args.cache)
    (args.out / "forecast.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["costs"])
    for label, row in report["split"].items():
        print(label, {name: [round(v["mean_mse"], 4), v["above"]] for name, v in row.items()})
