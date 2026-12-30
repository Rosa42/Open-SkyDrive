"""Optional shortcut for the other 19 screens. Full recomputation uses extract.py real --extra."""

from lab import HERE, OUT, TEMP, KEYS, EXTRA, digest, image, read_json, load, dump, save, np

FIELDS = ["RGB", "P", "L1", "L2", "L4", "L8", "L12", "L16", "Pool", "Slots", "LM", "Global"]


def main():
    cache = TEMP / "sky-spatial-88561f6/native"
    prior = HERE.parent / "sonic_spatial/results/large.json"
    log = read_json(prior)
    if log["size"] != [960, 672] or log["verified"] != read_json(OUT / "real.json")["weights"]:
        raise ValueError("Unexpected prior run")
    src = {r["key"]: r for r in log["rows"]}
    checks = {}

    def check(key):
        r = src[key]
        if digest(image(key)) != r["bgr_sha256"] or r["pool_err"] > 0.002 or r["slot_err"] > 0.00001:
            raise ValueError(key)
        return cache / (key + ".npz")

    for key in sorted(set(KEYS) & set(src)):
        with np.load(check(key)) as z:
            checks[key] = {}
            for layer in FIELDS:
                q = load(key, layer)
                np.testing.assert_allclose(z[layer], q, atol=0.003, rtol=0.0001)
                checks[key][layer] = np.max(np.abs(z[layer] - q))
    if len(checks) < 6:
        raise ValueError("Too little overlap")
    imported = {}
    for key in EXTRA:
        path = check(key)
        with np.load(path) as z:
            for name in FIELDS:
                dump("real", key, name, z[name])
            dump("real", key, "xy", z["transform"])
        imported[key] = dict(npz=digest(path.read_bytes()), bgr=src[key]["bgr_sha256"])
    save("reuse.json", dict(prior=digest(prior.read_bytes()), checked_max_abs=checks, imported=imported))


if __name__ == "__main__":
    main()
