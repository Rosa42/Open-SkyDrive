"""Compare a pixel-only prior and a fixed-budget union; reuse stored supervised detections."""

import sys
from lab import HERE, KEYS, EXTRA, read_json, np, image, digest, save, timing, perf_counter, FRAMES
from discover import match

sys.path.insert(0, str(HERE.parent / "sonic_spatial"))
import regions as prior_methods  # noqa: E402


def main():
    log = read_json(HERE.parent / "sonic_spatial/external/results.json")
    detector = {}
    for r in log["frames"]:
        if digest((FRAMES / r["scene"] / r["file"]).read_bytes()) != r["sha256"]:
            raise ValueError("Detector batch does not match evaluation")
        detector[r["scene"] + "-" + str(int(r["file"][:-4]))] = r["pred"]
    runs = {}
    for k in KEYS + EXTRA:
        if k not in detector and k not in ("R-0", "R-477", "R-523"):
            continue
        im = image(k)
        tic = perf_counter()
        p = prior_methods.discover(im)
        pix = timing(tic)
        runs[k] = dict(cv=[a["box"] for a in p], ms=pix)
        if k in detector:
            combined = prior_methods.combine(detector[k], p)
            runs[k]["union"] = [a["box"] for a in combined]
    from annotations import prior, BOXES

    ann = prior()
    result = {}
    for name in ["cv", "union"]:
        rows = []
        for k, m in runs.items():
            if name not in m:
                continue
            gt = [q["box"] for q in ann[k]] if k in ann else BOXES[k]["fish"]
            m["hits_" + name] = match(gt, m[name])
            if k in ann:
                rows.append([len(m["hits_" + name]), len(gt), len(m[name]), len(match(gt, m[name][:8]))])
        result[name] = np.sum(rows, axis=0)
    save(
        "alternatives.json",
        dict(
            sha=digest((HERE.parent / "sonic_spatial/regions.py").read_bytes()),
            frames=runs,
            summary=result,
            ms=np.percentile([runs[k]["ms"] for k in ann], [50, 95, 99]),
        ),
    )


if __name__ == "__main__":
    main()
