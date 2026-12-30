"""Check saved evidence, using no raw screens or model sessions."""

import json
import re
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
R = HERE / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify():
    for path in HERE.rglob("*.json"):
        read(path)
    broken = []
    for md in HERE.rglob("*.md"):
        for link in re.findall(r"\]\(([^)]+)\)", md.read_text(encoding="utf8")):
            if not link.startswith(("http", "#")) and not (md.parent / link.split("#")[0]).exists():
                broken.append((str(md), link))
    assert not broken, broken
    for path in HERE.glob("figures/*.png"):
        with Image.open(path) as im:
            im.verify()
    data = read(R / "evaluation.json")
    labels = read(HERE / "evaluation/labels.json")
    assert sum(len(x["objects"]) for rows in labels.values() for x in rows) == 128
    assert len(data["rows"]) == 27
    for m, correct in [("native", 56), ("main", 33)]:
        paired = [v for row in data["rows"] for v in row["matched"][m]]
        assert len(paired) == 100 and sum(x["label"] == x["top"] for x in paired) == correct
        assert data["pairs"][m + "_Global"]["dev"]["auc"] == 0.5
        assert data["reid"][m + "_Global"]["autop"]["hits"] == 0
        for row in data["rows"]:
            indices = [r["index"] for r in row["matched"][m]]
            assert len(indices) == len(set(indices))
    assert (
        sum(len({r["label"] for r in row["matched"]["native"] if r["label"] == r["top"]}) >= 2 for row in data["rows"])
        == 12
    )
    for suffix in ["main", "native", "mid", "main_load"]:
        d = read(R / f"lean_cuda_{suffix}.json")
        assert d["calls"] == len(d["rows"]) == 27
        np.testing.assert_allclose(
            np.percentile([x["jpeg_ms"] for x in d["rows"][1:]], [50, 95, 99]), d["jpeg_ms"]["p50_p95_p99"], atol=1e-4
        )
    for k in ["cpu_resource", "concurrent", "gpu_concurrent"]:
        result = read(R / (k + ".json"))
        assert result["target_exit"] == 0
        if k != "cpu_resource":
            assert len(result["workloads"]) == 3
            assert all("error" not in d and d["rows"] for d in result["workloads"].values())
    for period, expected in [(1, (53, 8, 22)), (3, (50, 7, 26))]:
        for tag in ("", "_load"):
            r = read(R / f"track{period}{tag}.json")
            sums = sum((Counter(scene["counts"]) for scene in r["scenes"].values()), Counter())
            assert sums["frames"] == 409
            assert tuple(sums[x] for x in ("stable", "changed", "miss")) == expected
    joint = read(R / "joint.json")
    assert sum(len(scene["rows"]) for scene in joint["scenes"].values()) == 294
    assert joint["calls"] == sum(row["key"] for scene in joint["scenes"].values() for row in scene["rows"]) == 31
    packets = [json.loads(line) for line in (R / "anonymous/states.jsonl").read_text().splitlines()]
    assert [p["vision_passes"] for p in packets] == [1, 0, 0, 0]
    assert all(o["candidate"] is None for p in packets for o in p["objects"])
    with np.load(R / "anonymous" / packets[0]["features"], allow_pickle=False) as f:
        assert f["ids"].tolist() == [o["id"] for o in packets[0]["objects"]]
        for name, width in [("slots", 512), ("lm", 768)]:
            assert f[name].shape == (32, width)
            np.testing.assert_allclose(np.linalg.norm(f[name], axis=1), 1.0, atol=1e-5)
    for size in ("main", "mid"):
        base = read(R / f"lean_cuda_{size}.json")
        checked = read(R / "live" / f"fixed_{size}.json")
        assert max(checked["repeat_max_abs"].values()) <= 1e-5
        assert len(checked["rows"]) == 27
        for row, ref in zip(checked["rows"], base["rows"], strict=True):
            assert (row["scene"], row["seq"]) == (ref["scene"], ref["seq"])
            expected = [(x["box"], x["name"]) for x in ref["proposals"]]
            assert expected == [(x["box"], x["name"]) for x in row["full"]["pred"]]
        for mode in ("half", "full"):
            totals = checked["stats"][mode]["counts"]
            for key in ("located", "correct"):
                assert totals[key] == sum(r[mode][key] for r in checked["rows"])
    for name in ("main5", "bounded5", "mid5", "shared5", "balanced", "mid3"):
        root = R / "live"
        assert (root / f"{name}.json.gz").stat().st_size > 0
        record = read(root / f"{name}.json")
        audit = read(root / f"{name}.audit.json")
        resources = read(root / f"{name}_load.json")
        assert not resources["target_exit"]
        jobs = resources["workloads"]
        if name in ("shared5", "balanced"):
            assert set(jobs) == {"qwen", "voice", "sonic"}
            assert all(v["rows"] and "error" not in v for v in jobs.values())
        else:
            assert not jobs
        counters = Counter(record["continuous"]["counts"])
        assert counters["inputs"] + counters["dropped"] == audit["coverage"]["samples"] == 3179
        assert counters["seconds"] == 56 and counters["published"] <= counters["completed"]
        quality = Counter(audit["continuous"])
        assert quality["targets"] == 108 and audit["scenes"]["B1"]["counts"]["targets"] == 20
        assert quality["correct"] + quality["wrong"] == quality["named"] <= quality["located"]
        assert quality["stable"] + quality["changed"] + quality["miss"] == 83
    print("Saved evidence, links, GPU timings, ID counts, anonymous descriptors and live results verified.")


if __name__ == "__main__":
    verify()
