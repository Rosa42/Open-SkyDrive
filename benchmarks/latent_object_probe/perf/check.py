"""Replay safety checks on recorded metrics only. No models, inference or network."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def check(path):
    def data(name):
        return json.loads((path / f"{name}.json").read_text(encoding="utf8"))

    local, native, cache, control, active = map(data, ("local", "native", "cache", "control", "active"))
    assert all(record["verified"]["matched"] == 1291 for record in (local, native, cache, control, active))
    assert native["bgr_sha256"] == local["bgr_sha256"]
    assert native["methods"]["release"]["output_shapes"] == [[1, 280, 512]]
    assert local["methods"]["shared"]["slot_max_abs"] < 5e-4
    for d in (0, 1, 4, 8, 16):
        assert local["methods"][f"L{d}"]["shared_max_abs"] < 5e-4
    for scene in ("A1", "E3"):
        start = cache[scene]["start"]
        rows = cache[scene]["rows"]
        for i, row in enumerate(rows, start + 1):
            assert row["i"] == i and row["gap_ms"] > 0
            assert row["selected"] + row["clean"] == 108
            assert row["layers"]["0"]["oracle"]["max_abs"] < 1e-5
            assert row["layers"]["0"]["sparse"]["max_abs"] < 1e-4
            for depth in cache["depths"]:
                assert row["layers"][str(depth)]["full"]["max_abs"] == 0
    assert control["active"] is False and active["active"] is True
    assert control["frame_bgr_sha256"] == active["frame_bgr_sha256"]
    for a, b in zip(control["raw_i_diff_vision_top_changed"], active["raw_i_diff_vision_top_changed"], strict=True):
        assert a[0] == b[0] and a[3:] == b[3:]
    for name in ("pro", "qwen"):
        assert active["traces"][name] and active[name]["overlap_pct"] > 0
    assert all(tokens > 0 for _, _, tokens in active["traces"]["qwen"])
    assert all(z["route"] == active["pro_config"]["menu_route"] for _, _, z in active["traces"]["pro"])
    assert [row["route"] for row in active["pro_config"]["prototype_checks"]] == [0, 1, 2, 3, 4, -1]
    print("Verified same inputs, graph taps, cache controls, ordered rows, concurrency and matching outputs.")


def audit_devices(folder):
    """Read the separate sonic_spatial experiments. No new device run."""
    result = {}
    for name in ("cpu_main", "cuda_main", "dml_main", "cuda_native", "dml_native"):
        content = (folder / f"{name}.json").read_bytes()
        source = json.loads(content)
        rows = source["samples"][1:]
        assert len(rows) == source["warm_ms"]["n"]
        if name == "cpu_main":
            reference = rows
        item = dict(
            sha256=hashlib.sha256(content).hexdigest(),
            n=len(rows),
            vision=source["stages_ms"]["vision"]["p50_p95_p99"],
            total=source["warm_ms"]["p50_p95_p99"],
            cpu_cores=round(source["cores"], 3),
            peak_mib=round(source["peak_mib"], 1),
            gpu_avg=round(statistics.mean(x["gpu"][0] for x in rows), 2),
            gpu_max_mib=max(x["gpu"][1] for x in rows),
        )
        if name.endswith("_main"):
            pairs = [
                (a, b)
                for ref, row in zip(reference, rows[: len(reference)], strict=True)
                for a, b in zip(ref["predictions"], row["predictions"], strict=True)
            ]
            item.update(compared_to_cpu=len(pairs), different=sum(a != b for a, b in pairs))
        result[name] = item
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent)
    p.add_argument("--devices", type=Path, help="Optional sonic_spatial/results folder")
    args = p.parse_args()
    check(args.directory)
    if args.devices:
        print(json.dumps(audit_devices(args.devices), indent=2))
