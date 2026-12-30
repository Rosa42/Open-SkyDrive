"""Check Pro -> WorldSeek -> unmodified desktop ONNX weights, without running a model.

The comparison covers full tensors except the position tables, which are folded
into a fixed 60-column by 42-row grid in the desktop graph. No downloads or writes.
"""

import argparse
import json
import os
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx.numpy_helper import to_array

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sonic_temporal"))
from encoder import BASE, check_file, verify  # noqa: E402

LOWBIT = "10c1ffcf5dc1f4fafa8c9b377e725490c3569855de06d099c6157c30c91c9185"
HEADS = "f6e75f3dc1dd20578f85d93fdf71531235b1df73f0f1f9fd396fd84d132ebc94"
HEAD_GRAPH = "27c6fe4f0043b3b38b65f6904cbc5e31b66c82f7e52d28a97e9a5e32591c8156"


def require(condition, where):
    if not condition:
        raise ValueError(f"Unexpected weights or graph layout at {where}")


def read(path):
    """Return numeric views and byte lengths on disk, expanding only BF16 values."""
    data = np.memmap(path, dtype="u1", mode="r")
    start = 8 + struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:start].tobytes())
    metadata = header.pop("__metadata__", {})
    dtypes = {"BF16": "<u2", "F16": "<f2", "I64": "<i8", "I8": "i1", "U8": "u1"}
    out, lengths = {}, {}
    for key, t in header.items():
        i, j = t["data_offsets"]
        lengths[key] = j - i
        a = data[start + i : start + j].view(dtypes[t["dtype"]]).reshape(t["shape"])
        out[key] = (a.astype("<u4") << 16).view("<f4") if t["dtype"] == "BF16" else a
    return out, lengths, metadata


def unpack3(a):
    # Eight consecutive unsigned 3-bit codes occupy three bytes, least significant first.
    b = a.ravel().reshape(-1, 3).astype("u4")
    u = b[:, 0] + (b[:, 1] << 8) + (b[:, 2] << 16)
    return np.stack([((u >> (3 * i)) & 7).astype("u1") for i in range(8)], 1).ravel()


def unpack4(a):
    return np.stack([a & 15, a >> 4], -1).ravel()


def position(weights, prefix, rows):
    codes = unpack4(weights[prefix + ".codes"]).reshape(-1, 3, 256)[:rows].astype("f4")
    z = unpack4(weights[prefix + ".zeros_packed"]).reshape(-1, 3)[:rows].astype("f4")
    s = weights[prefix + ".scales"].reshape(-1, 3)[:rows].astype("f4")
    # Round each table to BF16 separately, then sum its rows in FP32.
    u = ((codes - z[..., None]) * s[..., None]).reshape(-1, 768).view("u4")
    return ((u + 32767 + ((u >> 16) & 1)) & 0xFFFF0000).view("f4")


def check_graph(path, entries, check, weights, *, vision):
    tower = "dense.vision_tower.encoder." if vision else "dense.language_model."
    g = onnx.load(path).graph
    w = {t.name: to_array(t) for t in g.initializer}
    counts = Counter()
    for n in g.node:
        if n.op_type == "MatMulNBits":
            name = n.input[1].replace("vision.", "vision_tower.").replace("lm.", "language_model.")
            e = entries[name.removesuffix(".codes")]
            spec = {a.name: a.i for a in n.attribute}
            require((spec["bits"], spec["block_size"], spec["N"], spec["K"]) == (4, 128, *e["shape"]), name)
            for field, source in zip(["codes", "scales", "zeros_packed"], n.input[1:], strict=True):
                key = e["key"] + "." + field
                if field == "codes" and e["bits"] == 3:
                    check(key, unpack4(w[source]), unpack3)
                else:
                    check(key, w[source].ravel(), np.ravel)
            counts[e["bits"]] += 1
        if n.name.endswith("norm/Mul_1") and n.input[1] in w:
            name = n.name.removeprefix("/").removeprefix("lm/").removesuffix("/Mul_1")
            check(tower + name.replace("/", ".") + ".weight", w[n.input[1]])
    if vision:
        check("dense.vision_tower.patch_embedder.input_proj.weight", w["onnx::MatMul_6669"].T)
        check("dense.embed_vision.embedding_projection.weight", w["onnx::MatMul_7270"].T)
        grid = position(weights, "q330", 60)[None, :, :] + position(weights, "q331", 42)[:, None, :]
        require(np.array_equal(grid, w["/patch_embedder/Where_output_0"].reshape(42, 60, 768)), "position grid")
        idx = np.arange(280).reshape(14, 20).repeat(3, 0).repeat(3, 1).ravel()
        require(np.array_equal(np.eye(280, dtype="f4")[:, idx] / 9, w["/pooler/Transpose_output_0"][0]), "pooling")
        require(not np.any(w["/patch_embedder/Unsqueeze_output_0"]), "padding mask")
    else:
        check("dense.language_model.embedding_projection.weight", w["onnx::MatMul_9959"].T)
        nodes = {n.name: n for n in g.node}
        for i in range(24):
            # Identical scalars are shared between layers in this export.
            check(tower + f"layers.{i}.layer_scalar", w[nodes[f"/lm/layers.{i}/Mul"].input[1]])
    return dict(counts)


def check_body(root):
    result = {"pro_vs_worldseek": verify(root)}
    low = root / "WorldSeek-Embedding-Mini/lowbit.json"
    check_file(low, LOWBIT)
    entries = json.loads(low.read_bytes())["entries"]
    body, lengths, _ = read(root / "backbone.safetensors")
    bridge, bridge_lengths, _ = read(root / "vision_bridge.safetensors")
    weights = body | bridge
    visual = {e["key"] for name, e in entries.items() if name.startswith("vision_tower.")}
    result["visual_payload_bytes"] = {
        "backbone": sum(n for k, n in lengths.items() if k.split(".")[0] in visual),
        "bridge": sum(bridge_lengths.values()),
    }
    seen = set()

    def check(key, other, conversion=None):
        a = weights[key]
        require(np.array_equal(conversion(a) if conversion else a, other), key)
        seen.add(key)

    desktop = root / BASE
    for file, label in [("desktop-vision-native34-960x672.onnx", "vision"), ("desktop-text-native34.onnx", "text")]:
        result[label + "_linears_by_source_bits"] = check_graph(
            desktop / file, entries, check, weights, vision=label == "vision"
        )

    with (desktop / "native-embedding.bin").open("rb") as f:
        hdr = struct.unpack("<8s8Q", f.read(72))
        require(hdr == (b"WSME3V1\0", 262144, 512, 256, 3, 24, 50331648, 1048576, 262144), "token header")
        for k in ["q0.codes", "q0.scales", "q0.zeros_packed", "dense.language_model.embed_tokens.special_ids"]:
            check(k, np.frombuffer(f.read(weights[k].nbytes), weights[k].dtype).reshape(weights[k].shape))
        values = np.frombuffer(f.read(), "<u2").reshape(-1, 512)
        check("dense.language_model.embed_tokens.special_values", (values.astype("<u4") << 16).view("<f4"))
    positions = {f"q{p}.{f}" for p in (330, 331) for f in ("codes", "scales", "zeros_packed")}
    require(weights.keys() - seen == positions, "tensor coverage")
    result["matched_full_tensors"] = len(seen)
    result["position_tensors_checked_at_exported_grid_only"] = sorted(positions)
    result["matched_position_and_pool_cells"] = [2520, 280]
    return result


def check_heads(root, graph):
    file = root / "heads.safetensors"
    result = {"safetensors": None, "onnx": None}
    if file.is_file():
        check_file(file, HEADS)
        weights, _, meta = read(file)
        names = json.loads(meta["meta"])["proto_names"]
        result["safetensors"] = {"tensors": len(weights), "names": names}
    if graph is not None:
        check_file(graph, HEAD_GRAPH)
        g = onnx.load(graph).graph
        protos = next(to_array(t).T for t in g.initializer if t.name == "onnx::MatMul_288")
        result["onnx"] = {
            "inputs": [x.name for x in g.input],
            "outputs": [x.name for x in g.output],
            "prototypes": len(protos),
        }
        if result["safetensors"]:
            require(np.array_equal(protos.astype("f2"), weights["meta.train_protos"][: len(protos)]), "head prototypes")
            result["onnx"]["matched_names_after_fp16"] = names[: len(protos)]
            result["onnx"]["missing_names"] = names[len(protos) :]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(os.environ.get("TEMP", "/tmp")) / "sky-sonic-pro-probe"
    parser.add_argument("--assets", type=Path, default=Path(os.environ.get("SONIC_PRO_LAB", default)))
    parser.add_argument("--heads-onnx", type=Path, help="Optional original Pro ONNX head for comparing gate prototypes")
    args = parser.parse_args()
    report = check_body(args.assets)
    report["heads"] = check_heads(args.assets, args.heads_onnx)
    print(json.dumps(report, indent=2))
