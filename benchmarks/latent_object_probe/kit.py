"""Build a private local replay archive, without weights, virtualenvs or raw features."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOC = ROOT / "specs/13-adaptive/research/latent-object-representation"
TMP = Path(os.environ.get("LATENT_TMP", ROOT / ".scratch/latent-object-probe"))
ALLOWED = {".json", ".png", ".html", ".md", ".py", ".ps1", ".txt"}


def members(frames):
    for base in (HERE, DOC):
        for f in sorted(base.rglob("*")):
            if (
                not f.is_file()
                or f.suffix not in ALLOWED
                or f.is_symlink()
                or any(p.startswith(".") for p in f.relative_to(base).parts)
            ):
                continue
            yield f, f.relative_to(ROOT).as_posix()
    deps = json.loads((HERE / "results/audit.json").read_bytes())["dependencies"]
    for name in [
        *deps,
        "sonic_temporal/assets.ps1",
        "sonic_spatial/evaluation/labels.md",
        "sonic_spatial/load/run.py",
        "sonic_spatial/evaluation/menu.json",
        *(
            "sonic_spatial/results/" + i + ".json"
            for i in [
                "cpu_main",
                "cuda_main",
                "cuda_native",
                "dml_main",
                "dml_native",
                "lean_cuda_main",
                "lean_cuda_mid",
                "lean_cuda_native",
            ]
        ),
    ]:
        f = HERE.parent / name
        if name in deps and hashlib.sha256(f.read_bytes()).hexdigest() != deps[name]:
            raise RuntimeError(f"Dependency changed since audit: {name}")
        yield f, "benchmarks/" + name
    for short, sha in json.loads((HERE / "results/inputs.json").read_bytes()).items():
        p = Path(short)
        if p.is_absolute() or ".." in p.parts or (p.name != "frames.json" and p.suffix != ".jpg"):
            raise ValueError(short)
        f = frames / p
        if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Image or manifest changed at {short}")
        yield f, ".scratch/latent-object-probe/replay/" + short


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--frames", type=Path, default=TMP / "replay")
    args = ap.parse_args()
    paths = list(members(args.frames))
    assert len(set(n for _, n in paths)) == len(paths)
    if args.output.suffix.lower() != ".zip":
        ap.error("Expected a new local ZIP file")
    manifest = {}
    with ZipFile(args.output, "x", ZIP_DEFLATED, compresslevel=5) as z:
        for file, name in paths:
            data = file.read_bytes()
            manifest[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data)
        z.writestr("sha256.json", json.dumps(manifest, indent=2) + "\n")
    with ZipFile(args.output) as z:
        for name, sha in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == sha
    print(len(manifest), "members verified.", args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
