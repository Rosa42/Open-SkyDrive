"""Path-free provenance for a local run. No service requests or model loading."""

import hashlib
from importlib import metadata
import os
import platform
import stat
import struct


_DISTRIBUTIONS = (
    "numpy",
    "opencv-python",
    "opencv-python-headless",
    "opencv-contrib-python",
    "opencv-contrib-python-headless",
    "onnxruntime",
    "onnxruntime-directml",
    "onnxruntime-gpu",
    "tokenizers",
    "PyYAML",
    "sherpa-onnx",
    "sherpa-onnx-core",
    "psutil",
    "playwright",
    "Pillow",
)


def _runtime(custom_browser):
    # Distribution metadata describes the environment, not which DLLs were loaded.
    versions = {}
    for name in _DISTRIBUTIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(
        implementation=platform.python_implementation(),
        python=platform.python_version(),
        bits=struct.calcsize("P") * 8,
        system=platform.system(),
        release=platform.release(),
        machine=platform.machine(),
        distributions=versions,
        browser="custom" if custom_browser else "playwright_default",
        browser_binary_verified=False,
    )


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _snapshot(files):
    """Stream large weights once, retaining only stable digests and fixed error codes."""
    hashes, issues = {}, {}
    for label, path in files.items():
        try:
            before = path.stat()
            if not stat.S_ISREG(before.st_mode):
                issues[label] = "not_regular"
                continue
            with path.open("rb") as stream:
                opened = os.fstat(stream.fileno())
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                after = os.fstat(stream.fileno())
            if len({_identity(info) for info in (before, opened, after, path.stat())}) != 1:
                issues[label] = "changed_during_read"
                continue
            hashes[label] = digest
        except FileNotFoundError:
            issues[label] = "missing"
        except OSError:
            issues[label] = "unreadable"
    return dict(evidence="disk_snapshot", sha256=hashes, issues=issues, loaded_bytes_verified=False)


def _decision_assets(sonic, decider):
    if type(decider) is not sonic.SonicDecider:
        return dict(evidence="unknown_loader", sha256={}, loaded_bytes_verified=False)
    # SonicDecider._checked hashes the very bytes passed to ONNX Runtime.
    return dict(
        evidence="loader_verified_bytes",
        sha256={
            "backbone_wasm_q4.onnx": sonic._BACKBONE,
            "heads.onnx": sonic._HEADS,
            "tokenizer.json.xz": sonic._TOKENIZER_XZ,
            "tokenizer.json": sonic._TOKENIZER,
        },
        loaded_bytes_verified=True,
    )


def capture(root, *, llama, ocr_root, sonic, decider, speech, florence_files, custom_browser):
    """Called after initialization. Only the local loaders that enforce pins supply them here."""
    models = {"sonic": _decision_assets(sonic, decider)}
    # A matching listener, argv or alias would still not attest the resident GGUF.
    models["qwen"] = _snapshot({"gguf": llama.MODEL, "llama_server": llama.EXE})
    models["qwen"]["service_weights_verified"] = False
    ocr = ocr_root / "models"
    models["ocr"] = _snapshot(
        {
            "detector": ocr / "det" / "inference.onnx",
            "recognizer": ocr / "rec" / "inference.onnx",
            "dictionary": ocr / "rec" / "inference.yml",
        }
    )
    models["speech"] = dict(evidence="disabled", sha256={})
    if speech:
        names = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx")
        models["speech"] = _snapshot({name: root / ".tools" / "speech" / name for name in names})
    models["florence"] = dict(evidence="disabled", sha256={})
    if florence_files is not None:
        # RegionCaptioner verifies these files, then ONNX Runtime reopens them by path.
        models["florence"] = dict(
            evidence="loader_verified_files", sha256=dict(florence_files), loaded_bytes_verified=False
        )
    return dict(schema=1, runtime=_runtime(custom_browser), models=models)
