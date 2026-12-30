"""Use tiny synthetic files only. No model, service or browser is started."""

import hashlib
import json
from types import SimpleNamespace

if __package__:
    from . import audit, provenance
else:
    import audit
    import provenance


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _inputs(root):
    class Pinned:
        pass

    sonic = SimpleNamespace(
        SonicDecider=Pinned,
        _BACKBONE=_digest(b"backbone"),
        _HEADS=_digest(b"heads"),
        _TOKENIZER_XZ=_digest(b"packed"),
        _TOKENIZER=_digest(b"tokenizer"),
    )
    llama = SimpleNamespace(MODEL=root / "private.gguf", EXE=root / "server.exe", KEY=root / "secret")
    return dict(
        llama=llama,
        ocr_root=root / "ocr",
        sonic=sonic,
        decider=Pinned(),
        speech=False,
        florence_files=None,
        custom_browser=False,
    )


def test_capture_separates_verified_bytes_from_files_and_service(tmp_path):
    inputs = _inputs(tmp_path)
    inputs.update(speech=True, florence_files={"encoder.onnx": _digest(b"encoder")})
    for file in (
        inputs["llama"].MODEL,
        inputs["llama"].EXE,
        inputs["ocr_root"] / "models/det/inference.onnx",
        inputs["ocr_root"] / "models/rec/inference.onnx",
        inputs["ocr_root"] / "models/rec/inference.yml",
        tmp_path / ".tools/speech/tokens.txt",
        tmp_path / ".tools/speech/encoder.int8.onnx",
        tmp_path / ".tools/speech/decoder.onnx",
        tmp_path / ".tools/speech/joiner.int8.onnx",
    ):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(file.name.encode())
    result = provenance.capture(tmp_path, **inputs)
    assert result["schema"] == 1 and result["runtime"]["python"]
    assert "playwright" in result["runtime"]["distributions"]
    models = result["models"]
    assert models["sonic"]["loaded_bytes_verified"] is True
    assert models["sonic"]["sha256"]["heads.onnx"] == _digest(b"heads")
    assert models["florence"]["evidence"] == "loader_verified_files"
    assert models["qwen"]["service_weights_verified"] is False
    assert models["qwen"]["sha256"] == {"gguf": _digest(b"private.gguf"), "llama_server": _digest(b"server.exe")}
    assert len(models["ocr"]["sha256"]) == 3 and len(models["speech"]["sha256"]) == 4
    assert all(models[k]["loaded_bytes_verified"] is False for k in ("ocr", "speech", "qwen", "florence"))
    encoded = json.dumps(result)
    assert tmp_path.name not in encoded and "private.gguf" not in encoded and "secret" not in encoded
    manifest = dict(provenance=result, speech=True, florence=True)
    assert audit.model_evidence(manifest)
    models["ocr"]["sha256"].pop("dictionary")
    assert not audit.model_evidence(manifest)


def test_unknown_loader_missing_and_disabled_have_distinct_evidence(tmp_path):
    inputs = _inputs(tmp_path)
    inputs["decider"] = object()
    inputs["llama"].EXE.mkdir()
    models = provenance.capture(tmp_path, **inputs)["models"]
    assert models["sonic"]["evidence"] == "unknown_loader" and not models["sonic"]["sha256"]
    assert models["qwen"]["issues"] == {"gguf": "missing", "llama_server": "not_regular"}
    assert not models["qwen"]["sha256"]
    assert models["speech"]["evidence"] == models["florence"]["evidence"] == "disabled"
    assert tmp_path.name not in json.dumps(models)


def test_racing_write_invalidates_digest(tmp_path, monkeypatch):
    path = tmp_path / "fixture"
    path.write_bytes(b"first")
    original = hashlib.file_digest

    def race(stream, algorithm):
        result = original(stream, algorithm)
        path.write_bytes(b"changed")
        return result

    monkeypatch.setattr(hashlib, "file_digest", race)
    report = provenance._snapshot({"model": path})
    assert not report["sha256"]
    assert report["issues"] == {"model": "changed_during_read"}
