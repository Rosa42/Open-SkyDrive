"""Accounting checks. Fixtures here are synthetic and never used for inference."""

import json
import io
import zipfile
from datetime import datetime, timezone
import pytest

if __package__:
    from . import audit as ledger
else:
    import audit as ledger


def _put(path, obj):
    path.write_text(json.dumps(obj), encoding="utf8")


def test_sources_and_prompt_pairing_are_bound_individually():
    target = io.BytesIO()
    filename = "benchmarks/semantic_perception/arena_prompts.json"
    catalog = {key: "sample_" + key for key in ledger.TASKS}
    encoded = json.dumps(catalog).encode()
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr(filename, encoded)
    raw = target.getvalue()
    expected = ledger.archived_prompts(raw, {filename: ledger.digest(encoded)})
    assert expected[ledger.TASKS[0]] == ledger.digest(catalog[ledger.TASKS[0]].encode())
    with pytest.raises(ValueError, match="archive_member_hash"):
        ledger.archived_prompts(raw, {filename: "0" * 64})
    with pytest.raises(ValueError, match="archive_members"):
        ledger.archived_prompts(raw, {})


def _manifest(tmp_path):
    manifest = dict(
        run_id="f" * 32,
        tasks=ledger.TASKS,
        speech=True,
        date=datetime.now(timezone.utc).isoformat(),
        source_hashes={"benchmarks/semantic_perception/run_local.py": "0" * 64},
    )
    _put(tmp_path / "manifest.json", manifest)
    for task in ledger.TASKS:
        folder = tmp_path / task
        folder.mkdir()
        _put(folder / "attempt.json", {})
    return manifest


@pytest.mark.parametrize("version", [1, 2, 3])
def test_trace_schema_enforces_only_its_recorded_checks(monkeypatch, tmp_path, version):
    manifest = _manifest(tmp_path)
    _put(tmp_path / "manifest.json", dict(manifest, action_trace_version=version))
    for task in ledger.TASKS:
        (tmp_path / task / "trace.jsonl").write_text("{}\n", encoding="utf8")
    checks = []
    monkeypatch.setattr(ledger, "check_one", lambda f, t, *args: (0, t, t, 1))
    monkeypatch.setattr(ledger, "check_actions", lambda rows, **flags: checks.append(flags))
    report = ledger.audit(tmp_path)
    assert report["issues"] == ["incomplete_model_provenance"] and report["individual_count"] == len(ledger.TASKS)
    assert checks == [dict(require_release=version >= 2, require_association_scope=version >= 3)] * len(ledger.TASKS)


@pytest.mark.parametrize("delta,success", [(-1, False), (0, True), (1, True)])
def test_only_full_run_can_cross_threshold(monkeypatch, tmp_path, delta, success):
    _manifest(tmp_path)

    def check(folder, task, run_id, manifest_hash, previous):
        return 500 + (delta if task == ledger.TASKS[-1] else 0), task, task, previous + 1

    monkeypatch.setattr(ledger, "check_one", check)
    report = ledger.audit(tmp_path)
    assert report["complete"] and report["meets_500"] is success
    assert report["total"] == 6500 + delta
    assert report["mean"] == report["total"] / 13
    (tmp_path / ledger.TASKS[-1] / "attempt.json").unlink()
    report = ledger.audit(tmp_path)
    assert report["individual_count"] == 12 and not report["complete"] and "mean" not in report
    assert report["tasks"][ledger.TASKS[-1]]["status"] == "unsettled"


@pytest.mark.parametrize("problem", ["silent", "archive", "reused_export", "reused_instruction", "wrong_run"])
def test_independent_attempts_cannot_be_mixed(monkeypatch, tmp_path, problem):
    manifest = _manifest(tmp_path)
    if problem == "silent":
        manifest["speech"] = False
    if problem == "archive":
        (tmp_path / "sources.zip").write_bytes(b"changed")
        manifest.update(archive_sha256="0" * 64, arena=dict(ok=True))
    _put(tmp_path / "manifest.json", manifest)

    def check(folder, task, run_id, manifest_hash, previous):
        if problem == "wrong_run":
            raise ValueError("trace_run_mismatch")
        return (
            1000,
            "shared" if problem == "reused_export" else task,
            "shared" if problem == "reused_instruction" else task,
            previous + 1,
        )

    monkeypatch.setattr(ledger, "check_one", check)
    report = ledger.audit(tmp_path)
    assert not report["complete"] and "meets_500" not in report and "mean" not in report


def test_recompute_rejects_modified_round():
    head = dict(id="test", role="agent", lang="en", mode="ladder")
    rows = [
        dict(head, level=i + 1, score=500, voided=False, date=f"2026-01-01T00:00:0{i}+00:00", **{"pass": True})
        for i in range(5)
    ]
    result = dict(head, rounds=rows, valid=5, complete=True, initialLevel=1, passed=5, average=500)
    assert ledger.public_score("test", result)[0] == 500
    result["rounds"][4]["score"] = 1000
    with pytest.raises(ValueError, match="score_mismatch"):
        ledger.public_score("test", result)
