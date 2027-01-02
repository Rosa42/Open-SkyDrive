"""Offline batch-level tests. No live runner or pre-existing archive is needed."""

from copy import deepcopy
import json

import pytest

from benchmarks.procedural_memory import p0_audit as review


def _pad(color, title):
    return dict(count=1, color=color, title=title, bound=True)


def _file(target):
    return dict(control=True, target=target)


@pytest.fixture
def batch(tmp_path, monkeypatch):
    # Independent fixture, never generated from the production CSV or live decision logic.
    cases = {
        "G01": (3, "ok", [_pad(True, True)]),
        "G02": (1, "ok", [_pad(False, True), _pad(True, True)]),
        "G03": (1, "unknown", [_pad(False, True) for _ in range(3)]),
        "G04": (1, "unknown", [_pad(True, False) for _ in range(3)]),
        "G05": (1, "not_sent", []),
        "A01": (3, "ok", [_file(True)]),
        "A02": (1, "not_sent", []),
        "A03": (1, "unknown", [_file(None) for _ in range(3)]),
    }
    rows = {}
    for case, (runs, verdict, samples) in cases.items():
        for i in range(1, runs + 1):
            slot = f"{case}-{i}"
            (tmp_path / slot).mkdir()
            rows[slot] = dict(
                slot=slot,
                trial=f"{len(rows) + 1:032x}",
                boot=f"{len(rows) + 21:032x}",
                version=2,
                binding=f"{len(rows) + 41:032x}",
                action_id=f"{len(rows) + 61:032x}",
                verdict=verdict,
                inputs=int(bool(samples)),
                samples=deepcopy(samples),
                elapsed_ms=3100,
                boot_ms=1200,
            )
    header = dict(batch="a" * 32, source="b" * 64, plan=review.PLAN_SHA, slots=list(rows))
    (tmp_path / "manifest.json").write_text(json.dumps(header))
    monkeypatch.setattr(review, "manifest", lambda folder: header)
    monkeypatch.setattr(review, "read_trial", lambda path, frozen: rows[path.name])
    return tmp_path, header, rows


def test_p0_counts_from_evidence_only(batch):
    folder, _, _ = batch
    (folder / "summary.json").write_text('{"inputs": 100}')
    report = review.audit(folder)
    assert review.audit_prefix(folder) == report
    assert json.loads(json.dumps(report)) == report
    assert report["passed"] is True and report["trials"] == 12 and report["inputs"] == 10
    assert report["verdicts"] == {"ok": 7, "unknown": 3, "not_sent": 2}
    assert report["observations"] == 17
    assert report["elapsed_ms"] == 12 * 3100 and report["boot_ms"] == 12 * 1200
    assert report["by_fixture"]["gtk_pad"]["inputs"] == 6
    assert report["by_fixture"]["gtk_pad"]["verdicts"]["unknown"] == 2
    assert report["by_fixture"]["vscode_save"]["inputs"] == 4
    assert report["by_fixture"]["vscode_save"]["verdicts"]["unknown"] == 1


@pytest.mark.parametrize("length", [0, 1, 5, 7, 11])
def test_verified_prefix_can_continue_but_never_pass_as_complete(batch, length):
    folder, header, _ = batch
    for slot in header["slots"][length:]:
        (folder / slot).rmdir()
    (folder / "summary.json").write_text('{"passed": true, "trials": 12}')
    report = review.audit_prefix(folder)
    assert report["passed"] is False and report["trials"] == length
    assert [row["slot"] for row in report["rows"]] == header["slots"][:length]
    if length == 5:
        assert report["verdicts"] == {"ok": 4, "unknown": 1}
    with pytest.raises(ValueError, match="incomplete"):
        review.audit(folder)


@pytest.mark.parametrize("mutation", ["gap", "unexpected", "malformed", "replay", "false_ok", "no_delay"])
def test_prefix_cannot_resume_past_invalid_evidence(batch, mutation):
    folder, header, rows = batch
    for slot in header["slots"][5:]:
        (folder / slot).rmdir()
    if mutation == "gap":
        (folder / "G01-2").rmdir()
    elif mutation == "unexpected":
        (folder / "D0-1").mkdir()
    elif mutation == "malformed":
        (folder / "G03-1").rmdir()
        (folder / "G03-1").touch()
    elif mutation == "replay":
        rows["G03-1"]["boot"] = rows["G02-1"]["boot"]
    elif mutation == "false_ok":
        rows["G03-1"]["verdict"] = "ok"
    else:
        rows["G02-1"]["samples"] = [_pad(True, True)]
    with pytest.raises(ValueError):
        review.audit_prefix(folder)


@pytest.mark.parametrize("mutation", ["digest", "reorder", "duplicate", "missing", "extra", "alias", "entry"])
def test_p0_rejects_drift_or_wrong_denominator(batch, mutation):
    folder, header, rows = batch
    if mutation == "digest":
        header["plan"] = "0" * 64
    elif mutation == "reorder":
        header["slots"].reverse()
    elif mutation == "duplicate":
        header["slots"][-1] = header["slots"][0]
    elif mutation == "missing":
        (folder / "A01-3").rmdir()
    elif mutation == "extra":
        (folder / "D0-1").mkdir()
    elif mutation == "alias":
        rows["A01-1"]["slot"] = "A01-2"
    else:
        (folder / "summary.json").mkdir()
    with pytest.raises(ValueError):
        review.audit(folder)


@pytest.mark.parametrize("field", ["boot", "trial", "binding", "action_id"])
def test_p0_rejects_reused_identity(batch, field):
    folder, _, rows = batch
    rows["A01-2"][field] = rows["G01-1"][field]
    with pytest.raises(ValueError):
        review.audit(folder)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("mutation", ["v1", "mixed", "vfloat", "binding", "action_id", "cross_role", "missing"])
def test_acceptance_requires_unique_v2_evidence_even_for_interlocks(batch, partial, mutation):
    folder, header, rows = batch
    if partial:
        for slot in header["slots"][7:]:
            (folder / slot).rmdir()
    last = rows["G05-1"]  # No input dispatched, but the attempt still has its own identifiers.
    if mutation == "v1":
        for row in rows.values():
            row["version"] = 1
    elif mutation == "mixed":
        last["version"] = 1
    elif mutation == "vfloat":
        last["version"] = 2.0
    elif mutation == "cross_role":
        last["binding"] = rows["G01-1"]["action_id"]
    elif mutation == "missing":
        del last["action_id"]
    else:
        last[mutation] = rows["G03-1"][mutation]
    with pytest.raises(ValueError, match="requires V2|invalid or reused"):
        (review.audit_prefix if partial else review.audit)(folder)


@pytest.mark.parametrize(
    ("slot", "change"),
    [
        ("G01-1", {"inputs": True}),
        ("G01-1", {"inputs": 2}),
        ("G01-2", {"verdict": "failed"}),
        ("G01-3", {"samples": [_pad(True, True), _pad(True, True)]}),
        ("G02-1", {"samples": [_pad(True, True)]}),
        ("G02-1", {"samples": [_pad(None, True), _pad(True, True)]}),
        ("G02-1", {"samples": [_pad(True, False), _pad(True, True)]}),
        ("G03-1", {"samples": [_pad(False, True)] * 2}),
        ("G04-1", {"samples": [_pad(False, True)] * 3}),
        ("G03-1", {"samples": [_pad(False, None)] * 3}),
        ("G04-1", {"samples": [_pad(True, False)] * 2 + [_pad(True, True)]}),
        ("G05-1", {"inputs": 1}),
        ("A01-1", {"samples": [_file(False)]}),
        ("A01-2", {"samples": [dict(target=True, control=False)]}),
        ("A02-1", {"samples": [_file(None)]}),
        ("A03-1", {"samples": [_file(None)]}),
        ("A03-1", {"samples": [_file(False)] * 3}),
        ("A03-1", {"samples": [dict(target=None, control=None)] * 3}),
        ("A03-1", {"verdict": "ok"}),
    ],
)
def test_p0_requires_real_coverage(batch, slot, change):
    folder, _, rows = batch
    rows[slot].update(change)
    with pytest.raises(ValueError):
        review.audit(folder)


@pytest.mark.parametrize("change", [{"count": True}, {"count": 2}, {"bound": False}, {"title": 1}])
def test_p0_requires_one_bound_native_press(batch, change):
    folder, _, rows = batch
    rows["G01-1"]["samples"][0].update(change)
    with pytest.raises(ValueError):
        review.audit(folder)
