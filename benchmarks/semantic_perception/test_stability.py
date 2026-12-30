"""Synthetic accounting cases. No prompts or predictions are shared with the controller."""

import json
from datetime import datetime, timedelta, timezone

import pytest

if __package__:
    from . import stability
else:
    import stability


@pytest.fixture
def runs(monkeypatch, tmp_path):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    ledger = stability.ledger
    result = {}
    for i, points in enumerate((500, 515, 499)):
        root = tmp_path / str(i)
        root.mkdir()
        data = dict(
            run_id=str(i) * 32,
            tasks=list(ledger.TASKS),
            date=(start + timedelta(hours=2 * i)).isoformat(),
            archive_sha256=str(i) * 64,
            source_hashes={"agent": "a"},
            arena={"ok": True},
            speech=True,
            action_trace_version=4,
            limit_s=900,
            render_requested="default",
            snapshot_interval=1,
            florence=False,
            provenance={"runtime": {}, "models": {"qwen": "x"}},
        )
        (root / "manifest.json").write_text(json.dumps(data))
        tasks = {k: dict(status="verified", score=points) for k in ledger.TASKS}
        total = sum(t["score"] for t in tasks.values())
        result[root.resolve()] = dict(
            complete=True,
            issues=[],
            run_id=data["run_id"],
            tasks=tasks,
            total=total,
            mean=points,
            meets_500=points >= 500,
        )

    def audit(path):
        report = result[path]
        report["manifest_sha256"] = ledger.digest((path / "manifest.json").read_bytes())
        return report

    def last(path, *args):
        return (start + timedelta(hours=int(path.name) * 2 + 1)).timestamp()

    monkeypatch.setattr(ledger, "audit", audit)
    monkeypatch.setattr(stability, "_ended", last)
    return list(result), result


def test_includes_misses_and_worst_observed_score(runs):
    roots, _ = runs
    row = stability.compare(roots)
    assert row["comparable"] and row["reached"] == 2 and row["all_reached"] is False
    assert row["worst_total"] == 499 * 13 and row["mean_total"] == pytest.approx((500 + 515 + 499) * 13 / 3)
    assert [r["total"] for r in row["runs"]] == [500 * 13, 515 * 13, 499 * 13]
    assert len(row["runs"][0]["scores"]) == 13


@pytest.mark.parametrize(
    "key,value",
    [
        ("arena", {"ok": True, "revision": "other"}),
        ("action_trace_version", 3),
        ("source_hashes", {"agent": "b"}),
        ("provenance", {"models": {"qwen": "y"}}),
        ("snapshot_interval", 2),
        ("tasks", list(reversed(stability.ledger.TASKS))),
        ("speech", False),
        ("limit_s", 1),
        ("render_requested", "other"),
        ("florence", True),
        ("date", "2026-01-01T00:30:00+00:00"),
    ],
)
def test_never_mix_versions_or_parallel_attempts(runs, key, value):
    roots, _ = runs
    path = roots[1] / "manifest.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **{key: value})))
    report = stability.compare(roots)
    assert report["issues"] and not report["comparable"] and "mean_total" not in report


@pytest.mark.parametrize(
    "problem", ["twice", "order", "short", "invalid", "incomplete", "score", "missing", "unsupported"]
)
def test_never_drop_failed_or_repeated_attempts(runs, problem):
    roots, records = runs
    if problem == "twice":
        roots.append(roots[0])
    if problem == "order":
        roots.reverse()
    if problem == "short":
        roots.pop()
    if problem == "invalid":
        (roots[1] / "manifest.json").write_text("{")
    if problem == "incomplete":
        records[roots[1]].update(complete=False, issues=["no_final_receipt"])
    if problem == "score":
        records[roots[1]]["total"] += 1
    if problem == "missing":
        roots[1] = roots[1] / "missing"
    if problem == "unsupported":
        for root in roots:
            path = root / "manifest.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), action_trace_version=None)))
    report = stability.compare(roots)
    assert len(report["runs"]) == len(roots) and report["issues"] and not report["comparable"]
    assert "reached" not in report and "mean_total" not in report


def test_all_v5_runs_are_comparable_but_cannot_mix_with_v4(runs):
    roots, _ = runs
    for i, root in enumerate(roots):
        path = root / "manifest.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), action_trace_version=5)))
        report = stability.compare(roots)
        assert report["comparable"] == (i == 2)
