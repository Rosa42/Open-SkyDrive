"""Read-only full-24 cross-check. Run with Python -B. No desktop or model calls."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from zipfile import ZipFile

SOURCE = "96ccd9b7371e84f04180b69d334fd91ce3f9b7b8"
REVIEW = "f713b25e786abd21837487be7e83efca65019e1e"
REPORT = "benchmarks/decision_studies/system-integration/full-24.json"


def require(ok, name):
    if not ok:
        raise ValueError(name)


def move_timing(sent):
    """Compare adjacent move dispatches inside each task, without bridging strokes."""
    pairs = [(a, b) for a, b in zip(sent, sent[1:], strict=False) if a["op"] == b["op"] == "move"]
    gaps = [b["dispatch_ms"] - a["dispatch_ms"] for a, b in pairs]
    return {
        "pairs": len(gaps),
        "new_frame": sum(b["seq"] > a["seq"] for a, b in pairs),
        "under_250_ms": sum(gap < 250 for gap in gaps),
        "median_ms": round(median(gaps), 2) if gaps else None,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    cli.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Raw full-24 directory containing the original traces, sources and manifest",
    )
    cli.add_argument("--cadence", action="store_true", help="Optional synthetic test using project dependencies")
    opt = cli.parse_args()
    repo, root = opt.repo.resolve(), opt.run.resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    ref = json.loads(git("show", REVIEW + ":" + REPORT))
    raw_manifest = (root / "manifest.json").read_bytes()
    require(sha256(raw_manifest).hexdigest() == ref["manifest_sha256"], "manifest mismatch")
    manifest = json.loads(raw_manifest)
    require(sha256((root / "sources.zip").read_bytes()).hexdigest() == manifest["archive_sha256"], "archive mismatch")
    counts = Counter()
    differ = []
    with ZipFile(root / "sources.zip") as archive:
        require(sorted(archive.namelist()) == sorted(manifest["source_hashes"]), "different file list")
        for name, digest in manifest["source_hashes"].items():
            raw = archive.read(name)
            require(sha256(raw).hexdigest() == digest, "source mismatch")
            pinned = git("show", SOURCE + ":" + name)
            require(raw.replace(b"\r\n", b"\n") == pinned.replace(b"\r\n", b"\n"), name)
            if raw != pinned:
                differ.append(name)
            counts["/".join(name.split("/")[:2])] += 1
    for name in ("audit.py", "action_trace.py"):
        path = "benchmarks/semantic_perception/" + name
        require(
            (repo / path).read_bytes().replace(b"\r\n", b"\n")
            == git("show", SOURCE + ":" + path).replace(b"\r\n", b"\n"),
            "audit code changed",
        )
    sys.path.insert(0, str(repo / "benchmarks/semantic_perception"))
    from audit import audit

    report = audit(root)
    require(report["complete"] and report["individual_count"] == 13 and not report["issues"], "run audit failed")
    require(report["run_id"] == ref["run_id"] and report["total"] == ref["total"] == 6587, "wrong run")
    require(set(report["tasks"]) == set(ref["tasks"]) and len(ref["tasks"]) == 13, "task mismatch")
    totals = Counter()
    table = {}
    for task, info in ref["tasks"].items():
        trace = (root / task / "trace.jsonl").read_bytes()
        require(sha256(trace).hexdigest() == info["trace_sha256"], "trace mismatch")
        events = [json.loads(line) for line in trace.splitlines()]
        require(report["tasks"][task]["score"] == info["score"], "score mismatch")
        freq = Counter(e["event"] for e in events)
        props = {e["proposal_id"]: e["command"] for e in events if e["event"] == "proposed"}
        sent = [e for e in events if e["event"] == "sent"]
        delivered = [props[e["proposal_id"]] for e in sent]
        require(len(props) == freq["proposed"], "non-unique proposals")
        metrics = {
            k: freq[k]
            for k in ("frame", "proposed", "sent", "denied", "safety_release", "plan", "decision", "readback")
        }
        preparations = [e["counts"] for e in events if e["event"] == "decision_preparation"]
        require(len(preparations) <= 1, "duplicate preparation counters")
        counters = preparations[0] if preparations else {}
        require(counters == info.get("preparation", {}), "preparation mismatch")
        metrics.update({k: counters.get(k, 0) for k in ("scheduled", "matched_ready")})
        totals.update(metrics)
        timing = events[-1]["summary"]
        table[task] = dict(
            score=info["score"],
            **metrics,
            effective_hz=round(timing["frames"] / timing["elapsed_s"], 1),
            loop_p95_ms=timing["capture_processing_loop_ms_p50_p95"][1][-1],
            operations=Counter(c["op"] for c in delivered),
            moves=move_timing(sent),
            sources=Counter(c.get("source") or "(untagged)" for c in delivered),
            choices={name: num for name, num in freq.items() if name.endswith("_choice")},
            trajectory=[
                {k: e.get(k) for k in ("forecasts", "matched", "censored")}
                for e in events
                if e["event"] == "trajectory_forecast"
            ],
        )
    out = dict(
        run=report["run_id"],
        source=SOURCE,
        review=REVIEW,
        product_files_changed=git(
            "diff", "--name-only", SOURCE, REVIEW, "--", "src", "app", "scripts", "pyproject.toml"
        )
        .decode()
        .splitlines(),
        scripts=[name for name in manifest["source_hashes"] if name.startswith("scripts/")],
        total=report["total"],
        issues=report["issues"],
        source_counts=counts,
        newline_only=len(differ),
        manifest=ref["manifest_sha256"],
        totals=totals,
        tasks=table,
    )
    if opt.cadence:
        from unittest.mock import patch
        from types import SimpleNamespace

        sys.path[:0] = [str(repo / "src"), str(repo / "benchmarks/decision_studies/system-integration")]
        import cadence

        out["synthetic"] = []
        for fps, gap in [(4, 120), (4, 250), (3.99, 250), (3, 250), (3, 375)]:
            with patch.object(cadence, "Config", lambda fps=fps: SimpleNamespace(fps=fps)):
                samples = cadence.run(max_gap_ms=gap)[1:6]
                out["synthetic"].append(
                    dict(
                        fps=fps,
                        max_gap_ms=gap,
                        steps=len(samples),
                        resets=sum(r["reset"] == "time_gap" for r in samples),
                        retained=sum(r["prior"] for r in samples),
                        current_at_151=sum(r["current_at_151"] for r in samples),
                    )
                )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
