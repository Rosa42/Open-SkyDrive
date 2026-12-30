"""Read-only audit of ONE run_local output tree. Standard library only.

No controller, browser or game code is imported. Only aggregate public scores
and integrity diagnostics leave this process. The run bindings detect accidental
mixing, not forgery by a party able to rewrite the entire output tree.
"""

import argparse
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct
import zipfile

if __package__:
    from .action_trace import verify as check_actions
else:
    from action_trace import verify as check_actions

TASKS = "A1 A2 B1 B2 B3 C1 C2 D1 D2 E1 E2 E3 E4".split()
# Only IDs seen in actual, independently matched public settlement downloads.
KNOWN = {
    "A1": "A1-cups",
    "A2": "penguin",
    "B1": "that",
    "B2": "chorus",
    "B3": "foley",
    "C1": "stop",
    "C2": "studio",
    "D1": "courier",
    "D2": "festival",
    "E1": "duet",
    "E2": "desk",
    "E4": "robot",
    "E3": "mask",
}


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def distinct(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate_json_key")
    return obj


def parse(raw):
    obj = json.loads(raw, object_pairs_hook=distinct)
    require(isinstance(obj, dict), "invalid_object")
    return obj


def read(root, name):
    file = root / name
    require(file.resolve().parent == root and not file.is_symlink(), "redirected_record")
    return file.read_bytes()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def stamp(value):
    dt = datetime.fromisoformat(value)
    require(dt.tzinfo is not None, "timestamp_without_offset")
    return dt.timestamp()


def points(n):
    return type(n) is int and 0 <= n <= 1000


def public_score(task, report):
    """Independently recompute each public score. Ignore gameplay payloads."""
    rows = report["rounds"]
    require(report["mode"] == "ladder" and isinstance(rows, list), "wrong_mode")
    if task == "A1":
        identity, summary = report["game"], report["summary"]
        require(identity == KNOWN["A1"] and report["player"]["type"] == "agent", "wrong_role_or_task")
        require(report.get("lang", "en") == "en", "wrong_language")
        require(len(rows) == summary["rounds"] == 10 and summary["max"] == 1000, "wrong_round_count")
        for i, row in enumerate(rows):
            require(row["level"] == i // 2 + 1 and type(row["correct"]) is bool, "wrong_round")
            require(points(row["points"]), "wrong_points")
        score = sum(row["points"] for row in rows)
        require(sum(row["correct"] for row in rows) == summary["correct"], "wrong_pass_count")
        require(points(report["score"]) and score == report["score"] == summary["score"], "score_mismatch")
        first, last = stamp(report["startedAt"]), stamp(report["endedAt"])
    else:
        identity = report["id"]
        require(isinstance(identity, str) and identity.strip(), "missing_public_id")
        require(identity == KNOWN.get(task, identity), "wrong_export_task")
        require(task in KNOWN or identity not in KNOWN.values(), "misplaced_known_export")
        require(report["complete"] is True and report["initialLevel"] == 1, "incomplete")
        require(report["lang"] == "en" and report["role"] == "agent", "wrong_role_or_language")
        require(len(rows) == report["valid"] == 5, "wrong_round_count")
        dates = []
        for i, row in enumerate(rows, 1):
            require(all(row[k] == report[k] for k in ("id", "role", "lang", "mode")), "mixed_rounds")
            require(row["level"] == i and row["voided"] is False, "wrong_round")
            require(points(row["score"]) and type(row["pass"]) is bool, "invalid_round_score")
            dates.append(stamp(row["date"]))
        require(all(a < b for a, b in zip(dates, dates[1:])), "wrong_round_order")
        first, last = dates[0], dates[-1]
        score = round(sum(row["score"] for row in rows) / 5)
        require(sum(row["pass"] for row in rows) == report["passed"], "wrong_pass_count")
        require(points(report["average"]) and score == report["average"], "score_mismatch")
    require(first < last, "invalid_export_times")
    return score, identity, first, last


def check_trace(raw, attempt, manifest_hash):
    events = [parse(line) for line in raw.decode("utf-8-sig").splitlines()]
    types = [row["event"] for row in events]
    for event in ("instructions", "start", "end"):
        require(types.count(event) == 1, "missing_or_repeated_event")
    start = types.index("start")
    require(types.index("instructions") < start and types[-1] == "end", "wrong_trace_order")
    require(events[-1]["summary"] == attempt, "trace_attempt_mismatch")
    require(types.count("sent") == attempt["dispatched"], "dispatch_count_mismatch")
    require(types.count("proposed") == types.count("sent") + types.count("denied"), "unresolved_action")
    frames = [row["seq"] for row in events[start:] if row["event"] == "frame"]
    require(frames and frames[0] == 0 and frames[-1] < attempt["frames"], "missing_frames")
    require(all(a < b for a, b in zip(frames, frames[1:])), "frame_order")
    elapsed = attempt["elapsed_s"]
    require(math.isfinite(elapsed) and elapsed > 0, "invalid_duration")
    require(events[-1]["t"] - events[start]["t"] + 2 >= elapsed * 1000, "trace_duration")
    prompt = events[types.index("instructions")]["prompt"]
    require(isinstance(prompt, str) and prompt.strip(), "missing_instruction")
    prompt_hash = digest(prompt.encode("utf8"))
    if "run_id" in attempt:
        require(types.count("selection") == 1 and types[0] == "selection", "selection_missing")
        selected = events[0]
        require(selected["verified"] is True and selected["task"] == attempt["task"], "selection_mismatch")
        require(selected["run_id"] == attempt["run_id"], "trace_run_mismatch")
        require(selected["manifest_sha256"] == manifest_hash, "trace_manifest_mismatch")
        require(selected["prompt_sha256"] == prompt_hash, "instruction_mismatch")
        require(
            (selected["lang"], selected["role"], selected["mode"]) == ("en", "agent", "ladder"),
            "selection_settings",
        )
    else:
        require("selection" not in types, "unbound_selection")
    return prompt_hash


def check_one(folder, task, run_id, manifest_hash, previous):
    require(folder.resolve() == folder and folder.is_dir(), "missing_or_redirected_task")
    attempt = parse(read(folder, "attempt.json"))
    require(attempt["task"] == task and attempt["status"] == "ended", "unfinished_or_wrong_task")
    require(points(attempt["score"]), "invalid_attempt_score")
    require(attempt.get("run_id") == run_id, "attempt_run_mismatch")
    prompt_hash = check_trace(read(folder, "trace.jsonl"), attempt, manifest_hash)
    screen, download = read(folder, "result.png"), read(folder, "result.json")
    require(
        screen.startswith(b"\x89PNG\r\n\x1a\n") and struct.unpack(">II", screen[16:24]) == (1280, 800), "invalid_screen"
    )
    if run_id:
        require(attempt["screen_sha256"] == digest(screen), "screenshot_replaced")
        require(attempt["result_sha256"] == digest(download), "download_replaced")
        require(attempt["valid"] == (10 if task == "A1" else 5), "attempt_count_mismatch")
    score, identity, first, last = public_score(task, parse(download))
    require(score == attempt["score"], "attempt_score_mismatch")
    require(first >= previous and last - first <= attempt["elapsed_s"] + 2, "run_time_mismatch")
    return score, identity, prompt_hash, last


def archived_prompts(raw, source):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = archive.namelist()
        require(len(names) == len(source) and set(names) == source.keys(), "archive_members")
        for entry in archive.infolist():
            require(
                entry.file_size <= 10_000_000 and digest(archive.read(entry)) == source[entry.filename],
                "archive_member_hash",
            )
        docs = parse(archive.read("benchmarks/semantic_perception/arena_prompts.json"))
        require(
            set(docs) == set(TASKS) and all(isinstance(v, str) and v.strip() for v in docs.values()),
            "archive_catalogue",
        )
    return {k: digest(v.encode("utf8")) for k, v in docs.items()}


def model_evidence(manifest):
    """The file digests identify a configuration, not a resident service process."""
    evidence = manifest.get("provenance", {})
    if evidence.get("schema") != 1 or not evidence.get("runtime", {}).get("python"):
        return False
    models = evidence.get("models", {})
    expected = {
        "sonic": {"backbone_wasm_q4.onnx", "heads.onnx", "tokenizer.json.xz", "tokenizer.json"},
        "qwen": {"gguf", "llama_server"},
        "ocr": {"detector", "recognizer", "dictionary"},
    }
    if manifest["speech"]:
        expected["speech"] = {"tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx"}
    for name, required in expected.items():
        model = models.get(name, {})
        files = model.get("sha256", {})
        if model.get("issues") or files.keys() != required:
            return False
        if not all(re.fullmatch("[0-9a-f]{64}", value) for value in files.values()):
            return False
    return (
        models["sonic"].get("loaded_bytes_verified") is True
        and models["sonic"]["evidence"] == "loader_verified_bytes"
        and models["qwen"].get("service_weights_verified") is False
        and (not manifest.get("florence") or bool(models.get("florence", {}).get("sha256")))
    )


def audit(root):
    root = Path(root).resolve(strict=True)
    raw = read(root, "manifest.json")
    manifest, manifest_hash = parse(raw), digest(raw)
    requested, run_id = manifest["tasks"], manifest.get("run_id")
    version = manifest.get("action_trace_version")
    require(version is None or (type(version) is int and version in (1, 2, 3, 4, 5)), "unknown_action_trace")
    require(isinstance(requested, list) and requested and set(requested) <= set(TASKS), "invalid_tasks")
    require(len(requested) == len(set(requested)), "repeated_task")
    if "run_id" in manifest:
        require(isinstance(run_id, str) and re.fullmatch(r"[0-9a-f]{32}", run_id), "invalid_run_id")
    source = manifest["source_hashes"]
    require("benchmarks/semantic_perception/run_local.py" in source, "missing_driver_hash")
    require(all(re.fullmatch(r"[0-9a-f]{64}", h) for h in source.values()), "invalid_source_hash")
    previous = stamp(manifest["date"])
    issues, identities, prompts, verified = [], set(), set(), []
    if version and not model_evidence(manifest):
        issues.append("incomplete_model_provenance")
    tasks = {key: {"status": "not_run"} for key in TASKS}
    if not run_id:
        issues.append("legacy_no_run_binding")
    if manifest["speech"] is not True:
        issues.append("diagnostic_without_audio")
    expected = None
    if "archive_sha256" in manifest:
        raw_archive = read(root, "sources.zip")
        if digest(raw_archive) != manifest["archive_sha256"]:
            issues.append("source_archive_changed")
        else:
            try:
                expected = archived_prompts(raw_archive, source)
            except (OSError, ValueError, KeyError, zipfile.BadZipFile, RuntimeError):
                issues.append("archive_content_invalid")
        if manifest.get("arena", {}).get("ok") is not True:
            issues.append("arena_assets_unverified")
    if any(directory.is_dir() and directory.name not in requested for directory in root.iterdir()):
        issues.append("unexpected_attempt_directory")
    for task in requested:
        if not (root / task).exists():
            continue
        if not (root / task / "attempt.json").is_file():
            tasks[task] = {"status": "unsettled", "reason": "no_final_receipt"}
            continue
        try:
            score, identity, prompt, last = check_one(root / task, task, run_id, manifest_hash, previous)
            actions = None
            if version:
                lines = read(root / task, "trace.jsonl").decode("utf-8-sig").splitlines()
                actions = check_actions(
                    (parse(line) for line in lines),
                    require_release=version >= 2,
                    require_association_scope=version >= 3,
                    require_allocation_scope=version >= 4,
                    require_comparison_scope=version >= 5,
                )
            if expected is not None:
                require(prompt == expected[task], "wrong_archived_prompt")
            require(identity not in identities and prompt not in prompts, "reused_export_or_instruction")
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, struct.error) as exc:
            reason = str(exc) if type(exc) is ValueError and re.fullmatch("[a-z_]+", str(exc)) else "invalid_record"
            tasks[task] = {"status": "excluded", "reason": reason}
            continue
        previous = last
        identities.add(identity)
        prompts.add(prompt)
        verified.append(score)
        tasks[task] = {
            "status": "verified" if run_id else "legacy_individual",
            "score": score,
            "identity_check": "known_public_id" if task in KNOWN else "distinct_public_id",
        }
        if actions is not None:
            tasks[task]["actions"] = actions
    complete = len(verified) == len(TASKS) and not issues
    report = {
        "run_id": run_id,
        "manifest_sha256": manifest_hash,
        "complete": complete,
        "individual_count": len(verified),
        "issues": issues,
        "tasks": tasks,
    }
    if complete:
        report["total"] = sum(verified)
        report["mean"] = sum(verified) / len(TASKS)
        report["meets_500"] = sum(verified) >= 500 * len(TASKS)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live_folder", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.live_folder)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        print(json.dumps({"complete": False, "issues": ["invalid_or_missing_manifest"]}))
        return 2
    print(json.dumps(report, indent=2))
    return int(any(row["status"] == "excluded" for row in report["tasks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
