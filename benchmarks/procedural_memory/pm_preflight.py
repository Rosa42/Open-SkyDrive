"""Read-only OSWorld-Verified pilot inventory. No guest, model, network or setup execution.

Run with the intended evaluator Python, --osworld pointing to the frozen checkout
and --owl to the GUI-Owl GGUF directory. A clean static inventory is NOT a launch
permit. The trusted host still owns runtime evidence and must strip secret mounts.
Only print aggregate facts. Never print external paths, task text or exceptions.
"""

import argparse
import ast
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "decision_studies" / "osworld-perception"
PILOT_SHA = "e21564795dcde23631606f687eb930de714c32ee6ff12b6f8b50bb4ecc65e32f"
# Direct imports in pinned desktop_env.py, controllers/{python,setup}.py and local policy.
PROBES = ("gymnasium", "requests", "websocket", "playwright", "pydrive", "requests_toolbelt", "PIL")
RUNTIME = (
    "exclusive_vm_and_unique_snapshot",
    "isolated_guest_baseline_and_service",
    "locked_worker_and_policy_smoke",
    "empty_memory_reads_and_trial_receipts",
    "timeouts_recording_and_verified_cleanup",
)


def literal(source, key):
    for node in ast.parse((STUDY / source).read_bytes()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == key for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("missing pinned constant")


def pilot_keys():
    raw = (HERE / "osworld_pilot.csv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != PILOT_SHA:
        raise ValueError("pilot drift")
    return {f"{r['domain']}/{r['task_id']}" for r in csv.DictReader(io.StringIO(raw.decode("utf-8")))}


def git(repo, *args):
    # No checkout, optional locks, lazy downloads or replacements. No external repository code is imported.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0", GIT_NO_REPLACE_OBJECTS="1")
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(repo), *args],
        stderr=subprocess.DEVNULL,
        env=env,
        timeout=30,
    )


def same_blob(path, blob):
    if not path.is_file() or path.is_symlink():
        return False
    data = path.read_bytes().replace(b"\r\n", b"\n")
    # Git's blob identifier, allowing only text line ending conversion on Windows.
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest() == blob


def sources(repo, revision, manifest_sha, pilot):
    if repo is None:
        return {"state": "not_configured"}
    if not (repo / ".git").exists():
        return {"state": "missing_checkout"}
    try:
        if git(repo, "rev-parse", "HEAD").decode().strip() != revision:
            return {"state": "wrong_revision"}
        files = {}
        for entry in (
            git(repo, "ls-tree", "-r", revision, "--", "desktop_env", "evaluation_examples").decode().splitlines()
        ):
            info, name = entry.split("\t", 1)
            mode, kind, oid = info.split()
            if mode in ("100644", "100755") and kind == "blob":
                files[name] = oid
        manifest = "evaluation_examples/test_nogdrive.json"
        if not same_blob(repo / manifest, files[manifest]):
            return {"state": "manifest_drift"}
        tasks = json.loads((repo / manifest).read_bytes())
        keys = sorted(f"{d}/{i}" for d, ids in tasks.items() for i in ids)
        if len(keys) != 360 or hashlib.sha256("\n".join(keys).encode()).hexdigest() != manifest_sha:
            return {"state": "task_set_drift"}
        matched = 0
        for key in keys:
            name = f"evaluation_examples/examples/{key}.json"
            if same_blob(repo / name, files[name]):
                matched += 1
        code = [name for name in files if name.startswith("desktop_env/") and name.endswith(".py")]
        required = {"desktop_env/desktop_env.py", "desktop_env/evaluators/metrics/__init__.py"}
        clean = required.issubset(code) and all(same_blob(repo / name, files[name]) for name in code)
        good = matched == 360 and clean and len(pilot) == 30 and pilot.issubset(keys)
        return dict(
            state="matched" if good else "drift",
            tasks_matched=matched,
            pilot_in_manifest=len(pilot.intersection(keys)),
            tracked_python_files=len(code),
            tracked_python_matched=clean,
        )
    except (KeyError, ValueError, AttributeError, TypeError, OSError, subprocess.SubprocessError):
        return {"state": "unverified_checkout"}


def file_state(path):
    if path is None:
        return "not_configured"
    try:
        return "present" if path.is_file() and path.stat().st_size > 0 else "missing"
    except OSError:
        return "unreadable"


def model(folder, files):
    if folder is None:
        return "not_configured"
    try:
        for name, expected in files.items():
            with (folder / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    return "digest_mismatch"
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unreadable"
    return "matched"


def locate_vmrun():
    found = shutil.which("vmrun.exe")
    if found:
        return Path(found)
    for key in ("ProgramFiles(x86)", "ProgramFiles"):
        if os.environ.get(key):
            path = Path(os.environ[key]) / "VMware/VMware Workstation/vmrun.exe"
            if path.is_file():
                return path
    return None


def inspect_host(*, osworld=None, owl=None, vmx=None, snapshot=None, vmrun=None):
    rev = literal("check_cards.py", "REV")
    manifest = literal("check_cards.py", "TASK_SHA")
    pilot = pilot_keys()
    upstream = sources(osworld, rev, manifest, pilot)
    missing = [name for name in PROBES if importlib.util.find_spec(name) is None]
    vmx_state = file_state(vmx)
    if vmx and (not vmx.is_absolute() or vmx.suffix.lower() != ".vmx" or ".." in vmx.parts):
        vmx_state = "invalid"
    vmrun = vmrun or locate_vmrun()
    checks = {
        "upstream": upstream["state"],
        "evaluator_imports_sample": "missing" if missing else "present",
        "policy_model_pair": model(owl, literal("owl.py", "FILES")),
        "worktree_llama_server": file_state(HERE.parents[1] / ".tools/llama-cpp/llama-server.exe"),
        "vmrun": file_state(vmrun) if vmrun else "not_detected",
        "dedicated_vmx": vmx_state,
        "snapshot_name": "not_configured"
        if snapshot is None
        else "configured"
        if re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,127}", snapshot) and not snapshot.endswith(" ")
        else "invalid",
        "secret_mount_variable": "set" if os.getenv("OSWORLD_VM_SECRET_MOUNTS") else "clear",
    }
    blocked = [key for key, value in checks.items() if value not in ("matched", "present", "configured", "clear")]
    return dict(
        scope="static_inventory_only",
        status="blocked" if blocked else "runtime_unverified",
        evaluator_python=".".join(map(str, sys.version_info[:3])),
        upstream_revision=rev,
        manifest_sha256=manifest,
        pilot_sha256=PILOT_SHA,
        planned=dict(calibration=len(pilot) * 3, comparison=len(pilot) * 4),
        upstream=upstream,
        checks=checks,
        missing_imports=missing,
        blockers=blocked,
        runtime_checks_required=RUNTIME,
        launched_episodes=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osworld", type=Path)
    parser.add_argument("--owl", type=Path, default=os.getenv("OWL_GGUF") or None)
    parser.add_argument("--vmrun", type=Path)
    parser.add_argument("--vmx", type=Path)
    parser.add_argument("--snapshot")
    print(json.dumps(inspect_host(**vars(parser.parse_args())), indent=2))
