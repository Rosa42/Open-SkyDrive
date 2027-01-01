"""Offline preflight tests. No external checkout, model, VMware or user settings required."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.procedural_memory import pm_preflight as p


class PreflightTests(unittest.TestCase):
    def test_unconfigured_does_not_start_anything_or_print_private_data(self):
        secret = "private-test-value"
        with (
            patch.dict(os.environ, {"OSWORLD_VM_SECRET_MOUNTS": secret}),
            patch.object(p, "locate_vmrun", return_value=None),
            patch.object(subprocess, "Popen", side_effect=AssertionError),
        ):
            report = p.inspect_host(vmx=Path(secret), snapshot=secret + " ")
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["launched_episodes"], 0)
        self.assertEqual(report["planned"], {"calibration": 90, "comparison": 120})
        self.assertEqual(report["checks"]["policy_model_pair"], "not_configured")
        self.assertEqual(report["checks"]["vmrun"], "not_detected")
        self.assertEqual(report["checks"]["dedicated_vmx"], "invalid")
        self.assertEqual(report["checks"]["snapshot_name"], "invalid")
        self.assertIn("secret_mount_variable", report["blockers"])
        self.assertNotIn(secret, json.dumps(report))

    def test_inventory_only_even_when_all_static_checks_pass(self):
        with (
            patch.dict(os.environ, {"OSWORLD_VM_SECRET_MOUNTS": ""}),
            patch.object(p, "sources", return_value={"state": "matched"}),
            patch.object(p, "file_state", return_value="present"),
            patch.object(p, "model", return_value="matched"),
            patch.object(p.importlib.util, "find_spec", return_value=object()),
        ):
            report = p.inspect_host(vmx=Path.cwd() / "example.vmx", snapshot="ready", vmrun=Path("vmrun.exe"))
        self.assertEqual(report["status"], "runtime_unverified")
        self.assertEqual(report["blockers"], [])
        self.assertIn("exclusive_vm_and_unique_snapshot", report["runtime_checks_required"])

    def test_model_pair_is_verified_not_just_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {n: hashlib.sha256(n.encode()).hexdigest() for n in ("model", "vision")}
            (root / "model").write_bytes(b"model")
            self.assertEqual(p.model(root, files), "missing")
            (root / "vision").write_bytes(b"wrong")
            self.assertEqual(p.model(root, files), "digest_mismatch")
            (root / "vision").write_bytes(b"vision")
            self.assertEqual(p.model(root, files), "matched")

    def test_blob_allows_only_newline_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "source.py"
            oid = hashlib.sha1(b"blob 2\0a\n", usedforsecurity=False).hexdigest()
            file.write_bytes(b"a\r\n")
            self.assertTrue(p.same_blob(file, oid))
            file.write_bytes(b"b\r\n")
            self.assertFalse(p.same_blob(file, oid))

    def test_revision_and_unavailable_git_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(p.sources(root, "locked", "", set())["state"], "missing_checkout")
            (root / ".git").mkdir()
            with patch.object(p, "git", return_value=b"other\n"):
                self.assertEqual(p.sources(root, "locked", "", set())["state"], "wrong_revision")
            with patch.object(p, "git", side_effect=FileNotFoundError("private")):
                self.assertEqual(p.sources(root, "locked", "", set()), {"state": "unverified_checkout"})

    def test_pinned_tasks_alone_cannot_substitute_for_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            (root / "evaluation_examples").mkdir()
            ids = [f"{i:03}" for i in range(360)]
            manifest = "evaluation_examples/test_nogdrive.json"
            (root / manifest).write_text(json.dumps({"test": ids}), encoding="utf-8")
            keys = ["test/" + i for i in ids]
            digest = hashlib.sha256("\n".join(keys).encode()).hexdigest()
            names = [
                manifest,
                *[f"evaluation_examples/examples/{k}.json" for k in keys],
                "desktop_env/desktop_env.py",
                "desktop_env/evaluators/metrics/__init__.py",
            ]
            tree = "".join(f"100644 blob abc\t{name}\n" for name in names).encode()
            for matching in (True, False):
                with (
                    patch.object(p, "git", side_effect=[b"pinned", tree]),
                    patch.object(
                        p, "same_blob", side_effect=lambda path, _, ok=matching: ok or path.name != "__init__.py"
                    ),
                ):
                    result = p.sources(root, "pinned", digest, set(keys[:30]))
                self.assertEqual(result["tasks_matched"], 360)
                self.assertEqual(result["state"], "matched" if matching else "drift")


if __name__ == "__main__":
    unittest.main()
