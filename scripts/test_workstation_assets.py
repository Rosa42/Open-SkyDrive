"""No network, no dependency on the development PC's models."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import workstation_assets as assets


class Assets(unittest.TestCase):
    def test_network_disabled_preflight_and_cache(self):
        with TemporaryDirectory() as d, patch("workstation_assets.urlopen", side_effect=AssertionError("network")):
            root = Path(d)
            cache = root / "cache"
            cache.mkdir()
            raw = b"unit test"
            sha = hashlib.sha256(raw).hexdigest()
            spec = {
                "url": "https://example.invalid/demo.bin",
                "sha256": sha,
                "files": {"fixed.bin": sha},
                "kind": "file",
            }
            out = root / "models"
            self.assertFalse(assets.ready(out, spec))
            (cache / "demo.bin").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                assets.install(out, spec, cache)
            self.assertFalse((out / "fixed.bin").exists())
            (cache / "demo.bin").write_bytes(raw)
            assets.install(out, spec, cache)
            self.assertTrue(assets.ready(out, spec))
            (out / "fixed.bin").write_bytes(b"private")
            with self.assertRaises(FileExistsError):
                assets.install(out, spec, cache)
            self.assertEqual((out / "fixed.bin").read_bytes(), b"private")

    def test_ocr_is_reproducible_and_still_pinned(self):
        from screen_control.worker import OCR_SOURCE, _pinned_ocr

        lab = Path(__file__).resolve().parents[1] / "packaging" / "ppocr"
        self.assertEqual(assets.digest(lab / "ocr.py"), OCR_SOURCE)
        with TemporaryDirectory() as d:
            test = Path(d) / "ppocr"
            exe = test / ".venv" / "Scripts" / "python.exe"
            exe.parent.mkdir(parents=True)
            exe.touch()
            script = test / "ocr.py"
            script.write_bytes((lab / "ocr.py").read_bytes())
            self.assertEqual(_pinned_ocr((test,)), (exe, script))
            script.write_text("tampered", encoding="utf8")
            from screen_control.core import Refused

            with self.assertRaises(Refused):
                _pinned_ocr((test,))
