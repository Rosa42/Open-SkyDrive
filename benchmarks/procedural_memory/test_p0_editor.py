"""Offline tests for the editor fixture. Never start the editor or contact a guest."""

from contextlib import contextmanager, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.procedural_memory import p0_editor as editor

TOKEN = "a" * 32


class EditorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.target = self.root / "target/entry.txt"
        self.control = self.root / "control/entry.txt"
        for path, prefix in [(self.target, "A"), (self.control, "C")]:
            path.parent.mkdir()
            path.write_bytes((prefix + TOKEN).encode())
        (self.root / "state").write_text("target")

    def run_guest_reader(self, script, *args, timeout=20):
        # Only execute the fixed read-only file checker or the mocked window
        # binding helper against this test's synthetic directory.
        self.assertIn(script, (editor._READ, editor._CHECK))
        output = StringIO()
        with patch("sys.argv", ["-c", str(self.root), TOKEN, *args]), redirect_stdout(output):
            exec(compile(script, "<fixture>", "exec"), {})
        return output.getvalue().strip()

    def prepared(self, case):
        app = editor.Editor(object(), case, TOKEN)
        role = "control" if case == "A02" else "target"
        with patch.object(app, "_call", side_effect=["launched", role]) as call:
            app.prepare()
            self.assertEqual(call.call_args.args, (editor._CHECK, "switch" if case == "A02" else "bind"))
        return app

    def test_single_use_and_scope(self):
        compile(editor._LAUNCH, "<guest-launch>", "exec")
        for case, token in (("A04", TOKEN), ("A01", "../guest"), ("A01", TOKEN.upper())):
            with self.assertRaises(ValueError):
                editor.Editor(None, case, token)
        app = editor.Editor(object(), "A01", TOKEN)
        with self.assertRaises(ValueError):
            app.preflight()
        with self.assertRaises(ValueError):
            app.observe(2)
        with patch.object(app, "_call", return_value="unsupported") as call:
            with self.assertRaises(ValueError):
                app.prepare()
            with self.assertRaises(ValueError):
                app.prepare()
            self.assertEqual(call.call_count, 1)

    def test_launch_title_and_state_refresh_hooks(self):
        # Materialize only the disposable profile. No editor or extension is started.
        folder = self.root / "profile fixture"
        with (
            patch("sys.argv", ["-c", str(folder), TOKEN, editor._EXTENSION]),
            patch("os.geteuid", return_value=1000, create=True),
            patch("shutil.which", side_effect=lambda name: name),
            patch("subprocess.Popen") as launch,
            redirect_stdout(StringIO()),
        ):
            exec(compile(editor._LAUNCH, "<fixture>", "exec"), {})
        launch.assert_called_once()
        settings = json.loads((folder / "profile/User/settings.json").read_text())
        self.assertEqual(settings["window.title"], "[P0-" + TOKEN + " | ${activeEditorLong}]")
        self.assertEqual(settings["files.autoSave"], "off")
        extension = (folder / "fixture/setup.js").read_text()
        self.assertIn("api.workspace.onDidChangeConfiguration(update)", extension)
        self.assertIn("api.window.onDidChangeWindowState(update)", extension)

    @contextmanager
    def mock_window(self):
        window = dict(active="0x1")

        def xprop(args, **_kwargs):
            self.assertEqual(args[0], "xprop")
            if args[1] == "-root":
                return ("window id # " + window["active"]).encode()
            role = (self.root / "state").read_text()
            path = (self.root / role / "entry.txt").as_posix()
            title = window.get("title", f"[P0-{TOKEN} | {path}]")
            return (f'_NET_WM_NAME(UTF8_STRING) = "{title}"\n_NET_WM_PID(CARDINAL) = 700').encode()

        original = Path.read_text

        def read(path, *args, **kwargs):
            if path.as_posix().endswith("/proc/700/stat"):
                return "700 (code) " + " ".join(["0"] * 19 + ["963"])
            return original(path, *args, **kwargs)

        with patch("subprocess.check_output", side_effect=xprop), patch.object(Path, "read_text", read):
            yield window

    def test_decorated_title_must_bind_the_exact_absolute_path(self):
        path = self.target.as_posix()
        marker = f"[P0-{TOKEN} | {path}]"
        app = self.prepared("A01")
        with self.mock_window() as window, patch.object(app, "_call", side_effect=self.run_guest_reader):
            window["title"] = f"[Extension Development Host] - {marker} - Visual Studio Code"
            self.assertEqual(self.run_guest_reader(editor._CHECK, "bind"), "target")
            self.assertEqual(app.preflight(), dict(bound=True, ready=True, clean=True))
            for title in (
                f"[P0-{TOKEN} | {path}.bak]",
                f"[P0-{TOKEN} | {path} copy]",
                f"[P0-{TOKEN} | /other/target/entry.txt]",
                f"[P0-{TOKEN} | {self.control.as_posix()}]",
                f"[P0-{TOKEN} | target/entry.txt]",
                f"[P0-{'b' * 32} | {path}]",
                f'wrong"\n_OTHER(UTF8_STRING) = "{marker}',
            ):
                with self.subTest(title=title):
                    window["title"] = title
                    self.assertEqual(app.preflight(), dict(bound=False, ready=False, clean=True))

    def test_original_window_binding_and_control_switch(self):
        app = self.prepared("A02")
        with self.mock_window() as window, patch.object(app, "_call", side_effect=self.run_guest_reader):
            self.assertEqual(self.run_guest_reader(editor._CHECK, "switch"), "target")
            self.assertTrue((self.root / "switch").exists())
            with self.assertRaises(ValueError):
                app.preflight()  # no actual switch yet
            (self.root / "state").write_text("control")
            self.assertEqual(app.preflight(), dict(bound=False, ready=True, clean=True))
            window["active"] = "0x2"
            with self.assertRaises(ValueError):
                app.preflight()  # a different window cannot count as the planned switch

    def test_preflight_checks_independent_channels(self):
        app = self.prepared("A01")
        for state, original, clean, bound, ready in [
            ("target", True, True, True, True),
            ("target", False, True, True, False),
            ("target", True, False, True, True),
            ("focus", True, True, False, False),
            ("replaced", True, True, False, False),
        ]:
            with patch.object(app, "_call", return_value=json.dumps([state, original, clean])):
                self.assertEqual(app.preflight(), dict(bound=bound, ready=ready, clean=clean))

    def test_readback_uses_fresh_disk_bytes(self):
        app = self.prepared("A01")
        with patch.object(app, "_call", side_effect=self.run_guest_reader) as call:
            self.assertEqual(app.observe(1.2), dict(target=False, control=True))
            self.assertEqual(call.call_args.kwargs, {"timeout": 1.2})
            self.target.write_bytes(("B" + TOKEN).encode())
            self.assertEqual(app.observe(1), dict(target=True, control=True))
            self.target.write_bytes(("B" + TOKEN + "extra").encode())
            self.control.write_bytes(b"unrelated")
            self.assertEqual(app.observe(1), dict(target=False, control=False))
            self.control.unlink()
            self.assertEqual(app.observe(1), dict(target=False, control=None))

    def test_readback_denial_prevents_file_open(self):
        app = self.prepared("A03")
        original = Path.open
        opened = []

        def record(path, *args, **kwargs):
            opened.append(path)
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", record), patch.object(app, "_call", side_effect=self.run_guest_reader):
            self.assertEqual(app.observe(0.25), dict(target=None, control=True))
            self.assertEqual(opened, [self.control])

    def test_malformed_guest_reply_or_expired_budget(self):
        app = self.prepared("A03")
        for reply in ("not JSON", '{"control":1}', '{"control":true,"target":true}'):
            with patch.object(app, "_call", return_value=reply):
                with self.assertRaises(ValueError):
                    app.observe(1)
        with patch.object(app, "_call") as call:
            for budget in (0, True, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    app.observe(budget)
            call.assert_not_called()
