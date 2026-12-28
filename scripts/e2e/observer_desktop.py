"""Live UIA test against a fresh, isolated local fixture. Never calls real Step.launch."""

import os
import time
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4
import win32gui as wg
import win32process as wp
from observer import windows as reader
from observer import panel
from observer.service import Observer
from pill_ui import tk, Pill
import local_guides as g

BASE = Path.cwd()


def check(kind):
    chromium = Path(os.environ["FREEFALL_TEST_CHROMIUM"])
    if not chromium.is_file() or not chromium.is_absolute():
        raise ValueError("Set FREEFALL_TEST_CHROMIUM to the absolute path of the local Chromium test binary")
    (BASE / ".scratch").mkdir(exist_ok=True)
    nonce = "FFFixture" + uuid4().hex[:10]
    html = """<!doctype html><meta charset="utf-8"><title>NAME</title>
<style>body{font:18px system-ui;background:#eee;color:#162c24}button{background:#25543c;color:white;font-size:22px;border:0;border-radius:32px;padding:0; width:44px;height:44px}</style>
<main class="thread-scroll-container" role="region" aria-label="test" style="height:90vh">
<div style="margin:20px">Freefall · 本地状态测试<br><small>不会发送或执行操作</small></div>
<button id="go" style="position:absolute;bottom:35px;right:80px" class="size-token-button-composer" aria-label="停止">■</button>
</main>
<script>
let b=document.getElementById("go");
setTimeout(()=>{b.setAttribute("aria-label","NEXT"); b.textContent="↑";},4800);
</script>""".replace("NAME", nonce).replace("NEXT", kind)
    with TemporaryDirectory(dir=BASE / ".scratch", ignore_cleanup_errors=True) as tmp:
        dst = Path(tmp).resolve()
        assert dst.parent == (BASE / ".scratch").resolve()
        url = dst / "fixture.html"
        url.write_text(html, encoding="utf8")
        p = subprocess.Popen(
            [
                str(chromium),
                "--app=" + url.as_uri(),
                "--user-data-dir=" + str(dst / "profile"),
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-networking",
                "--disable-sync",
                "--disable-extensions",
                "--disable-component-update",
                "--window-size=490,410",
                "--window-position=250,300",
                "--force-renderer-accessibility",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        target = None
        root = None
        app = None

        def enum(h, items):
            if wg.IsWindowVisible(h) and wg.GetWindowText(h).startswith(nonce):
                items.append((h, wp.GetWindowThreadProcessId(h)[1]))

        try:
            for _ in range(100):
                hs = []
                wg.EnumWindows(enum, hs)
                if hs:
                    target = hs[0]
                    break
                time.sleep(0.08)
            if not target:
                raise RuntimeError("fixture not started")
            h, pid = target

            def fixture(x, y):
                return (
                    (x, y) == target
                    and wp.GetWindowThreadProcessId(x)[1] == y
                    and wg.GetWindowText(x).startswith(nonce)
                )

            # Only replace target validation with the dedicated test window; all Windows UIA and frame reads are real.
            states = []
            with (
                patch.object(reader, "is_codex", side_effect=fixture),
                patch.object(g.Step, "launch") as dispatch,
                patch("pill_local_ui.messagebox.askyesno", return_value=True),
                patch.object(
                    panel, "Observer", side_effect=lambda target, **kw: Observer(target, directory=dst / "db", **kw)
                ),
            ):
                root = tk.Tk()
                root.withdraw()
                app = Pill(root)
                app.target = target
                app.local_panel.log = lambda *args, **kw: None
                app.entry.insert(0, "等待 Codex 空闲后打开计算器")
                app.run(True)
                start = time.monotonic()
                while time.monotonic() - start < 10 and app.busy:
                    root.update()
                    obs = app.local_panel.perception.active
                    if obs and obs.latest and (not states or obs.latest.state != states[-1]):
                        states.append(obs.latest.state)
                        print("observed", obs.latest.state, flush=True)
                    time.sleep(0.02)
                msg = app.note.get()
                print("RESULT", kind, states, dispatch.call_count, msg[:45], flush=True)
                assert "running" in states
                assert dispatch.call_count == (1 if kind == "发送" else 0)
                if kind == "允许一次":
                    assert "审批" in msg
                if kind == "重试":
                    assert "错误" in msg
        finally:
            if root:
                if app:
                    app.stop()
                for token in root.tk.call("after", "info"):
                    root.after_cancel(token)
                root.destroy()
            hs = []
            wg.EnumWindows(enum, hs)
            for handle, procid in hs:
                if (handle, procid) == target and wg.GetWindowText(handle).startswith(nonce):
                    wg.PostMessage(handle, 0x10, 0, 0)
            try:
                p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                pass


if __name__ == "__main__":
    check("发送")
    check("允许一次")
    check("重试")
