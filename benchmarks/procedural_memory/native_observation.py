"""Native Windows acceptance with our own non-displayable HWND_MESSAGE windows.

No interactive desktop, global hook, foreground switch, keyboard or pointer.
Exercises real Win32 control binding, notifications and a temporary TraceStore.
The hands-off harness deliberately excludes the interactive foreground gate.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from procedural_memory.contract import Profile
from procedural_memory.mining import Miner
from procedural_memory.trace import TraceStore
from procedural_memory import windows_source as source

_CANARY = "OnlyInInput_42p7"
_CLASS = "PMIsolatedObservation"


@contextmanager
def message_form():
    import win32api
    import win32con as c
    import win32gui as gui

    calls = []

    def events(hwnd, message, wp, lp):
        if message == c.WM_COMMAND and (wp & 65535) == 20 and wp >> 16 == 0:
            calls.append("run")
            # The fixture explicitly publishes the invocation signal. BM_CLICK
            # can request foreground activation even on a message-only root.
            send = ctypes.WinDLL("user32").NotifyWinEvent
            send.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_long, ctypes.c_long]
            send(0x8013, lp, c.OBJID_CLIENT, 0)
        return gui.DefWindowProc(hwnd, message, wp, lp)

    cls = gui.WNDCLASS()
    cls.lpfnWndProc = events
    cls.hInstance = win32api.GetModuleHandle(None)
    cls.lpszClassName = _CLASS
    atom = gui.RegisterClass(cls)
    root = gui.CreateWindowEx(c.WS_EX_NOACTIVATE, atom, "", 0, 0, 0, 400, 300, -3, 0, cls.hInstance, None)
    try:
        if gui.IsWindowVisible(root):
            raise AssertionError("isolated fixture unexpectedly displayable")

        def child(kind, text, i):
            return gui.CreateWindow(
                kind, text, c.WS_CHILD | c.WS_VISIBLE, 5, 20 * i, 100, 18, root, i, cls.hInstance, None
            )

        child("STATIC", "&Input", 1)
        edit = child("EDIT", "", 2)
        button = child("BUTTON", "Run", 20)
        status = child("STATIC", "Idle", 3)
        image = source.window_image(root)
        profile = Profile(
            f"{Path(image).name}/{_CLASS}".lower(),
            source.image_version(image),
            "run",
            ("Input",),
            ("Run",),
            {key: key.title() for key in ("idle", "checking", "valid", "invalid", "ready")},
        )
        yield (root, edit, button, status), calls, profile
    finally:
        gui.DestroyWindow(root)
        gui.UnregisterClass(atom, cls.hInstance)


def _run(store, i):
    import win32api
    import win32con as c
    import win32gui as gui

    with message_form() as ((root, edit, button, status), calls, profile):
        owner = source._Owner(root, os.getpid(), win32api.GetCurrentThreadId(), 1)
        controls, state = source._layout(root, profile)
        assert controls.edits == (edit,) and controls.buttons == (button,) and controls.status == status
        stream = source._Stream(
            store,
            profile,
            "routine" if i % 2 else "demo",
            start=source._now(),
            seconds=30,
            state=state,
            parent=None,
        )
        expected = []
        with source._Events(owner, controls) as events:

            def drain():
                deadline = time.monotonic() + 0.4
                while time.monotonic() < deadline:
                    batch = events.drain()
                    if batch:
                        fresh, visible = source._layout(root, profile)
                        if fresh != controls:
                            raise AssertionError("control changed")
                        source._apply(stream, batch, visible, now=source._now())
                        return
                    time.sleep(0.002)
                raise AssertionError("native notification missing")

            def show(name):
                gui.SetWindowText(status, name.title())
                drain()
                expected.append(("state", name))

            def invoke(before):
                gui.SendMessage(root, c.WM_COMMAND, 20, button)
                drain()
                expected.append(("invoke", before))

            gui.SetWindowText(edit, _CANARY + str(i))
            drain()
            gui.SetWindowText(edit, _CANARY + str(i + 1))
            drain()
            expected.append(("edit", "idle"))
            show("checking")
            if i % 3 == 0:
                invoke("checking")
                show("invalid")
            show("valid")
            invoke("valid")
            if i % 3 == 2:
                invoke("valid")  # double invocation must survive coalescing
            show("ready")
        stream.finish(now=source._now())
        saved = store.events(stream.session)
        assert [(e.kind, e.state) for e in saved] == expected
        assert all(e.actor == ("app" if e.kind == "state" else "unknown") for e in saved)
        assert len(calls) == sum(e.kind == "invoke" for e in saved)
        gui.SendMessage(edit, c.EM_SETPASSWORDCHAR, ord("*"), 0)
        try:
            source._layout(root, profile)
        except source._Boundary:
            pass
        else:
            raise AssertionError("dynamic password control accepted")
        return {"case": i, "invokes": len(calls), "events": len(saved)}


def run(count=30):
    with TemporaryDirectory(prefix="pm-observe-") as folder:
        store = TraceStore(Path(folder) / "traces.sqlite")
        rows = [_run(store, i) for i in range(count)]
        drafts = Miner(store).process()
        kinds = sorted({draft.pattern.kind for draft in drafts})
        if count >= 3:
            assert kinds == ["guard", "program", "recovery", "semantic"]
        for file in Path(folder).iterdir():
            if file.is_file():
                data = file.read_bytes()
                assert _CANARY.encode() not in data and _CANARY.encode("utf-16-le") not in data
        return {
            "source": "HWND_MESSAGE: native edit/status events, application-announced invocation via WM_COMMAND",
            "limits": "no foreground, human, lock-screen or production desktop validation",
            "sessions": len(rows),
            "events": sum(r["events"] for r in rows),
            "button_notifications_matched": sum(r["invokes"] for r in rows),
            "password_rejections": len(rows),
            "draft_kinds": kinds,
            "observations": rows,
        }


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":")))
