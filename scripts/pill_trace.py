"""Per-task diagnostic metadata. Never log text, prompts, URLs or window titles."""
import ctypes as c
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from freefall.act.focus import _win32, WindowsFrontApp
from freefall.private_dir import make_private_dir
from opencode_go import run_log_dir

_path = None
_start = 0
_uia = None
_ids = {}


def start():
    global _path, _start
    _start = time.monotonic()
    folder = Path(run_log_dir()).parent / "diagnostics"
    try:
        make_private_dir(folder)
        name = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
        _path = folder / (name + ".jsonl")
        _path.touch(exist_ok=False)
        print("diagnostic:", name, flush=True)
    except OSError:
        _path = None
        print("diagnostic unavailable", flush=True)


def log(event, **data):
    if _path is None:
        return
    row = dict(time=datetime.now().astimezone().isoformat(timespec="milliseconds"),
               ms=round((time.monotonic()-_start)*1000), event=event, **data)
    try:
        with _path.open("a", encoding="utf8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass


def init_controls():
    global _uia
    try:
        import comtypes.client as client
        client.gen_dir = None
        mod = client.GetModule(str(Path(os.environ["SystemRoot"]) / "System32" / "UIAutomationCore.dll"))
        _uia = client.CreateObject(mod.CUIAutomation, interface=mod.IUIAutomation)
        log("uia.ready")
    except Exception as e:
        log("uia.unavailable", error=type(e).__name__)


def focus():
    w = _win32()
    hwnd = w.user32.GetForegroundWindow()
    pid = w.wintypes.DWORD()
    thread = w.user32.GetWindowThreadProcessId(hwnd, c.byref(pid)) if hwnd else 0
    info = w.GUITHREADINFO(cbSize=c.sizeof(w.GUITHREADINFO))
    if thread:
        w.user32.GetGUIThreadInfo(thread, c.byref(info))
    state = dict(hwnd=hwnd, pid=pid.value, child=info.hwndFocus, control=None)
    if _uia is not None:
        try:
            element = _uia.GetFocusedElement()
            runtime = tuple(element.GetRuntimeId())
            if runtime:
                state["control"] = _ids.setdefault(runtime, len(_ids)+1)
        except Exception as e:
            state["uia_error"] = type(e).__name__
    return state


def describe(state):
    return dict(state, app=WindowsFrontApp().bundle_id(state["pid"]) if state["pid"] else None)


def changed(before, after):
    return any(before.get(k) is not None and before.get(k) != after.get(k)
               for k in ("pid", "hwnd", "child", "control"))
