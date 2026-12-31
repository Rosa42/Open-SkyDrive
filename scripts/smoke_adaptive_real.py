"""Explicit, isolated adaptive Windows smoke. Never accepts an external HWND."""

import argparse
import ctypes
from ctypes import wintypes
import json
import multiprocessing
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

import win32api
import win32gui
import win32ts

from adaptive.broker import InferenceBroker
from adaptive.contracts import Event
from adaptive.real_adapter import RealAdapter
from adaptive.runtime import Runtime
from screen_control.core import Journal, match_ocr
from screen_control.loop import parse
from screen_control.scene import TextReader, View
from screen_control.windows import check, ensure_dpi_aware


def desktop():
    """Check this session, without trying to activate or unlock a desktop."""
    api = ctypes.WinDLL("wtsapi32", use_last_error=True)
    buf = ctypes.c_void_p()
    size = wintypes.DWORD()
    session = win32ts.ProcessIdToSessionId(os.getpid())
    # WTSSessionInfoEx (25), WTSINFOEXW.Level and the aligned Level1 prefix.
    if not api.WTSQuerySessionInformationW(None, session, 25, ctypes.byref(buf), ctypes.byref(size)):
        raise OSError("session unavailable")
    try:
        level, returned, state, flags = struct.unpack_from("<I4xIIi", ctypes.string_at(buf, size.value))
    finally:
        api.WTSFreeMemory(buf)
    if level != 1 or returned != session:
        raise OSError("session identity mismatch")
    return {
        "active": state == 0, "unlocked": flags == 1, "session_flags": flags,
        "foreground": bool(win32gui.GetForegroundWindow()),
        "idle_ms": (win32api.GetTickCount() - win32api.GetLastInputInfo()) & 0xFFFFFFFF,
    }


def available(info):
    return info["active"] and info["unlocked"] and info["foreground"] and info["idle_ms"] >= 5000


def elapsed(start):
    return round((monotonic() - start) * 1000)


def load_probe(report):
    """Exercise the pinned OCR runtime with generated text only. No screen input."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (260, 80), "white")
    ImageDraw.Draw(image).text((55, 15), "Launch", font=ImageFont.truetype("arial.ttf", 34), fill="black")
    reader = TextReader()
    start = monotonic()
    try:
        lines = reader.read(image)
        match_ocr(lines, "Launch")
        report["synthetic_ocr_ms"] = elapsed(start)
    finally:
        reader.close()


def run(w, journal, view, report, *, record_facts=False, require_direct=False):
    from smoke_desktop_loop import TASK, verify

    steps = parse(TASK.replace("填写", "键入"))
    with RealAdapter(w, view, journal, steps, approved=True, record_facts=record_facts,
                     require_direct=require_direct) as adapter, InferenceBroker() as broker:
        rt = Runtime(broker, adapter, action_timeout=15)
        start = monotonic()
        report["roles"] = []
        report["steps_ms"] = []

        def inference(role, job, last_input):
            if job is None:
                raise RuntimeError("missing job")
            reply = job.result(65)
            report["roles"].append(dict(role=role, status=reply.status, queue_ms=round(reply.queue_ms),
                                        inference_ms=round(reply.inference_ms)))
            if win32api.GetLastInputInfo() != last_input:
                rt.post(Event("stop"))
            rt.pump()
            if reply.status != "ok":
                raise RuntimeError("inference failed")

        try:
            last_input = win32api.GetLastInputInfo()
            rt.post(Event("goal", adapter.goal))
            inference("planner", rt.request_plan(timeout=60), last_input)
            plan = rt.suggestion
            if not plan or tuple(s.capability_id for s in plan.steps) != adapter.goal.allowed:
                raise RuntimeError("proposal differs from the approved sequence")
            rt.post(Event("accept", version=rt.version))
            rt.pump()
            for i in range(len(steps)):
                # Refresh after planning, and after each verified change.
                check(w)
                info = desktop()
                if not (info["active"] and info["unlocked"] and info["foreground"]):
                    raise RuntimeError("desktop unavailable")
                rt.post(Event("observe", adapter.change()))
                inference("executor", rt.tick(timeout=60), last_input)
                action = rt.inflight_id
                if not action:
                    raise RuntimeError("no authorized action")
                before = monotonic()
                while rt.inflight_id:
                    receipt = adapter.complete(action)
                    if receipt is not None:
                        rt.post(Event("receipt", receipt))
                    rt.pump()
                    if receipt is not None:
                        break
                    sleep(0.015)
                last_input = win32api.GetLastInputInfo()
                report["steps_ms"].append(elapsed(before))
                if rt.ledger.get(action) != "verified" or len(rt.history) != i + 1:
                    raise RuntimeError("missing independent readback")
            if rt.status != "DONE" or journal.pending(w):
                raise RuntimeError("unconfirmed final state")
            report["goal_ms"] = elapsed(start)
            if adapter.routes != [("P2", "uia"), ("P0", "uia"), ("P2", "ocr")]:
                raise RuntimeError("unexpected route")
            check(w)
            verify(w)  # fixture's native Edit, state and exact click counts
            report["fixture_verified"] = True
        finally:
            report.update(routes=adapter.routes, ledger=list(rt.ledger.values()), submitted=len(adapter.sent))
            if record_facts or require_direct:
                report["fact_stats"] = adapter.fact_stats


def live(report, *, record_facts=False, require_direct=False):
    import local_llama
    from smoke_desktop_loop import target

    info = report["desktop"]
    if info["unlocked"] and info["idle_ms"] < 5000:
        sleep(5)
        info = report["desktop"] = desktop()
    if not available(info):
        report["blocked"] = "desktop"
        return False
    if not local_llama.online():
        report["blocked"] = "local-qwen"
        return False
    if not available(desktop()):
        report["blocked"] = "desktop"
        return False
    scratch = Path(__file__).resolve().parents[1] / ".scratch"
    scratch.mkdir(exist_ok=True)
    # No focus-assist click. The child must obtain foreground by itself.
    with TemporaryDirectory(dir=scratch) as folder, target(False) as w:
        check(w)
        view = View(w, uuid4().hex).start()
        try:
            run(w, Journal(Path(folder) / "actions.sqlite"), view, report, record_facts=record_facts,
                require_direct=require_direct)
        finally:
            view.close()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--load", action="store_true", help="imports and synthetic OCR only")
    mode.add_argument("--live-fixture", action="store_true", help="authorize only the built-in temporary window")
    parser.add_argument("--record-facts", action="store_true", help="count direct observations on the isolated fixture")
    parser.add_argument("--require-direct", action="store_true", help="require a direct observation before offering ACT")
    args = parser.parse_args()
    if args.load and (args.record_facts or args.require_direct):
        parser.error("observation options require --live-fixture")
    multiprocessing.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    report = {"mode": "load" if args.load else "live-fixture", "submitted": 0}
    try:
        report["desktop"] = desktop()
        if args.load:
            load_probe(report)
        elif not live(report, record_facts=args.record_facts, require_direct=args.require_direct):
            report["status"] = "blocked"
            return 2
        report["status"] = "passed"
        return 0
    except Exception as exc:
        report.update(status="failed", error=type(exc).__name__)
        return 1
    finally:
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
