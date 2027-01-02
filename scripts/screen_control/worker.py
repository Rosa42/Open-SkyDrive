"""Read-only frame sampling and cancellable, one-shot dispatch workers."""

import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import threading
import time

from .core import Journal, Refused, Result, execute, match_ocr

CTX = multiprocessing.get_context("spawn")
OCR_SOURCE = "6e0fd4326d31a22f53579b4212a23bf6994eefef652d9580e392380ac5453546"
OCR_SCRIPT = """
import json,runpy,sys
from pathlib import Path
import cv2,numpy as np
ocr=runpy.run_path(sys.argv[1])['ScreenOCR'](backend='cpu')
image=cv2.imdecode(np.frombuffer(sys.stdin.buffer.read(),dtype=np.uint8),cv2.IMREAD_COLOR)
print(json.dumps(ocr.read(image)['lines'],ensure_ascii=True))
"""


def ocr_paths():
    root = Path(__file__).resolve().parents[2]
    return _pinned_ocr((root / "packaging" / "ppocr", root.parent / "PP-OCRv5"))


def _pinned_ocr(labs):
    # Only the pinned implementation receives frames. Prefer a configured
    # in-repository installation, preserving the original standalone lab.
    for lab in labs:
        script = lab / "ocr.py"
        exe = lab / ".venv/Scripts/python.exe"
        if exe.is_file() and script.is_file():
            if hashlib.sha256(script.read_bytes()).hexdigest() != OCR_SOURCE:
                raise Refused("PP-OCRv5 脚本校验失败，请直接选点")
            return exe, script
    raise Refused("未找到匹配的 PP-OCRv5，请直接选点")


def locate(frame, label):
    exe, script = ocr_paths()
    buf = io.BytesIO()
    frame.image.save(buf, format="PNG", compress_level=1)
    proc = subprocess.run(
        [str(exe), "-I", "-c", OCR_SCRIPT, str(script)],
        input=buf.getvalue(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=10,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    point = match_ocr(json.loads(proc.stdout), label)
    frame.screen(point)
    return point


def sample(channel, w, epoch):
    from .windows import capture

    try:
        while True:
            seq, desktop = channel.recv()
            try:
                frame = capture(w, epoch, seq, desktop)
            except Exception as exc:
                frame = str(exc) if isinstance(exc, Refused) else type(exc).__name__
            channel.send(frame)
    except (EOFError, OSError):
        pass
    finally:
        channel.close()


def inspect_target(channel, w, label):
    from .windows import probe

    try:
        channel.send((probe(w, label), ""))
    except Refused as exc:
        channel.send(("", str(exc)))
    except Exception:
        channel.send(("", ""))
    finally:
        channel.close()


def suggest(frame, label):
    """Return an advisory route only. A hung provider cannot stall P2."""
    try:
        route, reason = Worker(inspect_target, frame.target, label).call(timeout=2)
    except (OSError, EOFError):
        route, reason = "", ""
    if reason:
        raise Refused(reason)
    if route:
        return route, None
    return "P2", locate(frame, label)


def act(channel, path, req, frame, epoch, focus, pid):
    import win32api
    from .windows import prepare

    def stopped():
        return (
            channel.poll()
            or bool(win32api.GetAsyncKeyState(0x1B) & 0x8000)
            or not multiprocessing.parent_process().is_alive()
        )

    try:
        journal = Journal(path)

        def ready():
            def original():
                return prepare(req, frame, epoch, focus, pid, stopped)

            if getattr(req, "memory_fence", None) is not None:
                from procedural_memory.online import guarded_prepare

                return guarded_prepare(req, frame, original, stopped=stopped)
            return original()

        result = execute(req, journal, ready, stopped)
        channel.send(result)
    finally:
        channel.close()


class Worker:
    """One outstanding call. Blocking pipes and process joins stay off Tk."""

    def __init__(self, target, *args):
        self.target = target
        self.args = args
        self.process = None
        self.channel = None
        self.lock = threading.Lock()

    def close(self):
        if self.channel:
            self.channel.close()
        if self.process and self.process.pid:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(1)
        self.process = self.channel = None

    def call(self, request=None, timeout=3, stop=None):
        with self.lock:
            try:
                if self.process is None:
                    self.channel, other = CTX.Pipe()
                    self.process = CTX.Process(target=self.target, args=(other, *self.args), daemon=True)
                    try:
                        self.process.start()
                    finally:
                        other.close()
                if request is not None:
                    self.channel.send(request)
                deadline = time.monotonic() + timeout
                while not self.channel.poll(0.025):
                    if stop is not None and stop.is_set():
                        self.channel.send("stop")
                        stop = None
                    if time.monotonic() >= deadline:
                        raise TimeoutError()
                return self.channel.recv()
            except Exception:
                self.close()
                raise
            finally:
                if request is None:
                    self.close()


def dispatch(path, req, frame, epoch, focus, stop):
    from .foreground import foreground

    with foreground(worker=True):
        return _dispatch(path, req, frame, epoch, focus, stop)


def _dispatch(path, req, frame, epoch, focus, stop):
    if stop is not None and stop.is_set():
        return Result("blocked", "local", "已停止")
    job = Worker(act, path, req, frame, epoch, focus, os.getpid())
    start = time.monotonic()
    try:
        return job.call(timeout=10, stop=stop)
    except Exception:
        journal = Journal(path)
        if journal.finish(req.action_id, "unknown", time.monotonic() - start) or journal.pending(req.target):
            return Result("unknown", "local", "执行进程中断，可能已操作，请核对")
        return Result("unknown", "local", "执行进程中断，请先查看实际结果")
