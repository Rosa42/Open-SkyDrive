"""Opt-in recorder for a single foreground Win32 form.

No keyboard/mouse hooks, edit values, arbitrary labels or screenshots. Only
classic direct children with an approved public STATIC before every EDIT,
push buttons and exactly one STATIC status are supported. An accessibility
notification is *not* proof of its actor, physical delivery or business effect.
"""

from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes as wt
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import stat
import time
from typing import TYPE_CHECKING

from .contract import Profile, assert_id, normalize

if TYPE_CHECKING:
    from .trace import TraceStore


def _now():
    return time.time_ns() // 1_000_000


def _identity(st):
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("image must be a file")
    # On Windows st_ctime via stat() and fstat() can refer to different
    # timestamps (creation vs NTFS metadata change), even for the same file.
    stamp = getattr(st, "st_birthtime_ns", 0) if os.name == "nt" else st.st_ctime_ns
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, stamp


@lru_cache(maxsize=16)
def _digest(path, expected):
    with open(path, "rb") as f:
        if _identity(os.fstat(f.fileno())) != expected:
            raise ValueError("image changed")
        result = hashlib.file_digest(f, "sha256").hexdigest()[:32]
        if _identity(os.fstat(f.fileno())) != expected:
            raise ValueError("image changed")
    return result


def image_version(path: str) -> str:
    """A profile names the exact executable, including after a normal upgrade."""
    try:
        path = os.path.abspath(path)
        expected = _identity(os.stat(path))
        result = _digest(path, expected)
        if _identity(os.stat(path)) != expected:
            raise ValueError
        return result
    except (OSError, ValueError, TypeError):
        raise ValueError("cannot verify image") from None


def _image(pid):
    import win32api

    handle = win32api.OpenProcess(0x1000, False, pid)
    try:
        buf = ctypes.create_unicode_buffer(32768)
        size = wt.DWORD(len(buf))
        query = ctypes.WinDLL("kernel32").QueryFullProcessImageNameW
        query.argtypes = [wt.HANDLE, wt.DWORD, wt.LPWSTR, wt.LPDWORD]
        if not query(int(handle), 0, buf, ctypes.byref(size)):
            raise ValueError("cannot verify image")
        return buf.value
    finally:
        handle.Close()


def window_image(hwnd: int) -> str:
    """For an explicitly supplied handle only. Do not persist the returned path."""
    import win32process

    try:
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        if not pid:
            raise ValueError
        return _image(pid)
    except Exception:
        raise ValueError("cannot verify image") from None


class _Stream:
    """Consume only slot events and observed public state changes, never values."""

    def __init__(self, store, profile, mode, *, parent, start, state, seconds):
        if state not in profile.states:
            raise ValueError("unrecognized initial state")
        self.session = store.start(profile, mode, consent=True, now=start, parent=parent)
        self.store, self.profile = store, profile
        self.last, self.until = start, start + seconds * 1000
        self.seq, self.state, self.editing = 0, state, None
        self._edited = self._invoked = False
        self.active, self.closed = True, False

    def _clock(self, now):
        if now < self.last or now >= self.until:
            self.finish(now=now)
            return False
        self.last = now
        return True

    def _append(self, kind, slot, state, actor="unknown"):
        self.seq += 1
        if not self.store.append(self.session, self.seq, kind, slot, state, now=self.last, actor=actor):
            raise ValueError("session sequence conflict")

    def notify(self, kind, slot, *, now):
        if not self.active or not self._clock(now):
            return
        limits = {"edit": len(self.profile.fields), "invoke": len(self.profile.buttons)}
        if type(slot) is not int or not 0 <= slot < limits.get(kind, 0):
            self.interrupt(now=now)
            return
        if kind == "edit" and self.editing == slot:
            return
        self.editing = slot if kind == "edit" else None
        self._append(kind, slot, self.state)
        if kind == "edit":
            self._edited, self._invoked = True, False
        else:
            self._invoked = True

    def observe(self, state, *, now):
        if not self.active or not self._clock(now) or state == self.state:
            return
        if state not in self.profile.states:
            self.interrupt(now=now)
            return
        self.state = state
        self.editing = None
        self._append("state", -1, state, "app")
        if state == "invalid":
            self._invoked = False
        elif state == "ready":
            # A result after edits with no corresponding invocation is a
            # discontinuity. Keep the observation, never infer the action.
            if self._edited and not self._invoked:
                self.interrupt(now=now)
            self._edited = self._invoked = False

    def interrupt(self, *, now):
        if self.active and self._clock(now):
            self.active = False
            self._append("gap", -1, "unknown")
            self.store.pause(self.session)

    def resume(self, *, now, state):
        if self.closed or self.active or state not in self.profile.states or not self._clock(now):
            raise ValueError("new recording consent required")
        self.store.resume(self.session, consent=True, now=now)
        self.state, self.editing, self.active = state, None, True
        self._edited = self._invoked = False

    def finish(self, *, now):
        if not self.closed:
            self.closed, self.active = True, False
            try:
                self.store.finish(self.session, now=now)
            except ValueError:
                # A separate management process may have deleted this stream.
                if self.store.related(self.session):
                    raise
                raise ValueError("recording consent revoked") from None


class _Boundary(ValueError):
    """A target crossed a privacy, lifetime or freshness boundary."""


@dataclass(frozen=True)
class _Owner:
    hwnd: int
    pid: int
    tid: int
    birth: int

    @classmethod
    def bind(cls, hwnd, profile):
        import win32api
        import win32con as c
        import win32gui as gui
        import win32process

        tid, pid = win32process.GetWindowThreadProcessId(hwnd)
        if not pid or not tid or pid == os.getpid() or gui.GetAncestor(hwnd, c.GA_ROOT) != hwnd:
            raise _Boundary("invalid window")
        h = win32api.OpenProcess(0x1000, False, pid)
        try:
            birth = round(win32process.GetProcessTimes(h)["CreationTime"].timestamp() * 1_000_000)
            image = _image(pid)
            scope = normalize(Path(image).name + "/" + gui.GetClassName(hwnd))
            if scope != profile.scope or image_version(image) != profile.version:
                raise _Boundary("wrong application or version")
        finally:
            h.Close()
        return cls(hwnd, pid, tid, birth)


@dataclass(frozen=True)
class _Controls:
    edits: tuple[int, ...]
    buttons: tuple[int, ...]
    status: int
    captions: tuple[int, ...]

    @property
    def handles(self):
        return self.edits + self.buttons + (self.status,) + self.captions


def _layout(hwnd, profile: Profile):
    """Match only approved static labels. No window enumeration or edit text reads."""
    import win32con as c
    import win32gui as gui
    import win32process

    owner = win32process.GetWindowThreadProcessId(hwnd)

    def find(kind, name):
        hit = gui.FindWindowEx(hwnd, 0, kind, name)
        if hit and gui.FindWindowEx(hwnd, hit, kind, name):
            raise _Boundary("ambiguous public label")
        return hit

    fields, captions, buttons = [], [], []
    for alias in profile.fields:
        labels = [hit for name in (alias, "&" + alias) if (hit := find("Static", name))]
        if len(labels) != 1:
            raise _Boundary("ambiguous edit label")
        captions.append(labels[0])
        edit = gui.GetWindow(labels[0], c.GW_HWNDNEXT)
        if not edit or gui.GetClassName(edit).lower() != "edit":
            raise _Boundary("unbound edit")
        if gui.GetWindowLong(edit, c.GWL_STYLE) & c.ES_PASSWORD:
            raise _Boundary("protected edit")
        # A dynamic password character can be set even without ES_PASSWORD.
        ok, char = gui.SendMessageTimeout(edit, c.EM_GETPASSWORDCHAR, 0, 0, c.SMTO_ABORTIFHUNG, 100)
        if not ok or char:
            raise _Boundary("protected or unavailable edit")
        fields.append(edit)
    for alias in profile.buttons:
        button = find("Button", alias)
        if not button or gui.GetWindowLong(button, c.GWL_STYLE) & 0xF not in (c.BS_PUSHBUTTON, c.BS_DEFPUSHBUTTON):
            raise _Boundary("unbound button")
        buttons.append(button)
    matches = [(k, hit) for k, name in profile.states.items() if (hit := find("Static", name))]
    if len(matches) != 1:
        raise _Boundary("unknown or ambiguous status")
    state, status = matches[0]
    layout = _Controls(tuple(fields), tuple(buttons), status, tuple(captions))
    if len(set(layout.handles)) != len(layout.handles):
        raise _Boundary("ambiguous binding")
    for child in layout.handles:
        if gui.GetParent(child) != hwnd or win32process.GetWindowThreadProcessId(child) != owner:
            raise _Boundary("external or nested control")
    return layout, state


def _desktop_active():
    # A locked/switching session can leave a stale foreground handle. Only
    # compare desktop names. Never switch, attach to or enumerate another desktop.
    u = ctypes.WinDLL("user32")
    get = u.GetThreadDesktop
    get.argtypes, get.restype = (wt.DWORD,), wt.HANDLE
    opened = u.OpenInputDesktop
    opened.argtypes, opened.restype = (wt.DWORD, wt.BOOL, wt.DWORD), wt.HANDLE
    name = u.GetUserObjectInformationW
    name.argtypes = (wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD, wt.LPDWORD)
    u.CloseDesktop.argtypes = (wt.HANDLE,)
    ours = get(ctypes.WinDLL("kernel32").GetCurrentThreadId())
    active = opened(0, False, 1)  # DESKTOP_READOBJECTS
    if not active:
        return False
    try:
        names = []
        for handle in (ours, active):
            buf = ctypes.create_unicode_buffer(512)
            if not handle or not name(handle, 2, buf, ctypes.sizeof(buf), ctypes.byref(wt.DWORD())):
                return False
            names.append(buf.value)
        return bool(names[0]) and names[0] == names[1]
    finally:
        u.CloseDesktop(active)


def focused(owner) -> int:
    """Approved native form's focused child, in memory only."""
    import win32gui as gui

    class Info(ctypes.Structure):
        _fields_ = [
            ("size", wt.DWORD),
            ("flags", wt.DWORD),
            ("active", wt.HWND),
            ("focus", wt.HWND),
            ("capture", wt.HWND),
            ("menu", wt.HWND),
            ("move", wt.HWND),
            ("caret", wt.HWND),
            ("rect", wt.RECT),
        ]

    info = Info()
    info.size = ctypes.sizeof(info)
    if (
        not _desktop_active()
        or gui.GetForegroundWindow() != owner.hwnd
        or not gui.IsWindowEnabled(owner.hwnd)
        or gui.IsIconic(owner.hwnd)
        or not gui.IsWindowVisible(owner.hwnd)
        or not ctypes.WinDLL("user32").GetGUIThreadInfo(owner.tid, ctypes.byref(info))
        or info.active != owner.hwnd
        or not info.focus
        or info.menu
        or gui.GetParent(info.focus) != owner.hwnd
    ):
        raise _Boundary("target not active")
    return info.focus


def _surface(owner, controls):
    import win32gui as gui

    focus = focused(owner)
    if controls is None:
        return
    if focus not in controls.edits + controls.buttons:
        raise _Boundary("focus outside approved controls")
    for child in controls.handles:
        if not gui.IsWindowVisible(child):
            raise _Boundary("invisible control")
        x, y, r, b = gui.GetWindowRect(child)
        if x >= r or y >= b:
            raise _Boundary("empty control")
        for point in ((x, y), (r - 1, b - 1), (x, b - 1), (r - 1, y), ((x + r) // 2, (y + b) // 2)):
            hit = gui.WindowFromPoint(point)
            if hit == owner.hwnd and (
                child in controls.captions or child == controls.status or not gui.IsWindowEnabled(child)
            ):
                # WindowFromPoint skips static labels and disabled buttons. This
                # only grants observation, never the right to press a disabled button.
                pt = gui.ScreenToClient(owner.hwnd, point)
                hit = gui.ChildWindowFromPointEx(owner.hwnd, pt, 1)
            if hit != child:
                raise _Boundary("occluded control")


def _snapshot(owner, profile, expected):
    try:
        _surface(owner, expected)
        if _Owner.bind(owner.hwnd, profile) != owner:
            raise _Boundary("target replaced")
        controls, state = _layout(owner.hwnd, profile)
        if expected is not None and controls != expected:
            raise _Boundary("control replaced")
        _surface(owner, controls)
        return controls, state
    except Exception:
        raise _Boundary("unable to verify approved foreground form") from None


_FOREGROUND = 0x0003
_DESTROY = 0x8001
_FOCUS = 0x8005
_NAME = 0x800C
_VALUE = 0x800E
_INVOKED = 0x8013


class _Events:
    """Receive out-of-context accessibility signals scoped to one PID and TID."""

    def __init__(self, owner, controls):
        self.owner, self.controls = owner, controls
        self._hooks, self.queue = [], deque()
        self._fault = False
        self._last_latency_point = 0

    def _receive(self, handle, event, hwnd, obj, child, thread, tick):
        # No callbacks into the target, storage, or UI on the OS callback stack.
        if handle not in self._hooks or thread != self.owner.tid or self._fault:
            return
        controls = self.controls
        if event == _FOREGROUND:  # regaining focus after a gap needs new consent
            self._fault = True
        elif event == _DESTROY and obj == 0 and hwnd in (self.owner.hwnd, *controls.handles):
            self._fault = True
        elif event == _FOCUS and hwnd not in (self.owner.hwnd, *controls.edits, *controls.buttons):
            self._fault = True
        elif child == 0 and obj in (0, -4):
            if event == _INVOKED and hwnd in controls.buttons:
                self.queue.append(("invoke", controls.buttons.index(hwnd), tick))
            elif event == _VALUE and hwnd in controls.edits:
                self.queue.append(("edit", controls.edits.index(hwnd), tick))
            elif event == _NAME and hwnd == controls.status:
                self.queue.append(("state", -1, tick))
        if len(self.queue) >= 256:
            self._fault = True

    def __enter__(self):
        if self.owner.pid <= 0 or self.owner.tid <= 0:
            raise _Boundary("unbound event stream")
        self.u = ctypes.WinDLL("user32")
        self._ticks = ctypes.WinDLL("kernel32").GetTickCount
        self._ticks.restype = wt.DWORD
        self._since = self._ticks()
        callback = ctypes.WINFUNCTYPE(
            None,
            wt.HANDLE,
            wt.DWORD,
            wt.HWND,
            wt.LONG,
            wt.LONG,
            wt.DWORD,
            wt.DWORD,
        )
        self._callback = callback(self._receive)
        hook = self.u.SetWinEventHook
        hook.restype = wt.HANDLE
        hook.argtypes = [wt.DWORD, wt.DWORD, wt.HANDLE, callback, wt.DWORD, wt.DWORD, wt.DWORD]
        self.u.UnhookWinEvent.argtypes = [wt.HANDLE]
        try:
            for event in (_FOREGROUND, _DESTROY, _FOCUS, _NAME, _VALUE, _INVOKED):
                handle = hook(event, event, None, self._callback, self.owner.pid, self.owner.tid, 0)
                if not handle:
                    raise _Boundary("event subscription failed")
                self._hooks.append(handle)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        while self._hooks:
            self.u.UnhookWinEvent(self._hooks.pop())
        self.queue.clear()

    def drain(self):
        import win32gui as gui

        if gui.PumpWaitingMessages() or self._fault:
            raise _Boundary("lost event stream")
        tick = self._ticks()
        age = (tick - self._since) & 0xFFFFFFFF
        result = []
        for kind, slot, event_tick in self.queue:
            elapsed = (event_tick - self._since) & 0xFFFFFFFF
            if elapsed < self._last_latency_point or ((tick - event_tick) & 0xFFFFFFFF) > min(500, age):
                raise _Boundary("stale or out-of-order event")
            self._last_latency_point = elapsed
            result.append((kind, slot))
        self.queue.clear()
        return result


def _apply(stream, batch, state, *, now):
    # Only the most recent status can be independently read back. Never
    # reconstruct multiple intermediate states from that one observation.
    transitions = [i for i, item in enumerate(batch) if item[0] == "state"]
    if len(transitions) > 1 or (transitions and transitions[0] != len(batch) - 1):
        stream.interrupt(now=now)
        return
    for kind, slot in batch:
        if kind != "state":
            stream.notify(kind, slot, now=now)
    stream.observe(state, now=now)


def _command():
    import msvcrt

    if msvcrt.kbhit():
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            msvcrt.getwch()
        else:
            return key.lower()
    return ""


def _await_target(owner, profile, controls, deadline):
    print("Switch to the approved window within 12 seconds. Q cancels.", flush=True)
    until = min(deadline, time.monotonic() + 12)
    while time.monotonic() < until:
        if _command() == "q":
            return None
        try:
            return _snapshot(owner, profile, controls)
        except _Boundary:
            time.sleep(0.1)
    raise _Boundary("approved window not available")


def record_window(
    store: TraceStore,
    profile: Profile,
    hwnd: int,
    mode: str,
    *,
    consent: bool,
    seconds: int,
    parent=None,
) -> str:
    """Run on the command-line thread. Losing the target always pauses capture."""
    if (
        consent is not True
        or type(hwnd) is not int
        or not 0 < hwnd < 2**63
        or type(seconds) is not int
        or not 1 <= seconds <= 1800
        or mode not in ("routine", "demo", "correction")
        or not isinstance(profile, Profile)
    ):
        raise ValueError("invalid recording request")
    assert_id(profile.version)
    if parent is not None:
        assert_id(parent)
    try:
        owner = _Owner.bind(hwnd, profile)
    except Exception:
        raise ValueError("not an approved target") from None
    first = _await_target(owner, profile, None, float("inf"))
    if first is None:
        raise ValueError("cancelled before recording")
    controls, state = first
    deadline = time.monotonic() + seconds
    stream = _Stream(store, profile, mode, parent=parent, start=_now(), state=state, seconds=seconds)
    try:
        while not stream.closed and time.monotonic() < deadline:
            if not stream.active:
                print("PAUSED. R reauthorizes the same form. Q ends.", flush=True)
                while time.monotonic() < deadline:
                    command = _command()
                    if command == "q":
                        return stream.session
                    if command == "r":
                        if not store.related(stream.session):
                            stream.closed = True
                            raise ValueError("recording consent revoked")
                        check = _await_target(owner, profile, controls, deadline)
                        if not check:
                            return stream.session
                        stream.resume(now=_now(), state=check[1])
                        break
                    time.sleep(0.05)
                else:
                    break
            print(f"RECORDING {profile.key[:8]} · P pauses · Q ends", flush=True)
            try:
                with _Events(owner, controls) as events:
                    check_at = 0
                    while stream.active and time.monotonic() < deadline:
                        command = _command()
                        if command == "q":
                            return stream.session
                        if command == "p":
                            stream.interrupt(now=_now())
                            break
                        # Poll even when the user is idle. An event append also
                        # checks the transaction's current session authorization.
                        if time.monotonic() >= check_at:
                            if not store.active(stream.session, now=_now()):
                                if not store.related(stream.session):
                                    stream.closed, stream.active = True, False
                                raise ValueError("recording consent expired or revoked")
                            check_at = time.monotonic() + 0.25
                        batch = events.drain()
                        _, state = _snapshot(owner, profile, controls)
                        if time.monotonic() >= deadline:
                            break
                        _apply(stream, batch, state, now=_now())
                        time.sleep(0.025)
            except _Boundary:
                stream.interrupt(now=_now())
    finally:
        stream.finish(now=_now())
        print("Recording stopped.", flush=True)
    return stream.session


def main(argv=None):
    import argparse
    import sys

    class Parser(argparse.ArgumentParser):
        def error(self, message):
            # Never reflect a mistyped parameter or path into terminal logs.
            self.exit(2, "Invalid recording options. See --help.\n")

    parser = Parser(description="Opt-in recorder for an approved single-window native form", allow_abbrev=False)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--hwnd", required=True, type=lambda x: int(x, 0))
    parser.add_argument("--mode", required=True, choices=("routine", "demo", "correction"))
    parser.add_argument("--parent", type=assert_id, help="Session ID to correct")
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--consent", action="store_true", required=True)
    args = parser.parse_args(argv)
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("recording requires a visible interactive terminal")
    from .private import protect, recheck
    from .trace import TraceStore

    profile = Profile.load(args.profile)
    identity = protect(args.directory)

    class RecordingStore(TraceStore):
        def transaction(self, *, write=False):
            # The user may spend a long time switching to the chosen target.
            recheck(args.directory, identity)
            return super().transaction(write=write)

    store = RecordingStore(args.directory / "traces.sqlite")
    session = record_window(
        store, profile, args.hwnd, args.mode, consent=args.consent, seconds=args.seconds, parent=args.parent
    )
    print(session)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("recording interrupted") from None
    except Exception as exc:
        raise SystemExit("recording failed: " + type(exc).__name__) from None
