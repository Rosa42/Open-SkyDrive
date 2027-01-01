"""Non-displayable Win32 application and transport for the paired experiment.

The benchmark chooses the public schema, not an HWND. A fresh HWND_MESSAGE
root and children live on this thread only. No real foreground, UIA provider,
worker process or input channel is simulated as evidence of desktop success.
The observation adapter uses HWND identity for the controller's UIA slot.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes as wt
from dataclasses import dataclass
import math
import os
import time
from uuid import uuid4

import win32api
import win32con as c
import win32gui as gui
import win32process

from procedural_memory import windows_source as source
from procedural_memory.contract import Profile
from procedural_memory.native import _value_slots
from procedural_memory.online import guarded_prepare
from screen_control.core import Frame, Journal, Refused, Window, execute
from screen_control.scene import Element, Snapshot


def _require(valid):
    if not valid:
        raise Refused("isolated form unavailable or changed")


@dataclass(frozen=True)
class _Binding:
    window: Window
    epoch: str
    controls: source._Controls
    runtime: tuple[tuple[int], ...]


class OwnedForm:
    """Only synthetic test values. Read the oracle within the context."""

    def __init__(self, profile: Profile, delay=4, variant=0, order_sensitive=False):
        if (
            type(profile) is not Profile
            or not 1 <= len(profile.fields) <= 3
            or not (delay is None or type(delay) is int and delay >= 0)
            or type(variant) is not int
            or variant < 0
            or type(order_sensitive) is not bool
        ):
            raise ValueError("invalid isolated form")
        self._profile = profile
        self._delay, self._remaining, self._variant = delay, 0, variant
        self._order_sensitive, self._order_rejected = order_sensitive, False
        self._last_taken = 0.0
        self._epoch = uuid4().hex
        self._klass = "PMOwned" + self._epoch
        self._root = self._armed = self._binding = None
        self._seq = self._early = 0
        self._writes, self._invocations, self._effects = [], [], []

    def __enter__(self):
        _require(self._root is None and self._binding is None)
        self._tid = win32api.GetCurrentThreadId()
        birth = win32process.GetProcessTimes(win32api.GetCurrentProcess())["CreationTime"]
        self._birth = round(birth.timestamp() * 1_000_000)
        self._notify = ctypes.WinDLL("user32").NotifyWinEvent
        self._notify.argtypes = [wt.DWORD, wt.HWND, wt.LONG, wt.LONG]
        self._notify.restype = None
        self._instance = win32api.GetModuleHandle(None)
        cls = gui.WNDCLASS()
        cls.hInstance = self._instance
        cls.lpszClassName = self._klass
        cls.lpfnWndProc = self._events
        self._atom = gui.RegisterClass(cls)
        try:
            # -3 is HWND_MESSAGE. Never create a desktop window or activate it.
            self._root = gui.CreateWindowEx(
                c.WS_EX_NOACTIVATE, self._atom, "", 0, 0, 0, 540, 480, -3, 0, self._instance, None
            )
            _require(self._owned())
            # The oracle keeps the handles returned by CreateWindow. A binding
            # error in the observer must not also redefine the expected answer.
            controls = self._build()
            _require(source._layout(self._root, self.profile) == (controls, "idle"))
            self._binding = _Binding(
                Window(self._root, os.getpid(), self._birth, self._klass),
                self._epoch,
                controls,
                tuple((h,) for h in controls.handles),
            )
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _owned(self):
        return (
            self._root
            and self._tid == win32api.GetCurrentThreadId()
            and gui.IsWindow(self._root)
            and tuple(win32process.GetWindowThreadProcessId(self._root)) == (self._tid, os.getpid())
            and gui.GetClassName(self._root) == self._klass
            and not gui.IsWindowVisible(self._root)
        )

    def __exit__(self, *_):
        try:
            if self._owned():
                gui.DestroyWindow(self._root)
        finally:
            self._root = None
            gui.UnregisterClass(self._atom, self._instance)

    def _build(self):
        created = {}

        def child(kind, text, ident, x, y, width):
            created[ident] = gui.CreateWindow(
                kind, text, c.WS_CHILD | c.WS_VISIBLE, x, y, width, 22, self._root, ident, self._instance, None
            )

        # Alternate reading order, placement and spacing independently of slots.
        v = self._variant
        # The held-out band starts beyond all five training offsets.
        x = 8 + (v % 5) * 12 + (65 if v >= 10 else 0)
        y_offset = 115 if v >= 100 else 0
        fields = list(enumerate(self.profile.fields))
        buttons = list(enumerate(self.profile.buttons))
        if v & 1:
            fields.reverse()
        if v & 2:
            buttons.reverse()
        for row, (i, label) in enumerate(fields):
            y = 8 + y_offset + row * (30 + v % 7)
            child("STATIC", label, 100 + i, x, y, 120)
            child("EDIT", "", 200 + i, x + 130, y, 250)
        for row, (i, label) in enumerate(buttons):
            child("BUTTON", label, 300 + i, x + 30, 130 + y_offset + row * 25, 160)
        child("STATIC", self.profile.states["idle"], 400, x, 412, 200)
        return source._Controls(
            tuple(created[200 + i] for i in range(len(fields))),
            tuple(created[300 + i] for i in range(len(buttons))),
            created[400],
            tuple(created[100 + i] for i in range(len(fields))),
        )

    @property
    def profile(self):
        return self._profile

    @property
    def binding(self):
        _require(self._binding is not None)
        return self._binding

    @property
    def window(self):
        return self.binding.window

    @property
    def hwnd(self):
        return self.window.hwnd

    @property
    def epoch(self):
        return self._epoch

    @property
    def controls(self):
        return self.binding.controls

    @property
    def owner(self):
        return source._Owner(self.hwnd, os.getpid(), self._tid, self._birth)

    @property
    def writes(self):
        return tuple(self._writes)

    @property
    def invocations(self):
        return tuple(self._invocations)

    @property
    def effects(self):
        return tuple(self._effects)

    @property
    def early(self):
        return self._early

    @property
    def state(self):
        _require(self._owned() and self._root == self.hwnd)
        try:
            controls, state = source._layout(self.hwnd, self.profile)
        except source._Boundary:
            raise Refused("isolated controls changed") from None
        _require(controls == self.controls)
        return state

    @property
    def values(self):
        _require(self.state in self.profile.states)
        return tuple(gui.GetWindowText(child) for child in self.controls.edits)

    def _show(self, state):
        if self.state != state:
            gui.SetWindowText(self.controls.status, self.profile.states[state])
        _require(self.state == state)
        return state

    def _events(self, hwnd, message, wp, lp):
        if message != c.WM_COMMAND or hwnd != self._root or not self._binding:
            return gui.DefWindowProc(hwnd, message, wp, lp)
        try:
            if wp >> 16 == c.EN_CHANGE and lp in self.controls.edits:
                slot = self.controls.edits.index(lp)
                if (wp & 65535) == 200 + slot and self._owned() and gui.GetParent(lp) == hwnd:
                    self._writes.append((slot, gui.GetWindowText(lp)))
            elif self._armed == (wp, lp) and lp in self.controls.buttons:
                self._armed = None
                button = self.controls.buttons.index(lp)
                _require(wp == 300 + button)
                state, values = self.state, self.values
                self._invocations.append(button)
                self._notify(source._INVOKED, lp, c.OBJID_CLIENT, 0)
                if all(values) and (state == "valid" or (state == "idle" and self._delay is None)):
                    self._effects.append((button, values))
                    self._show("ready")
                elif state != "ready":
                    self._early += 1
                    self._show("invalid")
                return 1
        except Exception:
            # Never let a callback fault leak a traceback or look acknowledged.
            return 0
        return 0

    def _validate(self):
        if not all(self.values):
            return self._show("idle")
        # Only a complete form can reveal a dependency error. The app
        # retains all actual edits. Waiting cannot repair their order.
        if self._order_sensitive and self._writes[-1][0] != 0:
            self._order_rejected = True
            return self._show("invalid")
        if self._delay is None:
            return self._show("idle")
        self._remaining = self._delay
        return self._show("checking" if self._remaining else "valid")

    def edit(self, slot, value):
        _value_slots(((slot, value),), len(self.profile.fields))
        _require(value and not self._order_rejected and self.state != "ready")
        count = len(self._writes)
        gui.SetWindowText(self.controls.edits[slot], value)
        _require(len(self._writes) == count + 1 and self._writes[-1] == (slot, value))
        return self._validate()

    def retry_validation(self):
        _require(not self._order_rejected and self.state == "invalid" and self._delay is not None and all(self.values))
        return self._validate()

    def observe(self):
        if self.state == "checking":
            _require(self._remaining > 0)
            self._remaining -= 1
            if self._remaining == 0:
                return self._show("valid")
        return self.state

    def invoke(self, button):
        _require(type(button) is int and 0 <= button < len(self.profile.buttons))
        _require(self._armed is None and self.state in self.profile.states)
        self._armed = (300 + button, self.controls.buttons[button])
        try:
            _require(gui.SendMessage(self.hwnd, c.WM_COMMAND, *self._armed) == 1)
        finally:
            self._armed = None
        return self.state

    def read(self, stop, *, after=0, timeout=5, need_ocr=False):
        _require(math.isfinite(after) and math.isfinite(timeout) and timeout > 0 and not stop.is_set())
        after = max(self._last_taken, after)
        deadline = time.monotonic() + timeout
        taken = time.monotonic()
        while taken <= after:
            _require(after < deadline and not stop.wait(min(0.01, after - taken + 0.0001)))
            taken = time.monotonic()
        _require(taken < deadline)
        state = self.observe()
        self._seq += 1
        rect = gui.GetWindowRect(self.hwnd)
        frame = Frame(self.window, rect, self.epoch, self._seq, taken, None)
        labels = self.profile.fields + self.profile.buttons + (self.profile.states[state],)
        roles = ("edit",) * len(self.profile.fields) + ("button",) * len(self.profile.buttons) + ("text",)
        items = []
        for i, (label, role) in enumerate(zip(labels, roles, strict=True)):
            child = self.controls.handles[i]
            box = gui.GetWindowRect(child)
            items.append(Element(label, role, box, self.binding.runtime[i], allowed=bool(gui.IsWindowEnabled(child))))
        _require(not stop.is_set() and time.monotonic() < deadline)
        self._last_taken = taken
        return Snapshot(frame, tuple(items), True, False, uia_capture=(frame.seq, frame.taken))

    def verify(self, values, *, expected=None):
        _value_slots(values, len(self.profile.fields))
        actual = self.values
        _require(all(actual[i] == v for i, v in values))
        _require(expected is None or self.state == expected)

    def _check(self, profile, w, binding, values, expected_state):
        _require(
            profile == self.profile and w == self.window and binding == self.binding and self.state == expected_state
        )
        self.verify(values, expected=expected_state)

    def dispatch(self, path, req, frame, epoch, focus, stop):
        """Replace only the worker transport, preserving both guards and journal."""

        def prepare():
            edit = req.kind == "set"
            slot = req.memory_fence.slot
            index = slot if edit else len(self.profile.fields) + slot

            def guard():
                _require(self._owned() and req.target == self.window and epoch == self.epoch and not stop.is_set())
                frame.fresh(self.window, self.epoch)
                _require(frame.rect == gui.GetWindowRect(self.hwnd) and req.runtime == self.binding.runtime[index])
                _require(gui.IsWindowEnabled(self.controls.handles[index]))

            def send():
                if edit:
                    self.edit(slot, req.text)
                else:
                    self.invoke(slot)

            verify = (lambda: self.values[slot] == req.text) if edit else None
            return "P0", guard, send, verify

        return execute(
            req,
            Journal(path),
            lambda: guarded_prepare(req, frame, prepare, self._check, stopped=stop.is_set),
            stop.is_set,
        )
