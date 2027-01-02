"""A read-only, symbolic view of one explicitly approved classic Win32 form.

The persisted profile contains public aliases. A live Binding is process-local
evidence, sent only to the bounded action worker. It carries no input values
or COM objects. All writes still belong to the existing P0 worker.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
import math
from threading import Event
import time

from screen_control.core import Frame, Refused, Window
from screen_control.scene import Element, Snapshot

from .contract import Profile, assert_id, normalize
from . import windows_source as source

_REFUSAL = "无法复核已授权的原生表单、焦点、时限或当前状态，未批准操作"
_MULTI_DOMAIN = {
    "chrome.exe",
    "firefox.exe",
    "msedge.exe",
    "brave.exe",
    "opera.exe",
    "vivaldi.exe",
    "iexplore.exe",
    "mstsc.exe",
    "msrdc.exe",
    "msedgewebview2.exe",
    "explorer.exe",
    "windowsterminal.exe",
    "conhost.exe",
}


def _windows():
    # Lazy import for non-Windows development and offline tests.
    from screen_control import windows

    return windows


def _redact(fn):
    @wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            pass
        # Outside the exception handler: no provider traceback or chained text.
        raise Refused(_REFUSAL)

    return checked


def _require(valid):
    if not valid:
        raise Refused(_REFUSAL)


@dataclass(frozen=True)
class Binding:
    profile_key: str
    window: Window
    epoch: str
    owner: source._Owner
    controls: source._Controls
    focus: int
    rect: tuple[int, int, int, int]
    # Same ordering as _Controls.handles: edits, buttons, status, static captions.
    runtime: tuple[tuple[int, ...], ...]
    boxes: tuple[tuple[int, int, int, int], ...]
    root_runtime: tuple[int, ...]


def _flag(value):
    # UIA BOOL and VARIANT_BOOL can be represented by ints. A missing value
    # must never imply permission to inspect protected content.
    _require(type(value) in (int, bool) and value in (-1, 0, 1))
    return bool(value)


def _runtime(element):
    key = tuple(element.GetRuntimeId())
    _require(1 <= len(key) <= 64 and all(type(v) is int for v in key))
    return key


def _check_target(profile, w, epoch):
    _require(type(profile) is Profile and type(w) is Window and type(epoch) is str and bool(epoch))
    assert_id(profile.version)
    exe, klass = profile.scope.split("/")
    _require(
        exe not in _MULTI_DOMAIN
        and klass == normalize(w.klass)
        and not klass.startswith(("chrome_widgetwin", "mozillawindowclass", "windows.ui.core.corewindow"))
        and all(type(value) is int and value > 0 for value in (w.hwnd, w.pid, w.started))
    )


def _box(el, rect):
    r = el.CurrentBoundingRectangle
    x, y, right, bottom = rect
    _require(x <= r.left < r.right <= right and y <= r.top < r.bottom <= bottom)
    return (r.left - x, r.top - y, r.right - x, r.bottom - y)


def _value_slots(values, count):
    _require(type(values) is tuple and len(values) <= count)
    unique = set()
    for pair in values:
        _require(type(pair) is tuple and len(pair) == 2)
        slot, text = pair
        _require(
            type(slot) is int
            and 0 <= slot < count
            and slot not in unique
            and type(text) is str
            and len(text) <= 256
            and text.isprintable()
        )
        unique.add(slot)


def _inspect(profile, w, epoch, *, pinned=None, values=(), expected=None, button=None):
    """Validate the entire object set before comparing a single approved input."""
    _check_target(profile, w, epoch)
    _value_slots(values, len(profile.fields))
    if pinned is not None:
        _require(
            type(pinned) is Binding
            and pinned.profile_key == profile.key
            and pinned.window == w
            and pinned.epoch == epoch
        )
    native = _windows()
    native.ensure_dpi_aware()
    owner = source._Owner.bind(w.hwnd, profile)
    _require((owner.hwnd, owner.pid, owner.birth) == (w.hwnd, w.pid, w.started))
    if pinned is not None:
        _require(owner == pinned.owner)
    controls, state = source._snapshot(owner, profile, pinned.controls if pinned else None)
    focus = source.focused(owner)
    _require(focus in controls.edits + controls.buttons)
    if expected is not None:
        _require(state == expected)
    rect = native.rect(w, False)
    x, y, right, bottom = rect
    _require(x < right and y < bottom and (right - x) * (bottom - y) <= 33_554_432)
    ctx = native.automation(w)
    u, api, root = ctx
    _require(root.CurrentProcessId == w.pid and root.CurrentNativeWindowHandle == w.hwnd)
    _require(not _flag(root.CurrentIsPassword) and _flag(root.CurrentIsEnabled) and not _flag(root.CurrentIsOffscreen))
    root_runtime = _runtime(root)
    labels = profile.fields + profile.buttons + (profile.states[state],)
    roles = ("edit",) * len(profile.fields) + ("button",) * len(profile.buttons) + ("text",)
    types = {"edit": u.UIA_EditControlTypeId, "button": u.UIA_ButtonControlTypeId, "text": u.UIA_TextControlTypeId}
    _require(len(controls.edits) == len(profile.fields) == len(controls.captions))
    _require(len(controls.buttons) == len(profile.buttons))
    keys, boxes, items, patterns = [], [], [], []
    for i, child in enumerate(controls.handles):
        role = roles[i] if i < len(labels) else "text"
        el = api.ElementFromHandle(child)
        _require(
            el.CurrentProcessId == w.pid
            and el.CurrentNativeWindowHandle == child
            and el.CurrentControlType == types[role]
            and not _flag(el.CurrentIsPassword)
            and not _flag(el.CurrentIsOffscreen)
        )
        enabled = _flag(el.CurrentIsEnabled)
        _require(enabled == bool(native.gui.IsWindowEnabled(child)))
        _require(enabled or role == "button")
        key = _runtime(el)
        _require(key not in keys and key != root_runtime)
        keys.append(key)
        boxes.append(_box(el, rect))
        if i >= len(labels):
            # Bind captions too, but their text is not an available action or result.
            continue
        if enabled:
            # Match the same name/type query used by the actual dispatch worker.
            selected = native.named(w, labels[i], ctx, edit=role == "edit")
            _require(selected is not None and api.CompareElements(selected, el) and _runtime(selected) == key)
        if role == "edit":
            provider = native.pattern(el, u, "Value")
            _require(provider is not None and not _flag(provider.CurrentIsReadOnly))
            patterns.append(provider)
        elif role == "button" and enabled:
            _require(bool(native.pattern(el, u, "Invoke")))
        items.append(Element(labels[i], role, boxes[-1], key, allowed=enabled))
    binding = Binding(profile.key, w, epoch, owner, controls, focus, rect, tuple(keys), tuple(boxes), root_runtime)
    if pinned is not None:
        _require(binding == pinned)
    if button is not None:
        _require(type(button) is int and 0 <= button < len(profile.buttons))
        _require(items[len(profile.fields) + button].allowed)

    def still_current():
        # Rebind from handles instead of trusting an earlier COM wrapper.
        # Some providers rebuild their element tree without replacing HWNDs.
        _require(_runtime(api.ElementFromHandle(w.hwnd)) == root_runtime)
        for i, child in enumerate(controls.handles):
            fresh = api.ElementFromHandle(child)
            _require(
                _runtime(fresh) == keys[i]
                and fresh.CurrentProcessId == w.pid
                and fresh.CurrentNativeWindowHandle == child
                and not _flag(fresh.CurrentIsPassword)
                and not _flag(fresh.CurrentIsOffscreen)
                and _box(fresh, rect) == boxes[i]
            )
            if i < len(items):
                _require(_flag(fresh.CurrentIsEnabled) == items[i].allowed)
        _require(source._snapshot(owner, profile, controls) == (controls, state))
        _require(source.focused(owner) == focus and native.rect(w, False) == rect)

    still_current()
    if values:
        for slot, text in values:
            _require(patterns[slot].CurrentValue == text)
        still_current()
    return binding, tuple(items)


@_redact
def recheck(
    profile: Profile,
    w: Window,
    binding: Binding,
    values: tuple[tuple[int, str], ...],
    expected_state: str,
    *,
    button: int | None = None,
):
    """Repeat before claim and before send. Pass button when invoking it."""
    _require(type(binding) is Binding and expected_state in profile.states)
    _inspect(profile, w, binding.epoch, pinned=binding, values=values, expected=expected_state, button=button)


class NativeView:
    @_redact
    def __init__(self, profile: Profile, w: Window, epoch: str):
        self._last_taken = 0
        self._binding, _ = _inspect(profile, w, epoch)
        self._profile, self.w, self.epoch, self._seq = profile, w, epoch, 0

    @property
    def profile(self) -> Profile:
        return self._profile

    @property
    def binding(self):
        return self._binding

    @_redact
    def verify(self, values: tuple[tuple[int, str], ...], *, expected=None):
        _inspect(self._profile, self.w, self.epoch, pinned=self.binding, values=values, expected=expected)

    @_redact
    def read(self, stop: Event, *, after=0, timeout=5, need_ocr=False) -> Snapshot:
        """Always take a fresh symbolic observation, including for OCR hints."""
        _require(math.isfinite(timeout) and timeout > 0 and math.isfinite(after) and not stop.is_set())
        deadline = time.monotonic() + timeout
        after = max(after, self._last_taken)
        taken = time.monotonic()
        while taken <= after:
            _require(after < deadline and not stop.wait(min(0.01, after - taken + 0.0001)))
            taken = time.monotonic()
        _require(taken < deadline)
        binding, items = _inspect(self._profile, self.w, self.epoch, pinned=self.binding)
        _require(not stop.is_set() and time.monotonic() < deadline)
        self._last_taken = taken
        self._seq += 1
        frame = Frame(self.w, binding.rect, self.epoch, self._seq, taken, None)
        return Snapshot(frame, items, True, False, uia_capture=(frame.seq, frame.taken))


@_redact
def wait_view(profile: Profile, w: Window, epoch: str, stop: Event, *, timeout=12) -> NativeView:
    """Allow a manual return to the selected window. Never activate it."""
    _require(0 < timeout <= 12)
    deadline = time.monotonic() + timeout
    while not stop.is_set() and time.monotonic() < deadline:
        try:
            view = NativeView(profile, w, epoch)
        except Refused:
            stop.wait(min(0.1, max(0.0, deadline - time.monotonic())))
            continue
        _require(not stop.is_set() and time.monotonic() < deadline)
        return view
    raise Refused(_REFUSAL)
