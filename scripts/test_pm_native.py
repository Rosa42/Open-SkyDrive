"""Pure UIA substitutes. These tests never inspect a real user window."""

from dataclasses import FrozenInstanceError, replace
import pickle
from threading import Event
from time import monotonic
from types import SimpleNamespace

import pytest

from procedural_memory.contract import Profile
from procedural_memory import native, windows_source as source
from screen_control.core import Refused, Window


PROFILE = Profile(
    "demo.exe/form",
    "b" * 32,
    "run",
    ("Field", "Other"),
    ("Run",),
    {key: key.title() for key in ("idle", "checking", "valid", "invalid", "ready")},
)
TARGET = Window(10, 150, 53, "Form")
OWNER = source._Owner(TARGET.hwnd, TARGET.pid, 8, TARGET.started)
CONTROLS = source._Controls((20, 21), (30,), 40, (41, 42))
CANARY = "do-not-output-17"
U = SimpleNamespace(UIA_EditControlTypeId=50004, UIA_ButtonControlTypeId=50000, UIA_TextControlTypeId=50020)


class Value:
    CurrentIsReadOnly = False

    def __init__(self):
        self.text = ""
        self.count = 0

    @property
    def CurrentValue(self):
        self.count += 1
        return self.text


class Control:
    CurrentProcessId = TARGET.pid
    CurrentIsPassword = CurrentIsOffscreen = False
    CurrentIsEnabled = True

    def __init__(self, child, kind):
        self.CurrentNativeWindowHandle = child
        self.CurrentControlType = kind
        self.runtime = (3, child)
        self.provider = Value() if kind == U.UIA_EditControlTypeId else object()
        self.CurrentBoundingRectangle = SimpleNamespace(
            left=102, top=200 + child * 5, right=222, bottom=205 + child * 5
        )

    def GetRuntimeId(self):
        return self.runtime


class App:
    state = "idle"
    owner = OWNER
    controls = CONTROLS
    focused = 20
    rect = (100, 200, 400, 500)
    fault = False

    def __init__(self):
        self.children = {h: Control(h, U.UIA_TextControlTypeId) for h in CONTROLS.handles}
        self.children[TARGET.hwnd] = Control(TARGET.hwnd, 50032)
        for h in CONTROLS.edits:
            self.children[h] = Control(h, U.UIA_EditControlTypeId)
        self.children[30] = Control(30, U.UIA_ButtonControlTypeId)
        self.root = self.children[TARGET.hwnd]
        self.labels = []

    def ElementFromHandle(self, child):
        return self.children[child]

    def CompareElements(self, left, right):
        return left is right

    def named(self, w, name, ctx, edit=False):
        assert w == TARGET
        self.labels.append((name, edit))
        if self.fault:
            raise RuntimeError(CANARY)
        return self.children[{"Field": 20, "Other": 21, "Run": 30, PROFILE.states[self.state]: 40}[name]]

    def snapshot(self, owner, profile, expected):
        assert owner == self.owner and (expected is None or expected == self.controls)
        if self.fault == "obscured":
            raise ValueError("protected " + CANARY)
        return self.controls, self.state


@pytest.fixture
def app(monkeypatch):
    app = App()
    module = SimpleNamespace(
        ensure_dpi_aware=lambda: None,
        rect=lambda w, desktop: app.rect,
        automation=lambda w: (U, app, app.root),
        named=app.named,
        pattern=lambda el, u, name: el.provider,
        gui=SimpleNamespace(IsWindowEnabled=lambda h: app.children[h].CurrentIsEnabled),
    )
    monkeypatch.setattr(native, "_windows", lambda: module)
    monkeypatch.setattr(source._Owner, "bind", lambda hwnd, profile: app.owner)
    monkeypatch.setattr(source, "_snapshot", app.snapshot)
    monkeypatch.setattr(source, "focused", lambda owner: app.focused)
    return app


def test_read_has_exactly_approved_slots_and_is_value_free(app):
    view = native.NativeView(PROFILE, TARGET, "epoch")
    app.children[20].provider.text = CANARY
    snap = view.read(Event(), need_ocr=True)
    assert snap.frame.target == TARGET and snap.frame.epoch == "epoch"
    assert snap.frame.image is None and snap.uia and not snap.ocr
    assert [(e.role, e.label, e.key) for e in snap.items] == [
        ("edit", "Field", (3, 20)),
        ("edit", "Other", (3, 21)),
        ("button", "Run", (3, 30)),
        ("text", "Idle", (3, 40)),
    ]
    assert snap.items[0].box == (2, 100, 122, 105)
    app.state = "ready"
    latest = view.read(Event(), after=snap.frame.taken)
    assert latest.frame.seq > snap.frame.seq and latest.frame.taken > snap.frame.taken
    assert snap.uia_capture == (snap.frame.seq, snap.frame.taken)
    assert latest.uia_capture == (latest.frame.seq, latest.frame.taken)
    assert latest.contains("Ready") and not latest.contains("Idle")
    assert app.children[20].provider.count == 0 and app.children[21].provider.count == 0
    assert CANARY not in repr((latest, view.binding))
    assert pickle.loads(pickle.dumps(view.binding)) == view.binding
    assert view.profile is PROFILE
    with pytest.raises(AttributeError):
        view.profile = replace(PROFILE, goal="another")
    with pytest.raises(FrozenInstanceError):
        view.binding.focus = 21


def test_verify_only_authorized_values_and_recheck_scope_state(app):
    view = native.NativeView(PROFILE, TARGET, "epoch")
    view.verify(((0, ""),))
    assert app.children[20].provider.count and not app.children[21].provider.count
    app.children[20].provider.text = CANARY
    with pytest.raises(Refused) as refusal:
        view.verify(((0, ""),))
    assert CANARY not in str(refusal.value)
    app.state = "valid"
    values = ((0, CANARY), (1, ""))
    binding = pickle.loads(pickle.dumps(view.binding))
    native.recheck(PROFILE, TARGET, binding, values, "valid")
    with pytest.raises(Refused):
        native.recheck(PROFILE, TARGET, binding, values, "idle")
    with pytest.raises(Refused):
        native.recheck(PROFILE, TARGET, binding, values, "unknown")
    with pytest.raises(Refused):
        native.recheck(replace(PROFILE, goal="another"), TARGET, binding, values, "valid")
    with pytest.raises(Refused):
        native.recheck(PROFILE, replace(TARGET, started=56), binding, values, "valid")
    with pytest.raises(Refused):
        native.recheck(PROFILE, TARGET, None, values, "valid")


@pytest.mark.parametrize(
    "bad", [((-1, ""),), ((True, ""),), ((0, ""), (0, "")), ((0, "a\n"),), ((2, ""),), ((0, None),)]
)
def test_invalid_value_approval_never_reads_values(app, bad):
    view = native.NativeView(PROFILE, TARGET, "epoch")
    with pytest.raises(Refused):
        view.verify(bad)
    assert not any(app.children[h].provider.count for h in CONTROLS.edits)


@pytest.mark.parametrize(
    "fault",
    [
        "class",
        "pid",
        "offscreen",
        "password",
        "role",
        "provider",
        "readonly",
        "runtime",
        "duplicate",
        "missing_runtime",
        "status",
        "caption",
        "moved",
        "root",
        "focus",
        "obscured",
        "untrusted_error",
        "epoch",
    ],
)
def test_unsafe_changes_stop_reads_and_worker_recheck(app, fault):
    view = native.NativeView(PROFILE, TARGET, "epoch")
    other = app.children[21]
    if fault == "class":
        app.controls = replace(CONTROLS, buttons=(201,))
    elif fault == "pid":
        other.CurrentProcessId += 1
    elif fault == "offscreen":
        other.CurrentIsOffscreen = True
    elif fault == "password":
        other.CurrentIsPassword = True
    elif fault == "role":
        other.CurrentControlType = U.UIA_ButtonControlTypeId
    elif fault == "provider":
        app.children[30].provider = None
    elif fault == "readonly":
        other.provider.CurrentIsReadOnly = True
    elif fault == "runtime":
        other.runtime = (3, 901)
    elif fault == "duplicate":
        other.runtime = app.children[20].runtime
    elif fault == "missing_runtime":
        other.runtime = ()
    elif fault == "status":
        app.children[40].runtime = (3, 902)
    elif fault == "caption":
        app.children[41].runtime = (3, 903)
    elif fault == "root":
        app.root.runtime = (3, 999)
    elif fault == "focus":
        app.focused = 21
    elif fault == "epoch":
        app.owner = replace(OWNER, birth=54)
    elif fault == "moved":
        app.rect = (98, 200, 398, 500)
    else:
        app.fault = fault
    for fn in [
        lambda: view.read(Event()),
        lambda: view.verify(((0, ""),)),
        lambda: native.recheck(PROFILE, TARGET, view.binding, ((0, ""),), "idle"),
    ]:
        with pytest.raises(Refused) as refusal:
            fn()
        assert CANARY not in str(refusal.value)
    assert not app.children[20].provider.count


def test_revoked_during_uia_lookup_and_wait_time_budget(app):
    view = native.NativeView(PROFILE, TARGET, "epoch")
    stop = Event()
    stop.set()
    with pytest.raises(Refused):
        view.read(stop)
    with pytest.raises(Refused):
        view.read(Event(), after=monotonic() + 7, timeout=0.005)
    with pytest.raises(Refused):
        view.read(Event(), timeout=0)
    with pytest.raises(Refused):
        native.wait_view(PROFILE, TARGET, "epoch", stop)
    original = app.children[21].GetRuntimeId

    def move():
        app.focused = 21
        return original()

    app.children[21].GetRuntimeId = move
    with pytest.raises(Refused):
        view.read(Event())


def test_no_fallback_when_button_is_disabled(app):
    view = native.NativeView(PROFILE, TARGET, "epoch")
    app.state = "checking"
    app.children[30].CurrentIsEnabled = False
    blocked = view.read(Event())
    assert not blocked.items[2].allowed and blocked.contains("Checking")
    app.children[30].CurrentIsEnabled = True
    app.state = "valid"
    assert view.read(Event()).items[2].allowed


def test_unknown_or_multi_domain_targets_refused(app):
    app.focused = 88
    with pytest.raises(Refused):
        native.NativeView(PROFILE, TARGET, "epoch")
    app.focused = 20
    with pytest.raises(Refused):
        native.NativeView(replace(PROFILE, scope="chrome.exe/form"), TARGET, "epoch")
    with pytest.raises(Refused):
        native.NativeView(PROFILE, TARGET, "")


def test_p0_invocation_rejects_disabled_even_if_state_is_current(app):
    view = native.NativeView(PROFILE, TARGET, "epoch")
    app.children[30].CurrentIsEnabled = False
    with pytest.raises(Refused):
        native.recheck(PROFILE, TARGET, view.binding, ((0, ""),), "idle", button=0)
    assert app.children[20].provider.count == 0
    app.children[30].CurrentIsEnabled = True
    native.recheck(PROFILE, TARGET, view.binding, ((0, ""),), "idle", button=0)
    for button in (-1, 1, True):
        with pytest.raises(Refused):
            native.recheck(PROFILE, TARGET, view.binding, (), "idle", button=button)


def test_provider_exception_redacted_even_through_chaining(app):
    class Bad(Value):
        @property
        def CurrentValue(self):
            raise RuntimeError(CANARY)

    view = native.NativeView(PROFILE, TARGET, "epoch")
    app.children[20].provider = Bad()
    with pytest.raises(Refused) as exc:
        view.verify(((0, ""),))
    assert CANARY not in str(exc.value) and exc.value.__context__ is None


def test_reparenting_during_value_read_invalidates_otherwise_equal_value(app):
    class Changed(Value):
        @property
        def CurrentValue(self):
            app.children[40].runtime = (77, 1234)
            return ""

    view = native.NativeView(PROFILE, TARGET, "epoch")
    app.children[20].provider = Changed()
    with pytest.raises(Refused):
        view.verify(((0, ""),))


@pytest.mark.parametrize("attr", ("CurrentIsPassword", "CurrentIsOffscreen"))
def test_privacy_flags_require_explicit_confirmation(app, attr):
    setattr(app.children[20], attr, None)
    with pytest.raises(Refused):
        native.NativeView(PROFILE, TARGET, "epoch")


def test_ambiguous_ui_provider_cannot_swallow_or_relabel_an_attempt(app, monkeypatch):
    original = native._windows()
    monkeypatch.setattr(original, "named", lambda *args, **kwargs: app.children[20])
    with pytest.raises(Refused):
        native.NativeView(PROFILE, TARGET, "epoch")


def test_stop_triggered_while_observing_discards_late_result(app):
    stop = Event()
    view = native.wait_view(PROFILE, TARGET, "epoch", stop)
    original = app.children[21].GetRuntimeId

    def cancelled():
        stop.set()
        return original()

    app.children[21].GetRuntimeId = cancelled
    with pytest.raises(Refused):
        view.read(stop)


def test_low_resolution_clock_does_not_reuse_observation_timestamp(app, monkeypatch):
    from types import SimpleNamespace

    view = native.NativeView(PROFILE, TARGET, "epoch")
    ticks = iter([1.0] * 6 + [1.02] * 5)
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    first = view.read(Event())
    assert view.read(Event()).frame.taken > first.frame.taken


def test_terminal_verification_checks_state_and_values_together(app):
    view = native.NativeView(PROFILE, TARGET, "epoch")
    app.state = "invalid"
    with pytest.raises(Refused):
        view.verify((), expected="ready")

    app.state = "ready"
    view.verify((), expected="ready")
