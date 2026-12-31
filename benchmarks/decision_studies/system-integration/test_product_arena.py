"""A private test double for the browser; no game, desktop or network."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from time import perf_counter

import numpy as np
import pytest

from freefall.act.events import OSEvent
from freefall.act.executor import Executor
from freefall.act.keys import KEY_CODES
from freefall.capture.capturer import Capturer
from freefall.clock import SessionClock
from freefall.commands import parse_line
import product_arena


class Host:
    finished = intermission = holding = False
    fault = None

    def __init__(self):
        self.calls = []
        self.browser = object()
        self.audio = False
        self.threads = set()
        self.entered, self.resume = Event(), Event()
        self.resume.set()

    def call(self, name):
        self.threads.add(get_ident())
        self.calls.append(name)
        if self.fault == name:
            raise RuntimeError("lost reply")

    def __enter__(self):
        self.call("enter")
        return self

    def __exit__(self, *exc):
        self.call("exit")

    def prepare(self, task):
        assert task == "A1"
        self.call("prepare")
        return "Public instructions"

    def start(self):
        self.call("start")

    def grab_image(self):
        self.call("grab")
        self.entered.set()
        assert self.resume.wait(3)
        if self.finished:
            return None
        frame = np.zeros((800, 1280, 3), np.uint8)
        frame[120, 10] = (1, 2, 3)
        return frame

    def move(self, x, y):
        self.call(("move", x, y))

    def down(self):
        self.call("down")
        if not self.intermission:
            self.holding = True

    def up(self):
        self.call("up")
        self.holding = False

    def release_held(self):
        if not self.holding:
            return False
        self.call("release")
        self.holding = False
        return True

    def save_result(self, path):
        assert self.finished and not self.holding
        self.call(("save", path))
        return {"complete": True}

    def type_text(self, value):
        self.call(("typed", value))

    def key_down(self, key):
        self.call(("key_down", key))

    def key_up(self, key):
        self.call(("key_up", key))


@pytest.fixture
def host(monkeypatch):
    fake = Host()

    def factory(**kw):
        fake.call("create")
        assert kw == dict(chrome="test", render="d3d11", audio=fake.audio)
        return fake

    monkeypatch.setattr(product_arena, "ArenaHost", factory)
    return fake


def arena(**options):
    return product_arena.ProductArena("A1", chrome="test", render="d3d11", **options)


def event(kind="mouse_move", x=10.5, y=120.5, **kw):
    return OSEvent(kind, x, y, **kw)


def test_product_capture_and_click_on_one_other_thread(host):
    async def exercise():
        with arena() as env:
            assert env.instructions == "Public instructions" and not env.finished
            assert host.calls == ["create", "enter", "prepare"]
            with pytest.raises(RuntimeError):
                env.grab(env.display, 1280)
            with pytest.raises(RuntimeError):
                env.post(event())
            env.start()
            with pytest.raises(RuntimeError):
                env.start()
            picture = env.grab(env.display, 1280)
            assert picture.mode == "RGB" and picture.size == (1280, 800)
            assert picture.getpixel((10, 120)) == (3, 2, 1)
            clock = SessionClock()
            frame = await asyncio.to_thread(Capturer(env, env.display, clock).capture_once)
            before = perf_counter()
            result = await Executor(env, clock, live=True).execute(parse_line("click 10 120"), frame)
            assert result.injected and not result.error
            assert [e["kind"] for e in env.events] == ["mouse_move", "mouse_down", "mouse_up"]
            assert all((e["x"], e["y"]) == (10.5, 120.5) and before <= e["t"] <= perf_counter() for e in env.events)
            assert host.calls[-3:] == [("move", 10.5, 120.5), "down", "up"]
        assert host.calls[-1] == "exit" and len(host.threads) == 1 and get_ident() not in host.threads
        with pytest.raises(RuntimeError):
            env.post(event())

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "bad",
    [
        event("key_down"),
        event("mouse_drag"),
        event(x=-1),
        event(y=95),
        event(y=800),
        event(x=1280),
        event(x=float("nan")),
        event(y=None),
        event(flags=1),
        event(button="right"),
        event(click_state=2),
    ],
)
def test_outside_capability_never_reaches_browser(host, bad):
    with arena() as env:
        env.start()
        with pytest.raises(ValueError):
            env.post(bad)
        assert not env.events and host.calls[-1] == "start"


def test_mouse_state_rejects_mismatch_repeat_and_masked_panels(host):
    with arena() as env:
        env.start()
        with pytest.raises(RuntimeError):
            env.post(event("mouse_down"))
        env.post(event())
        with pytest.raises(RuntimeError):
            env.post(event("mouse_down", x=12))
        host.intermission = True
        with pytest.raises(RuntimeError):
            env.post(event("mouse_down"))
        host.intermission = False
        env.post(event())
        env.post(event("mouse_down"))
        with pytest.raises(RuntimeError):
            env.post(event("mouse_down"))
        with pytest.raises(RuntimeError):
            env.post(event("mouse_up", x=12))
        env.check_before_post = lambda: False
        env.post(event("mouse_up"))
        with pytest.raises(RuntimeError):
            env.post(event("mouse_up"))
        with pytest.raises(RuntimeError):
            env.post(event("mouse_down"))
        assert host.calls.count("down") == host.calls.count("up") == 1


@pytest.mark.parametrize("kind", ["mouse_move", "mouse_down"])
def test_time_check_runs_after_queued_capture(host, kind):
    with arena() as env, ThreadPoolExecutor(max_workers=2) as pool:
        env.start()
        if kind == "mouse_down":
            env.post(event())
        host.resume.clear()
        capture = pool.submit(env.grab, env.display, 1280)
        assert host.entered.wait(2)
        checked, queued = [], Event()

        def check():
            checked.append(get_ident())
            return not host.resume.is_set()

        env.check_before_post = check

        def submit():
            queued.set()
            env.post(event(kind))

        request = pool.submit(submit)
        assert queued.wait(2)
        host.resume.set()
        capture.result(2)
        with pytest.raises(RuntimeError):
            request.result(2)
        assert checked == list(host.threads) and host.calls[-1] == "grab"


def test_settled_never_replays_frames_or_accepts_new_actions(host, tmp_path):
    with arena() as env:
        env.start()
        with pytest.raises(RuntimeError):
            env.save_result(tmp_path)
        env.post(event())
        env.post(event("mouse_down"))
        host.finished = True
        with pytest.raises(RuntimeError):
            env.grab(env.display, 1280)
        assert env.finished
        with pytest.raises(RuntimeError):
            env.post(event())
        assert env.save_result(tmp_path) == {"complete": True}
        with pytest.raises(RuntimeError):
            env.grab(env.display, 1280)
        with pytest.raises(RuntimeError):
            env.save_result(tmp_path)
    assert env.finished and host.calls.count("release") == 1 and host.calls[-1] == "exit"


def test_end_of_source_stops_capture_without_a_fabricated_frame(host):
    from freefall.clock import SessionClock

    stops = []
    with arena() as env:
        env.start()
        cap = Capturer(env, env.display, SessionClock(), on_capture_lost=lambda: stops.append("end"))
        host.finished = True
        cap._run()
        assert cap.stats["ended"] == 1 and not cap.stats["errors"]
        assert stops == ["end"] and cap.ring.newest() is None
        assert env.events == []


@pytest.mark.parametrize("fault", ["none", "orphan", "coord", "risk", "duplicate", "missing", "seq", "zero"])
def test_reconcile_requires_a_permitted_product_click_for_each_browser_click(fault):
    from types import SimpleNamespace

    from run_selection import reconcile

    rows = [
        dict(seq=i, pressed=True, verdict="allow", backend="local", error=False, line=f"click {i} 180") for i in (1, 2)
    ]
    events = [dict(kind=k, x=i + 0.5, y=180.5) for i in (1, 2) for k in ("mouse_move", "mouse_down", "mouse_up")]
    if fault == "orphan":
        events.append(events[0])
    elif fault == "coord":
        events[1]["x"] = 8.5
    elif fault == "risk":
        rows[1]["verdict"] = "deny"
    elif fault == "duplicate":
        events[2]["kind"] = "mouse_down"
    elif fault == "missing":
        events.pop()
    elif fault == "seq":
        rows[1]["seq"] = 1
    elif fault == "zero":
        rows, events = [], []
    report = SimpleNamespace(actions=rows, counts=dict(proposals=len(rows), pressed=len(rows)))
    assert reconcile(report, events) is (fault == "none")


@pytest.mark.parametrize("fault", ["prepare", "down", "caller"])
def test_close_on_failure_and_never_acknowledge_unknown(host, fault):
    host.fault = fault
    env = arena()
    with pytest.raises(RuntimeError):
        with env:
            env.start()
            env.post(event())
            env.post(event("mouse_down"))
            raise RuntimeError("caller")
    assert host.calls[-1] == "exit"
    if fault == "caller":
        assert not host.holding and host.calls.count("release") == 1
    if fault == "down":
        assert [e["kind"] for e in env.events] == ["mouse_move"]


@pytest.mark.parametrize("fault", ["start", "grab", ("move", 10.5, 120.5), "down", "up"])
def test_unacknowledged_transport_failure_stops_new_actions(host, fault):
    host.fault = fault
    with arena() as env:
        with pytest.raises(RuntimeError, match="lost reply"):
            env.start()
            env.grab(env.display, 1280)
            env.post(event())
            env.post(event("mouse_down"))
            env.post(event("mouse_up"))
        prior = list(host.calls)
        host.fault = None
        for request in (env.start, lambda: env.post(event()), lambda: env.grab(env.display, 1280)):
            with pytest.raises(RuntimeError):
                request()
        assert host.calls == prior
    assert host.calls == [*prior, "exit"]


def test_invalid_capture_is_terminal_no_last_good_frame(host):
    with arena() as env:
        env.start()
        assert env.grab(env.display, 640).size == (640, 400)
        host.grab_image = lambda: None
        with pytest.raises(RuntimeError):
            env.grab(env.display, 1280)
        assert not env.finished
        with pytest.raises(RuntimeError):
            env.post(event())


def test_reentrant_approval_callback_cannot_write_and_must_not_deadlock(host):
    with arena() as env:
        env.start()
        env.check_before_post = lambda: env.post(event())
        with pytest.raises(RuntimeError):
            env.post(event())
        assert host.calls[-1] == "start" and not env.events


def test_panel_between_move_and_down_revokes_move_even_after_panel_ends(host):
    with arena() as env:
        env.start()
        env.post(event())
        host.intermission = True
        env.grab(env.display, 1280)
        host.intermission = False
        env.grab(env.display, 1280)
        with pytest.raises(RuntimeError):
            env.post(event("mouse_down"))
        assert "down" not in host.calls


def test_close_while_authorization_pending_revokes_unposted_event(host, monkeypatch):
    with arena() as env, ThreadPoolExecutor(max_workers=1) as pool:
        env.start()
        checking, closing = Event(), Event()
        submit = env._pool.submit

        def signal_shutdown(method, *args):
            if method == env._shutdown:
                closing.set()
            return submit(method, *args)

        def delayed_verdict():
            checking.set()
            return closing.wait(2)

        monkeypatch.setattr(env._pool, "submit", signal_shutdown)
        env.check_before_post = delayed_verdict
        posted = pool.submit(env.post, event())
        assert checking.wait(2)
        env.close()
        with pytest.raises(RuntimeError):
            posted.result(2)
        assert not env.events and host.calls[-2:] == ["start", "exit"]


def test_stale_check_cannot_prevent_known_release_after_settlement(host):
    with arena() as env:
        env.start()
        env.post(event())
        env.post(event("mouse_down"))
        env.check_before_post = lambda: False
        host.finished = True
        with pytest.raises(RuntimeError):
            env.grab(env.display, 1280)
        env.post(event("mouse_up"))
    assert host.calls[-2:] == ["release", "exit"]
    assert not host.holding and [e["kind"] for e in env.events] == ["mouse_move", "mouse_down", "mouse_up"]


def enter(kind="key_down"):
    return OSEvent(kind, keycode=KEY_CODES["return"], key="return")


def text(value):
    return OSEvent("unicode", text=value)


@pytest.fixture
def listener(host, monkeypatch):
    host.audio = True
    model = object()
    pending = []

    class Audio:
        def __init__(self, browser, *, recognizer, browser_executable):
            assert browser is host.browser and recognizer is model and browser_executable == "test"
            host.call("open_audio")

        def __enter__(self):
            host.call("listen")
            return self

        def __exit__(self, *exc):
            host.call("stop_audio")

        def poll(self):
            host.call("poll")
            events, pending[:] = list(pending), []
            return events

    monkeypatch.setattr(product_arena, "ArenaAudio", Audio)
    return model, pending


def test_audio_lifetime_and_callback_recheck(host, listener):
    model, pending = listener
    with arena(keyboard=True, recognizer=model) as env:
        env.start()
        assert host.calls[-3:] == ["open_audio", "listen", "start"]
        original = {"kind": "final", "text": "first", "published_ms": 100}
        pending.append(original)
        assert env.poll_audio() == [original] and not env.poll_audio()
        pending.append({"kind": "gap"})
        env.check_before_post = lambda: not env.poll_audio()
        with pytest.raises(RuntimeError):
            env.post(text("9"))
        assert not env.events
        env.post(text("5"))
        pending.append({"kind": "error", "reason": "input failure"})
        assert env.poll_audio()[0]["kind"] == "error"
        with pytest.raises(RuntimeError):
            env.post(enter())
    assert host.calls[-2:] == ["stop_audio", "exit"] and len(host.threads) == 1


@pytest.mark.parametrize("fault", ["listen", "start"])
def test_audio_failure_has_no_fallback(host, listener, fault):
    host.fault = fault
    with pytest.raises(RuntimeError):
        with arena(recognizer=listener[0]) as env:
            env.start()
    assert host.calls[-1] == "exit" and host.calls.count("open_audio") == 1
    assert ("stop_audio" in host.calls) == (fault == "start")
    assert ("start" in host.calls) == (fault == "start")


@pytest.mark.parametrize("value", ["0", "2845", "0.59", "=SUM(A1:A4)", "=SUM(AA1234:AA9999)"])
def test_keyboard_product_events_are_paired_and_redacted(host, value):
    async def exercise():
        with arena(keyboard=True) as env:
            env.start()
            assert not env.poll_audio()
            env.check_before_post = lambda: True
            exe = Executor(env, SessionClock(), live=True)
            for command in [f'type "{value}"', "press enter"]:
                result = await exe.execute(parse_line(command), None)
                assert result.injected and not result.error
            assert host.calls[-3:] == [("typed", value), ("key_down", "Enter"), ("key_up", "Enter")]
            assert [e["kind"] for e in env.events] == ["unicode", "key_down", "key_up"]
            assert set(env.events[0]) == {"kind", "t", "length"} and env.events[0]["length"] == len(value)
            assert not any(e.get("text") for e in env.events)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "bad",
    [
        text(""),
        text("42\n"),
        text("-2"),
        text("１２"),
        text("١.٥"),
        text("1e4"),
        text("9" * 12),
        text("=SUM(A2:B3)"),
        text("=SUM(A0:A2)"),
        text("=SUM(A1:A3)+5"),
        text("=SUM(A1:A2)\t"),
        OSEvent("key_down", key="return", keycode=9),
        OSEvent("key_up", key="a"),
        OSEvent("unicode", text="123", flags=1),
        OSEvent("key_down", key="return", keycode=36, flags=1),
    ],
)
def test_bad_keyboard_events_never_reach_browser(host, bad):
    with arena(keyboard=True) as env:
        env.start()
        env.check_before_post = lambda: True
        with pytest.raises(ValueError):
            env.post(bad)
        assert host.calls[-1] == "start" and not env.events


def test_default_no_keyboard_or_audio(host):
    with arena() as env:
        env.start()
        env.check_before_post = lambda: True
        assert env.poll_audio() == []
        for ev in (text("12"), enter(), enter("key_up")):
            with pytest.raises(ValueError):
                env.post(ev)
        assert host.calls[-1] == "start"


def test_keyboard_authority_and_exclusion(host):
    with arena(keyboard=True) as env:
        env.start()
        for check in (None, lambda: False, lambda: 1):
            env.check_before_post = check
            for ev in (text("123"), enter(), event()):
                with pytest.raises(RuntimeError):
                    env.post(ev)
        env.check_before_post = lambda: True
        env.post(event())
        env.post(event("mouse_down"))
        for ev in (text("123"), enter(), enter("key_up")):
            with pytest.raises(RuntimeError):
                env.post(ev)
        env.post(event("mouse_up"))
        env.post(text("123"))
        env.post(enter())
        for ev in (enter(), text("56"), event(), event("mouse_down")):
            with pytest.raises(RuntimeError):
                env.post(ev)
        env.check_before_post = lambda: False
        env.post(enter("key_up"))
        with pytest.raises(RuntimeError):
            env.post(enter("key_up"))
    assert host.calls.count(("key_up", "Enter")) == 1


def test_close_releases_enter_even_after_revocation(host):
    with arena(keyboard=True) as env:
        env.start()
        env.check_before_post = lambda: True
        env.post(text("123"))
        env.post(enter())
        env.check_before_post = lambda: False
    assert host.calls[-2:] == [("key_up", "Enter"), "exit"]


def test_key_up_never_blocked_behind_queued_capture(host):
    with arena(keyboard=True) as env, ThreadPoolExecutor(max_workers=1) as pool:
        env.start()
        env.check_before_post = lambda: True
        env.post(text("12"))
        env.post(enter())
        capture = pool.submit(env.grab, env.display, 1280)
        assert not host.entered.wait(0.05)
        env.post(enter("key_up"))
        assert capture.result(2).size == (1280, 800)
    assert host.calls.index(("key_up", "Enter")) < host.calls.index("grab")


def test_fields_capability_requires_explicit_keyboard_and_asr(host, listener):
    model, _ = listener
    assert not arena().isolated_fields
    assert not arena(keyboard=True).isolated_fields
    assert not arena(recognizer=model).isolated_fields
    assert not arena(keyboard=1, recognizer=model).isolated_fields
    with arena(keyboard=True, recognizer=model) as env:
        assert env.isolated_fields
        env.check_before_post = lambda: not env.poll_audio()
        env.start()
        for _ in range(2):
            for pointer in ("mouse_move", "mouse_down", "mouse_up"):
                env.post(event(pointer))
            env.post(text("123"))
            for invalid in (text("123"), event()):
                with pytest.raises(RuntimeError):
                    env.post(invalid)
            env.post(enter())
            env.post(enter("key_up"))
        assert host.calls.count("down") == 2
        assert host.calls.count(("typed", "123")) == 2


@pytest.mark.parametrize("operation", ["type", "enter"])
def test_queued_keyboard_rechecks_after_capture_and_spoken_correction(host, listener, operation):
    model, pending = listener
    with arena(keyboard=True, recognizer=model) as env, ThreadPoolExecutor(max_workers=2) as pool:
        env.start()
        env.check_before_post = lambda: not env.poll_audio()
        if operation == "enter":
            env.post(text("111"))
        host.resume.clear()
        capture = pool.submit(env.grab, env.display, 1280)
        assert host.entered.wait(2)
        posted = pool.submit(env.post, enter() if operation == "enter" else text("321"))
        pending.append({"kind": "final", "text": "correction", "published_ms": 450})
        host.resume.set()
        capture.result(2)
        with pytest.raises(RuntimeError):
            posted.result(2)
        assert ("key_down", "Enter") not in host.calls and ("typed", "321") not in host.calls


def test_input_check_revoked_during_callback(host):
    with arena(keyboard=True) as env:
        env.start()

        def revoke():
            env.check_before_post = None
            return True

        env.check_before_post = revoke
        with pytest.raises(RuntimeError):
            env.post(text("3"))
        assert not env.events


def test_capture_wait_times_out_but_release_remains_available(host, monkeypatch):
    monkeypatch.setattr(product_arena, "_WAIT_S", 0.02)
    with arena(keyboard=True) as env:
        env.start()
        env.check_before_post = lambda: True
        env.post(text("9"))
        env.post(enter())
        with pytest.raises(TimeoutError):
            env.grab(env.display, 1280)
        env.post(enter("key_up"))
        assert not host.entered.is_set()
        with pytest.raises(RuntimeError):
            env.post(text("9"))


def test_capture_timeout_blocks_late_inputs(host, monkeypatch):
    monkeypatch.setattr(product_arena, "_WAIT_S", 0.03)
    with arena(keyboard=True) as env, ThreadPoolExecutor(max_workers=1) as pool:
        env.start()
        env.check_before_post = lambda: True
        host.resume.clear()
        capture = pool.submit(env.grab, env.display, 1280)
        try:
            assert host.entered.wait(1)
            assert isinstance(capture.exception(timeout=1), TimeoutError)
        finally:
            host.resume.set()
        with pytest.raises(RuntimeError):
            env.post(text("95"))
        assert not env.events


def test_panel_during_edit_invalidates_pending_enter(host):
    with arena(keyboard=True) as env:
        env.start()
        env.check_before_post = lambda: True
        env.post(text("42"))
        host.intermission = True
        env.grab(env.display, 1280)
        host.intermission = False
        env.grab(env.display, 1280)
        with pytest.raises(RuntimeError):
            env.post(enter())
        assert ("key_down", "Enter") not in host.calls


def test_new_approval_never_adopts_earlier_queued_input(host, monkeypatch):
    with arena(keyboard=True) as env, ThreadPoolExecutor(max_workers=2) as pool:
        env.start()
        env.check_before_post = lambda: False
        host.resume.clear()
        capture = pool.submit(env.grab, env.display, 1280)
        assert host.entered.wait(1)
        submit, queued = env._pool.submit, Event()

        def signal_queued(method, *args):
            request = submit(method, *args)
            queued.set()
            return request

        monkeypatch.setattr(env._pool, "submit", signal_queued)
        pending = pool.submit(env.post, text("95"))
        assert queued.wait(1)
        env.check_before_post = lambda: True
        host.resume.set()
        capture.result(2)
        with pytest.raises(RuntimeError):
            pending.result(2)
        assert not env.events


def test_concurrent_audio_timeout_rejects_late_commit(host, listener, monkeypatch):
    model, _ = listener
    monkeypatch.setattr(product_arena, "_WAIT_S", 0.02)
    with arena(keyboard=True, recognizer=model) as env, ThreadPoolExecutor(max_workers=1) as pool:
        env.start()
        checking, resume = Event(), Event()

        def check():
            checking.set()
            return resume.wait(2)

        env.check_before_post = check
        posted = pool.submit(env.post, text("8"))
        assert checking.wait(2)
        with pytest.raises(TimeoutError):
            env.poll_audio()
        resume.set()
        with pytest.raises(RuntimeError):
            posted.result(2)
        assert not env.events and ("typed", "8") not in host.calls


@pytest.mark.parametrize("fault", [("typed", "9234"), ("key_down", "Enter"), ("key_up", "Enter")])
def test_lost_keyboard_ack_is_terminal_never_resent_or_reported(host, fault):
    host.fault = fault
    with arena(keyboard=True) as env:
        env.start()
        env.check_before_post = lambda: True
        with pytest.raises(RuntimeError, match="lost reply"):
            env.post(text("9234"))
            env.post(enter())
            env.post(enter("key_up"))
        for invalid in (text("9234"), enter(), enter("key_up")):
            with pytest.raises(RuntimeError):
                env.post(invalid)
        assert not any("text" in e for e in env.events)
    assert host.calls.count(fault) == 1
    assert len(env.events) == {"typed": 0, "key_down": 1, "key_up": 2}[fault[0]]


@pytest.mark.parametrize(
    "kind,event",
    [
        ("enter", {"kind": "unicode"}),
        ("type", {"kind": "unicode"}),
        ("type", {"kind": "unicode", "length": -1}),
        ("unknown", {"kind": "mouse_down"}),
    ],
)
def test_reconcile_rejects_invalid_bound_events_without_losing_report(kind, event):
    from types import SimpleNamespace
    from run_selection import reconcile

    row = dict(seq=1, pressed=True, verdict="allow", backend="local", error=False, kind=kind, line=kind)
    assert not reconcile(SimpleNamespace(actions=[row], counts=dict(proposals=1, pressed=1)), [event])
