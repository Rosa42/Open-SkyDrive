"""No desktop. Real CLI task registration and local gate. Pixel inference is isolated here."""

import asyncio
from pathlib import Path

import pytest
from PIL import Image

from freefall import cli
from freefall.point import tracking
from freefall.types import DisplayGeometry

TEXT = "Remember which folder contains the seal. Track the moving folder. Choose the folder."
PLAN = dict(
    entity="folder", marker="seal", relation="Remember which folder contains the seal", selection="Choose the folder"
)


class Panel:
    isolated_surface = True
    check_before_post = None
    name = "isolated"
    display = DisplayGeometry(5, 0, 0, 180, 120, scale=1)

    def __init__(self):
        self.count = 0
        self.events = []
        self.started = False
        self.finished = False

    def start(self):
        assert not self.started
        self.started = True

    def grab(self, display, max_edge):
        assert self.started and display == self.display
        self.count += 1
        return Image.new("RGB", (180, 120), "navy")

    def post(self, event):
        if event.kind != "mouse_up":
            assert self.check_before_post()
        self.events.append(event.kind)


def test_unsupported_plan_cannot_schedule_or_open_surface(tmp_path):
    panel = Panel()
    with pytest.raises(ValueError):
        asyncio.run(
            cli.run_selection_on_surface(
                "Never choose this folder.",
                panel,
                complete=lambda *_: PLAN,
                reader=None,
                selector=None,
                approved=True,
                data_dir=tmp_path,
            )
        )
    assert not panel.started and not panel.events


def test_unapproved_never_reads_or_loads_a_model(tmp_path):
    panel = Panel()
    with pytest.raises(PermissionError):
        asyncio.run(
            cli.run_selection_on_surface(
                TEXT,
                panel,
                complete=lambda *_: pytest.fail("unexpected model"),
                reader=None,
                selector=None,
                data_dir=tmp_path,
            )
        )
    assert not panel.started and not panel.events


@pytest.mark.parametrize("risk", [False, True])
def test_product_selection_touches_only_the_surface(monkeypatch, tmp_path, risk):
    from types import SimpleNamespace

    pytest.importorskip("cv2")

    class Seen:
        def __init__(self, _plan, log):
            self.consumed = None

        def observe(self, image, state):
            return dict(token=(1, 1, 9), prompt="Choose the folder", box=(70, 25, 92, 76))

    def answer(*args):
        return SimpleNamespace(choice="select", route="apply", confidence=1, needs_review=False, latency_ms=3)

    monkeypatch.setattr(tracking, "Reference", Seen)
    panel = Panel()
    report = asyncio.run(
        cli.run_selection_on_surface(
            TEXT + (" Delete the selected files permanently." if risk else ""),
            panel,
            complete=lambda *_: PLAN,
            reader=lambda image: [],
            selector=SimpleNamespace(choose=answer),
            approved=True,
            data_dir=tmp_path,
            max_seconds=4,
            fps=10,
        )
    )
    assert panel.started and panel.count >= 2
    assert len(report.actions) == 1
    action = report.actions[0]
    assert action["seq"] > 1 and action["verdict"] == ("deny" if risk else "allow")
    assert panel.events == ([] if risk else ["mouse_move", "mouse_down", "mouse_up"])
    assert report.status != "done"
    assert panel.check_before_post is None
    assert any(Path(tmp_path).glob("selection-*/*.sqlite"))
    if not risk:
        assert action["backend"] == "local"
        assert action["line"] == "click 81 50"


def test_cannot_replace_another_runs_check(tmp_path):
    panel = Panel()

    def check():
        return False

    panel.check_before_post = check
    with pytest.raises(RuntimeError):
        asyncio.run(
            cli.run_selection_on_surface(
                TEXT,
                panel,
                complete=lambda *_: PLAN,
                reader=None,
                selector=None,
                approved=True,
                data_dir=tmp_path,
            )
        )
    assert panel.check_before_post is check and not panel.started


def test_missing_display_is_setup_failure(tmp_path):
    del_display = type("Broken", (Panel,), {"display": property(lambda _: 1 / 0)})
    panel = del_display()
    report = asyncio.run(
        cli.run_selection_on_surface(
            TEXT,
            panel,
            complete=lambda *_: PLAN,
            reader=None,
            selector=None,
            approved=True,
            data_dir=tmp_path,
        )
    )
    assert report.status == "setup_failed" and not panel.started


def test_no_implicit_desktop_permission(tmp_path):
    panel = Panel()
    panel.isolated_surface = False
    with pytest.raises(PermissionError):
        asyncio.run(
            cli.run_selection_on_surface(
                TEXT,
                panel,
                complete=lambda *_: pytest.fail("unexpected model"),
                reader=None,
                selector=None,
                approved=True,
                data_dir=tmp_path,
            )
        )
    assert not panel.started


@pytest.mark.parametrize("lost", ["prompt", "identity", "gap", "review", "wait", "ok"])
def test_choice_is_valid_only_for_one_continuous_observation(monkeypatch, lost):
    from types import SimpleNamespace

    from freefall.types import Frame

    class Frames:
        frame = None
        seq = 0

        def newest(self):
            return self.frame

        async def wait_for(self, predicate, timeout):
            await asyncio.sleep(0)
            self.seq += 1
            self.frame = Frame(b"pixels", 180, 120, self.seq / 10, seq=self.seq, display=Panel.display)
            assert predicate(self.frame)
            return self.frame

    frames = Frames()
    choices = []
    sent = []

    class Observer:
        def __init__(self, *_):
            self.reference = SimpleNamespace(consumed=None)
            self.seq = 0
            self.stream = SimpleNamespace(change=SimpleNamespace(current=lambda *_: True))

        def step(self, f, *_):
            self.seq = f.seq
            candidate = dict(token=1, prompt="Choose the folder", box=(10, 20, 30, 40))
            if f.seq >= 2:
                if lost == "identity":
                    candidate["token"] = 2
                if lost == "prompt":
                    candidate["prompt"] = "Select the folder"
                if lost == "gap" and f.seq == 2:
                    candidate = None
            return {"reset": False}, candidate, None

    def select(*_):
        choices.append(frames.seq)
        return dict(
            selection="select" if len(choices) == 1 and lost != "wait" else "wait", review=lost == "review", sonic_ms=1
        )

    async def dispatch(click):
        assert pointer.current()
        assert pointer.min_interval() >= 0.15
        sent.append(click.seq)
        return True

    async def inline(fn, *args):
        return fn(*args)

    monkeypatch.setattr(
        tracking,
        "asyncio",
        SimpleNamespace(
            to_thread=inline,
            create_task=asyncio.create_task,
            gather=asyncio.gather,
        ),
    )
    monkeypatch.setattr(tracking, "Observer", Observer)
    monkeypatch.setattr(tracking, "select", select)
    pointer = tracking.TrackedPointer(
        PLAN, None, None, max_clicks=1, max_seconds=1, fps=8, report=tracking.SelectionReport()
    )
    pointer.clock = SimpleNamespace(now=lambda: frames.seq / 10)
    pointer.deadline = 1
    assert pointer.min_interval() == 0
    asyncio.run(pointer.point(PLAN["selection"], frames=frames, dispatch=dispatch, should_stop=lambda: False))
    assert not pointer.current()
    assert pointer.min_interval() == 0
    assert sent == ([2] if lost == "ok" else [])
    assert len(choices) == (2 if lost in ("prompt", "identity", "gap") else 1)


def test_capture_can_slow_down_but_not_exceed_configured_rate():
    from freefall.capture.capturer import Capturer
    from freefall.clock import SessionClock

    requested = [0.15, 0]
    cap = Capturer(Panel(), Panel.display, SessionClock(), fps=10, min_interval=lambda: requested.pop(0))
    waits = []
    cap.capture_once = lambda: None

    def wait(seconds):
        waits.append(seconds)
        if not requested:
            cap._stop.set()

    cap._stop.wait = wait
    cap._run()
    assert waits == pytest.approx([0.15, 0.1], abs=0.01)
