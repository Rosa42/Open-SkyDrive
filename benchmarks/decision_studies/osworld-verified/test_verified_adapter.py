"""No virtual machines, desktop access or local services."""

from io import BytesIO
from math import inf, nan

from PIL import Image, PngImagePlugin
import pytest

import verified_adapter as adapter


def screenshot(size=(1920, 1080), fmt="PNG"):
    buf = BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("answer", "hidden-data")
    Image.new("RGB", size, "green").save(buf, fmt, pnginfo=metadata)
    return buf.getvalue()


PNG = screenshot()
CARD = dict(id="task-a", instruction="Choose the field", evaluator={"func": "hidden-data"})
CLICK = dict(action="click", x=1919, y=1079)
DONE = dict(action="done")
WAIT = dict(action="wait")


class Controller:
    def __init__(self):
        self.calls = 0
        self.receipt = {"status": "success", "returncode": 0}

    def execute_python_command(self, token):
        self.calls += 1
        return self.receipt


class Fake:
    action_space = "computer_13"
    require_a11y_tree = require_terminal = False
    vm_secret_mounts = []
    os_type = "Ubuntu"
    screen_width, screen_height = 1920, 1080

    def __init__(self):
        self.controller = Controller()
        self.calls = []
        self.actions = []
        self.result = 0.625
        self.frame = PNG
        self.behavior = "normal"

    def reset(self, *, task_config):
        self.calls.append("reset")
        assert task_config == CARD
        self.controller = Controller()
        return {"screenshot": b"stale"}

    def _get_obs(self):
        self.calls.append("observe")
        return dict(screenshot=self.frame, accessibility_tree=None, terminal=None, instruction="hidden-data")

    def step(self, action, pause):
        assert pause == 0
        self.actions.append(action)
        self.calls.append("step")
        if self.behavior == "timeout":
            raise TimeoutError("hidden-data")
        if self.behavior == "missing":
            self.controller.receipt = None
        if isinstance(action, dict) and self.behavior != "skip" or self.behavior == "unexpected":
            self.controller.execute_python_command("opaque")
        if self.behavior == "duplicate":
            self.controller.execute_python_command("another")
        if self.behavior == "bad_frame":
            self.frame = b"not an image"
        if self.behavior == "lost":
            return None
        return self._get_obs(), 0, action in ("DONE", "FAIL"), {"private": "hidden-data"}

    def evaluate(self):
        self.calls.append("evaluate")
        return self.result


def run(env, action=DONE):
    return adapter.episode(env, CARD, lambda *args: action, sleep=lambda _: None)


def test_public_observations_bounded_history_and_one_final_score():
    env = Fake()
    actions = [CLICK, dict(action="key", keys=["ctrl", "s"]), dict(action="type", text="hi"), WAIT,
               dict(action="right_click", x=1, y=2), dict(action="double_click", x=1, y=0),
               dict(action="scroll", dy=-1), DONE]
    called = 0
    sleeps = []

    def decide(instruction, png, history):
        nonlocal called
        assert instruction == CARD["instruction"]
        assert b"hidden-data" not in png
        with Image.open(BytesIO(png)) as im:
            assert im.size == (1920, 1080) and im.getpixel((0, 0)) == (0, 128, 0)
        assert history == actions[max(0, called - 5):called]
        if len(history) > 1 and "keys" in history[1]:
            history[1]["keys"].clear()
        called += 1
        return actions[called - 1]

    report = adapter.episode(env, CARD, decide, sleep=sleeps.append)
    assert report["status"] == "scored"
    assert report["reward"] == env.result and report["steps"] == 8
    assert env.actions[0] == {"action_type": "CLICK", "parameters": {"x": 1919, "y": 1079}}
    assert env.actions[1] == {"action_type": "HOTKEY", "parameters": {"keys": ["ctrl", "s"]}}
    assert env.actions[-1] == "DONE" and env.actions[3] == "WAIT"
    assert env.controller.calls == 6 and "execute_python_command" not in vars(env.controller)
    assert env.calls[:2] == ["reset", "observe"] and env.calls[-1] == "evaluate"
    assert env.calls.count("evaluate") == 1 and sleeps == [60, 20]
    assert "hidden-data" not in str(report) and "instruction" not in report


@pytest.mark.parametrize("answer,expected", [(dict(action="infeasible"), "FAIL"), (DONE, "DONE")])
def test_only_a_deliberate_choice_can_be_infeasible(answer, expected):
    env = Fake()
    assert run(env, answer)["status"] == "scored"
    assert env.actions == [expected] and env.controller.calls == 0


def test_step_cap_includes_wait_and_never_appends_done():
    env = Fake()
    result = run(env, WAIT)
    assert result["steps"] == 30 and result["truncated"] and result["reward"] == env.result
    assert env.actions == ["WAIT"] * 30 and env.calls.count("evaluate") == 1


@pytest.mark.parametrize("action", [
    "FAIL", "script", [CLICK], {"action": "command"}, dict(DONE, args=[]),
    dict(CLICK, x=True), dict(CLICK, y=1080), dict(CLICK, x=-1), dict(CLICK, x="7"),
    dict(action="key", keys=["ctrl", "alt", "t"]), dict(action="key", keys=["f1", "f2"]),
    dict(action="key", keys=["ctrl+s"]), dict(action="key", keys=["enter", "enter"]),
    dict(action="type", text="x\n"), dict(action="type", text="x" * 129),
    dict(action="scroll", dy=False), dict(action="scroll", dy=0), dict(action="scroll", dy=100),
])
def test_closed_input_language(action):
    env = Fake()
    report = run(env, action)
    assert report["status"] == "policy_error" and report["steps"] == 0
    assert report["reward"] is None and not env.actions and "evaluate" not in env.calls


@pytest.mark.parametrize("field,bad", [
    ("require_a11y_tree", True), ("require_terminal", True), ("vm_secret_mounts", ["bad"]),
    ("action_space", "pyautogui"), ("screen_width", 1280), ("os_type", "Windows"),
])
def test_environment_contract_before_reset(field, bad):
    env = Fake()
    setattr(env, field, bad)
    assert run(env)["status"] == "environment_error" and not env.calls


@pytest.mark.parametrize("bad", [None, b"", b"corrupt", screenshot((100, 100)), screenshot(fmt="GIF")])
def test_bad_initial_image(bad):
    env = Fake()
    env.frame = bad
    assert run(env)["status"] == "environment_error" and not env.actions


def test_policy_timeout_cannot_gain_a_reward():
    def timeout(*args):
        raise TimeoutError("hidden-data")

    env = Fake()
    report = adapter.episode(env, CARD, timeout, sleep=lambda _: None)
    assert not env.actions and report["status"] == "policy_timeout" and report["reward"] is None
    assert "hidden-data" not in str(report)


@pytest.mark.parametrize("behavior", ["skip", "duplicate", "timeout", "bad_frame", "missing", "lost", "unexpected"])
def test_never_retry_uncertain_input(behavior):
    env = Fake()
    env.behavior = behavior
    report = run(env, WAIT if behavior == "unexpected" else CLICK)
    assert len(env.actions) == report["steps"] == 1 and report["status"] == "unknown"
    assert env.controller.calls <= 1 and "execute_python_command" not in vars(env.controller)
    assert report["reward"] is None and "evaluate" not in env.calls


@pytest.mark.parametrize("receipt", [None, {"status": "failure", "returncode": 0},
                                     {"status": "success", "returncode": 1},
                                     {"status": "success", "returncode": False}])
def test_require_guest_process_ack(receipt):
    env = Fake()

    def choose(*args):
        env.controller.receipt = receipt
        return CLICK

    report = adapter.episode(env, CARD, choose, sleep=lambda _: None)
    assert report["status"] == "unknown" and report["steps"] == 1 and env.controller.calls == 1


@pytest.mark.parametrize("score", [nan, -0.1, 1.5, inf, None, "1", {}])
def test_bad_final_score(score):
    env = Fake()
    env.result = score
    report = run(env)
    assert report["status"] == "evaluator_error" and report["reward"] is None
    assert env.calls.count("evaluate") == 1


def test_missing_and_duplicate_rows_cannot_pass():
    row = run(Fake())
    other = dict(row, id="task-b", reward=1)
    ids = ["task-a", "task-b"]
    partial = adapter.aggregate(ids, [row])
    assert partial["status"] == {"not_started": 1, "scored": 1} and partial["complete_mean"] is None
    assert partial["strict_success_rate"] is None
    full = adapter.aggregate(ids, [row, other])
    assert full["complete_mean"] == 0.8125 and full["strict_success_rate"] == 0.5
    for targets, rows in [(ids, [row, row]), (ids, [dict(row, id="x")]), (ids[:1] * 2, [row])]:
        with pytest.raises(ValueError):
            adapter.aggregate(targets, rows)


def test_reinitialize_guest_and_history_between_tasks():
    env = Fake()
    first = []

    def choose(instruction, frame, history):
        first.append(history)
        return CLICK if not history else DONE

    for _ in range(2):
        assert adapter.episode(env, CARD, choose, sleep=lambda _: None)["status"] == "scored"
        assert env.controller.calls == 1
    assert first == [[], [CLICK], [], [CLICK]]


def test_task_reset_failure_never_scores_or_invokes_policy():
    env = Fake()
    called = []

    def bad_reset(**kwargs):
        raise RuntimeError("hidden-data")

    env.reset = bad_reset
    result = adapter.episode(env, CARD, lambda *args: called.append(args), sleep=lambda _: None)
    assert result["status"] == "environment_error" and result["reward"] is None
    assert not called and not env.actions and not env.calls


def test_evaluator_exception_and_result_do_not_spill_into_later_tasks():
    env = Fake()
    calls = []

    def fail():
        calls.append("eval")
        raise RuntimeError("hidden-data")

    env.evaluate = fail
    row = run(env)
    assert row["status"] == "evaluator_error" and row["reward"] is None
    assert calls == ["eval"] and "hidden-data" not in str(row)
    assert adapter.aggregate([CARD["id"]], [row])["complete_mean"] is None


def test_budget_ends_exactly_on_done():
    env = Fake()
    ticks = []

    def decide(*args):
        ticks.append(1)
        return DONE if len(ticks) == 30 else WAIT

    row = adapter.episode(env, CARD, decide, sleep=lambda _: None)
    assert row["steps"] == 30 and not row["truncated"] and row["status"] == "scored"
    assert env.actions == [*(["WAIT"] * 29), "DONE"]


def test_history_is_frozen_before_dispatch():
    env = Fake()
    choice = dict(action="key", keys=["ctrl", "s"])
    step = env.step

    def mutate(action, pause):
        choice["keys"].append("extra")
        return step(action, pause)

    seen = []
    env.step = mutate

    def decide(instruction, png, history):
        seen.append(history)
        return choice if not history else DONE

    assert adapter.episode(env, CARD, decide, sleep=lambda _: None)["status"] == "scored"
    assert seen[-1] == [{"action": "key", "keys": ["ctrl", "s"]}]


@pytest.mark.parametrize("change", [dict(status="scored", reward=1, steps=31),
                                    dict(status="unknown", reward=1), dict(status="scored", reward=nan)])
def test_reject_invalid_reports(change):
    row = dict(run(Fake()), **change)
    with pytest.raises(ValueError):
        adapter.aggregate([CARD["id"]], [row])
