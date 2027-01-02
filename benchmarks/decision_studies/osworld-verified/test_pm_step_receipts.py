"""Offline protocol probes for the optional, evaluator-owned step sink."""

from hashlib import sha256
import re

import pytest
from test_verified_adapter import CARD, CLICK, DONE, Fake, WAIT

import verified_adapter as adapter


def run(env, decide, sink):
    return adapter.episode(env, CARD, decide, sleep=lambda _: None, record_step=sink)


def test_private_two_streams_same_policy_and_score():
    actions = [{"action": "type", "text": "secret-content"}, {"action": "key", "keys": ["ctrl", "s"]}, WAIT, DONE]
    env = Fake()
    events = []
    seen = []

    def sink(event):
        assert "evaluate" not in env.calls
        if event["stage"] == "dispatching":
            assert env.controller.calls == event["seq"] - 1
        if event["stage"] == "confirmed":
            assert env.controller.calls == event["seq"]
        events.append(dict(event))
        event["stage"] = "tampered"
        return dict(action="infeasible")

    def decide(instruction, png, history):
        assert instruction == CARD["instruction"]
        assert history == actions[: len(seen)]
        assert b"hidden-data" not in png
        seen.append(sha256(png).hexdigest()[:32])
        return actions[len(seen) - 1]

    result = run(env, decide, sink)
    control = Fake()
    it = iter(actions)
    assert result == run(control, lambda *_: next(it), None)
    assert result["status"] == "scored"
    assert env.actions == control.actions and env.calls == control.calls
    assert env.controller.calls == 2
    assert all(e.keys() == {"seq", "stage", "action", "frame"} for e in events)
    for seq, action in enumerate(actions, 1):
        actual = [e for e in events if e["seq"] == seq]
        stages = ["prepared", "observed"]
        if seq < 3:
            stages[1:1] = ["dispatching", "confirmed"]
        assert [e["stage"] for e in actual] == stages
        for e in actual:
            assert e["action"] == action["action"]
            assert re.fullmatch(r"[0-9a-f]{32}", e["frame"])
            assert e["frame"] == seen[seq - 1]


def test_post_observation_matches_new_frame():
    env = Fake()
    events = []
    seen = []

    def decide(_instruction, frame, history):
        seen.append(sha256(frame).hexdigest()[:32])
        if not history:
            from PIL import Image
            from io import BytesIO

            buf = BytesIO()
            Image.new("RGB", adapter.SIZE, "blue").save(buf, "PNG")
            env.frame = buf.getvalue()
            return CLICK
        return DONE

    assert run(env, decide, events.append)["status"] == "scored"
    assert seen[0] != seen[1]
    assert [e["frame"] for e in events] == [seen[0]] * 3 + [seen[1]] * 3


@pytest.mark.parametrize("last", [CLICK, DONE, {"action": "infeasible"}])
def test_final_step_observed_before_scoring(last):
    env = Fake()
    events = []
    actions = iter([WAIT] * 29 + [last])

    def score():
        assert events[-1]["stage"] == "observed" and events[-1]["seq"] == 30
        return env.result

    env.evaluate = score
    result = run(env, lambda *_: next(actions), events.append)
    assert result["status"] == "scored"
    assert result["truncated"] == (last == CLICK)
    assert len([e for e in events if e["stage"] == "observed"]) == 30
    assert env.controller.calls == int(last == CLICK)


@pytest.mark.parametrize(
    "behavior,prefix,status",
    [
        ("skip", [], "not_sent"),
        ("timeout", [], "not_sent"),
        ("unexpected", [], "not_sent"),
        ("missing", ["dispatching"], "pending"),
        ("duplicate", ["dispatching", "confirmed"], "pending"),
        ("bad_frame", ["dispatching", "confirmed"], "pending"),
        ("lost", ["dispatching", "confirmed"], "pending"),
    ],
)
def test_unknown_or_no_input_never_retries(behavior, prefix, status):
    env = Fake()
    env.behavior = behavior
    events = []
    result = run(env, lambda *_: WAIT if behavior == "unexpected" else CLICK, events.append)
    assert result["status"] == "unknown" and result["reward"] is None
    assert result["steps"] == 1 and env.controller.calls == int(status == "pending")
    assert [e["stage"] for e in events] == ["prepared", *prefix, status]
    assert "evaluate" not in env.calls and "execute_python_command" not in vars(env.controller)


@pytest.mark.parametrize("when,count", [("prepared", 0), ("dispatching", 0), ("confirmed", 1), ("observed", 1)])
def test_sink_failure_never_retries_or_scores(when, count):
    env = Fake()
    events = []

    def sink(e):
        if e["stage"] == when:
            raise TimeoutError("private recorder details")
        events.append(e)

    result = run(env, lambda *_: CLICK, sink)
    assert result["status"] == "unknown" and result["reward"] is None
    assert "private" not in str(result)
    assert env.controller.calls == count and "evaluate" not in env.calls
    assert "execute_python_command" not in vars(env.controller)
    if count:
        assert events[-1]["stage"] == "pending"


def test_invalid_action_not_logged():
    env = Fake()
    events = []
    result = run(env, lambda *_: dict(action="private"), events.append)
    assert result["status"] == "policy_error"
    assert not events and not env.actions


@pytest.mark.parametrize("cleanup", [True, False])
def test_wrapper_preserves_cleanup_gate(monkeypatch, cleanup):
    from test_checked_vmware import Fake as Inventory, FakeEnv
    from checked_vmware import checked_episode

    monkeypatch.delenv("OSWORLD_VM_SECRET_MOUNTS", raising=False)
    inventory = Inventory()
    events = []

    class Guest(FakeEnv):
        def start(self):
            super().start()
            self.__dict__.update(self.options)
            self.screen_width, self.screen_height = self.screen_size
            self.inner = Fake()
            self.controller = self.inner.controller

        def reset(self, task_config):
            super().reset(lambda: None)

        def _get_obs(self):
            return self.inner._get_obs()

        def step(self, command, pause):
            return self.inner.step(command, pause)

        def evaluate(self):
            return self.inner.evaluate()

        def close(self):
            if cleanup:
                super().close()

    row = checked_episode(
        Guest,
        inventory.bind(),
        CARD,
        lambda *_: DONE,
        cache_dir="private",
        sleep=lambda _: None,
        record_step=events.append,
    )
    assert [e["stage"] for e in events] == ["prepared", "observed"]
    assert row["status"] == ("scored" if cleanup else "cleanup_unknown")
    assert (row["reward"] is not None) == cleanup
    assert bool(inventory.running) == (not cleanup)
