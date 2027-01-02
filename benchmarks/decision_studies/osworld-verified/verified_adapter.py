"""Trusted OSWorld-Verified loop. No VM construction, model, shell or host input."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from math import isfinite
from numbers import Real
import time

from PIL import Image


SIZE = (1920, 1080)
MAX_STEPS = 30
HISTORY = 5
SPECIAL = {"wait": "WAIT", "done": "DONE", "infeasible": "FAIL"}
BUTTONS = {"click": "CLICK", "right_click": "RIGHT_CLICK", "double_click": "DOUBLE_CLICK"}
KEYS = frozenset(
    tuple(k.split("+"))
    for k in (
        "enter",
        "esc",
        "tab",
        "shift+tab",
        "space",
        "up",
        "down",
        "left",
        "right",
        "home",
        "end",
        "backspace",
        "ctrl+a",
        "ctrl+s",
        "ctrl+shift+s",
        "ctrl+f",
        "ctrl+h",
        "ctrl+z",
        "ctrl+y",
        "ctrl+b",
        "ctrl+i",
        "ctrl+u",
        "alt+e",
        "alt+f",
        "alt+v",
        "f10",
    )
)


def action_for_guest(action):
    """Allow exactly one computer_13 action, never arbitrary guest scripting."""
    if type(action) is not dict or type(action.get("action")) is not str:
        raise ValueError("one structured action required")
    kind = action["action"]
    keys = action.keys() - {"action"}
    if kind in SPECIAL and not keys:
        return SPECIAL[kind]
    if kind in BUTTONS and keys == {"x", "y"}:
        x, y = action["x"], action["y"]
        if type(x) is int and type(y) is int and 0 <= x < SIZE[0] and 0 <= y < SIZE[1]:
            return dict(action_type=BUTTONS[kind], parameters=dict(x=x, y=y))
    if kind == "key" and keys == {"keys"}:
        chord = action["keys"]
        if type(chord) is list and all(type(k) is str for k in chord) and tuple(chord) in KEYS:
            if len(chord) == 1:
                return dict(action_type="PRESS", parameters=dict(key=chord[0]))
            return dict(action_type="HOTKEY", parameters=dict(keys=chord.copy()))
    if kind == "type" and keys == {"text"}:
        text = action["text"]
        if type(text) is str and 0 < len(text) <= 128 and text.isascii() and text.isprintable():
            return dict(action_type="TYPING", parameters=dict(text=text))
    if kind == "scroll" and keys == {"dy"}:
        dy = action["dy"]
        if type(dy) is int and 0 < abs(dy) <= 10:
            return dict(action_type="SCROLL", parameters=dict(dy=dy))
    raise ValueError("invalid action")


def _check_env(env):
    if (
        env.action_space != "computer_13"
        or env.os_type != "Ubuntu"
        or env.require_a11y_tree is not False
        or env.require_terminal is not False
        or env.vm_secret_mounts != []
        or (env.screen_width, env.screen_height) != SIZE
    ):
        raise ValueError("unexpected environment settings")


def _png(observation):
    raw = observation["screenshot"]
    if type(raw) not in (bytes, bytearray) or not 0 < len(raw) <= 16 * 1024 * 1024:
        raise ValueError("invalid frame")
    with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
        if image.size != SIZE or getattr(image, "n_frames", 1) != 1:
            raise ValueError("invalid image dimensions")
        # Rebuild from RGB values. No text chunks, EXIF, paths or palette metadata.
        clean = Image.frombytes("RGB", SIZE, image.convert("RGB").tobytes())
    output = BytesIO()
    clean.save(output, format="PNG", compress_level=1)
    return output.getvalue()


def _step(env, action, *, delivery=None):
    """The pinned upstream step drops execute_python_command's response.

    The trusted runner must own this instance exclusively. Intercept a single
    receipt only while stepping, never during setup, observation or scoring.
    """
    controller = env.controller
    command = controller.execute_python_command
    unset = object()
    prior = vars(controller).get("execute_python_command", unset)
    expected = int(type(action) is dict)
    sent = accepted = 0

    def once(payload):
        nonlocal sent, accepted
        sent += 1
        if sent > expected:
            raise RuntimeError("unexpected second input")
        if delivery is not None:
            delivery("dispatching")
        receipt = command(payload)
        if (
            type(receipt) is not dict
            or receipt.get("status") != "success"
            or type(receipt.get("returncode")) is not int
            or receipt["returncode"] != 0
        ):
            raise RuntimeError("unconfirmed delivery")
        if delivery is not None:
            delivery("confirmed")
        accepted += 1
        return receipt

    controller.execute_python_command = once
    try:
        observation, _, done, _ = env.step(action, 0.0)
    finally:
        if prior is not unset:
            controller.execute_python_command = prior
        else:
            del controller.execute_python_command
    if (
        env.controller is not controller
        or sent != expected
        or accepted != expected
        or done is not (action in ("DONE", "FAIL"))
    ):
        raise RuntimeError("inconsistent step result")
    return _png(observation), done


def _recorded_step(env, action, kind, seq, png, record_step):
    """Trusted host only. A command receipt never proves the requested effect.

    A recorder failure aborts this episode. An open dispatch must be reconciled
    even if the sink itself went away before it could record the pending state.
    """
    before = sha256(png).hexdigest()[:32]
    attempted = False

    def emit(stage, frame=before):
        nonlocal attempted
        record_step(dict(seq=seq, action=kind, stage=stage, frame=frame))
        if stage == "dispatching":
            attempted = True

    emit("prepared")
    try:
        after, done = _step(env, action, delivery=emit)
        emit("observed", sha256(after).hexdigest()[:32])
        return after, done
    except Exception:
        emit("pending" if attempted else "not_sent")
        raise


def _reward(value):
    # Some upstream metrics return a boolean predicate.
    if not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid reward")
    return float(value)


def episode(env, config, decide, *, sleep=time.sleep, record_step=None):
    """Run one task with a fresh policy. Lifecycle and hard deadlines belong to the caller.

    An optional trusted event sink receives only step number, action category,
    stage and a frame digest. Its return value never enters the policy or scorer.
    """
    row = dict(id=config["id"], status="environment_error", reward=None, steps=0, truncated=False)
    history = []
    try:
        _check_env(env)
        instruction = config["instruction"]
        if type(instruction) is not str or not instruction.strip():
            raise ValueError("invalid instruction")
        env.reset(task_config=config)
        _check_env(env)
        sleep(60)
        png = _png(env._get_obs())
        for _ in range(MAX_STEPS):
            row["status"] = "policy_error"
            candidate = decide(instruction, png, deepcopy(history))
            action = action_for_guest(candidate)
            # Do not retain a mutable reference to the caller's proposal during I/O.
            record = deepcopy(candidate)
            row["status"] = "unknown"
            row["steps"] += 1
            if record_step is None:
                png, done = _step(env, action)
            else:
                png, done = _recorded_step(env, action, record["action"], row["steps"], png, record_step)
            if done:
                break
            history.append(record)
            history = history[-HISTORY:]
        else:
            row["truncated"] = True
        row["status"] = "evaluator_error"
        sleep(20)
        reward = _reward(env.evaluate())
        row.update(status="scored", reward=reward)
    except TimeoutError:
        if row["status"] == "policy_error":
            row["status"] = "policy_timeout"
    except Exception:
        # The stage is the only diagnostic returned. Do not emit error strings
        # originating from instructions, private setup data, or model output.
        pass
    return row


def aggregate(scheduled_ids, rows):
    """Count the full frozen schedule, including tasks with no receipt."""
    planned = list(scheduled_ids)
    remaining = set(planned)
    if not planned or len(planned) != len(remaining):
        raise ValueError("expected unique task schedule")
    statuses = Counter()
    rewards = []
    steps = []
    for row in rows:
        if row["id"] not in remaining:
            raise ValueError("unknown or repeated task")
        remaining.remove(row["id"])
        statuses[row["status"]] += 1
        if row["status"] == "scored":
            if type(row["steps"]) is not int or not 1 <= row["steps"] <= MAX_STEPS:
                raise ValueError("invalid step count")
            rewards.append(_reward(row["reward"]))
            steps.append(row["steps"])
        elif row.get("reward") is not None:
            raise ValueError("unverified score")
    if remaining:
        statuses["not_started"] += len(remaining)
    total = len(planned)
    complete = len(rewards) == total
    return dict(
        scheduled=total,
        scored=len(rewards),
        status=dict(statuses),
        missing_ids=[i for i in planned if i in remaining],
        complete_mean=sum(rewards) / total if complete else None,
        strict_success_rate=rewards.count(1.0) / total if complete else None,
        mean_steps=sum(steps) / total if complete else None,
    )
