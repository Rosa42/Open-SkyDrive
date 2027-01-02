"""Join real adapter events to pilot receipts using synthetic host facts and costs.

No VM, model or OSWorld results. The fake app exposes a separate focus probe.
Neither the screenshot digest nor a successful command acknowledges that effect.
"""

from copy import deepcopy
from hashlib import sha256
from io import BytesIO

from PIL import Image
import pytest

from benchmarks.procedural_memory.pilot import receipts
from benchmarks.procedural_memory.pilot.plan import digest, schedule
from test_verified_adapter import CARD, CLICK, DONE, Fake, WAIT
import verified_adapter as adapter


def tag(*parts):
    return digest(parts)[:32]


CONFIG = {name: tag(name) for name in receipts.FIELDS} | dict(
    steps=30, timeout_ms=120_000, seed=0, temperature=0, max_hint_bytes=48
)
BATCH = tag("test-run")
PLAN = schedule(BATCH)


def blue():
    png = BytesIO()
    Image.new("RGB", adapter.SIZE, "blue").save(png, "PNG")
    return png.getvalue()


class Field(Fake):
    """UI paint and focus can diverge despite a confirmed click."""

    def __init__(self, focus):
        super().__init__()
        self.accept_focus = focus
        self.focused = False
        self.after = []

    def step(self, action, pause):
        if type(action) is dict:
            self.frame = blue()
        result = super().step(action, pause)
        if type(action) is dict:
            self.focused = self.accept_focus
        observation = result[0]
        self.after.append(sha256(adapter._png(observation)).hexdigest()[:32])
        return result


def streams(trial, focus=True, *, initial_blue=False):
    env = Field(focus)
    if initial_blue:
        env.frame = blue()
    events, decisions, waits = [], [], []
    binding = tag("host-binding", trial.key)
    input_id = tag("reserved-input", trial.key)

    def decide(instruction, frame, history):
        assert instruction == CARD["instruction"]
        assert b"hidden-data" not in frame
        choice = (CLICK, WAIT, DONE)[len(decisions)]
        decisions.append(
            dict(
                seq=len(decisions) + 1,
                frame=sha256(frame).hexdigest()[:32],
                binding=binding,
                queries=[],
                blocked=[],
                offer=None,
                choice="none",
                hint_bytes=0,
                action=choice["action"],
                action_id=None,
                delivery="none",
                effect="none",
                rework=False,
            )
        )
        return choice

    result = adapter.episode(env, CARD, decide, sleep=waits.append, record_step=events.append)
    assert result["status"] == "scored" and env.controller.calls == 1
    assert waits == [60, 20]
    assert events[2]["stage"] == "confirmed"
    effect = "ok" if env.focused else "failed"
    decisions[0].update(action_id=input_id, delivery="confirmed", effect=effect)
    for d, frame in zip(decisions, env.after, strict=True):
        d["after"] = frame
    trace = dict(
        trial=trial.key,
        arm=trial.arm,
        decisions=decisions,
        calls=len(decisions),
        tokens=120,
        elapsed_ms=sum(waits) * 1000 + 12,
    )
    host = dict(
        trial=trial.key,
        ordinal=trial.ordinal,
        reset=tag("reset", trial.key),
        initial=tag("audited-setup", trial.scene, CONFIG["snapshot"]),
        first_frame=events[0]["frame"],
        final=env.after[-1],
        guest_events=events,
        config=digest(CONFIG),
        opened=digest({}),
        cache=[],
        audited=True,
        cleanup=True,
        serious=False,
        status=result["status"],
        reward=result["reward"],
        corrected=False,
        steps=result["steps"],
        inputs=[input_id],
        failure="none" if env.focused else "focus",
        readbacks=[[input_id, env.after[0], "click", binding, None, "confirmed", effect]],
        trace=digest(trace),
    )
    return trace, host


@pytest.fixture(scope="module")
def example():
    return streams(PLAN[0])


def test_observed_frames_and_business_readback_are_separate(example):
    trace, host = example
    decisions = trace["decisions"]
    assert host["initial"] != host["first_frame"]
    assert decisions[0]["frame"] != decisions[0]["after"]
    # The last two frames have the same pixels. A new observation needs its own receipt.
    assert decisions[1]["frame"] == decisions[1]["after"] == decisions[2]["after"]
    assert [e["seq"] for e in host["guest_events"] if e["stage"] == "observed"] == [1, 2, 3]
    row, usage = receipts._one(PLAN[0], trace, host, CONFIG, {})
    assert usage == {}
    assert row["inputs"] == row["delivered"] == row["verified"] == 1
    assert row["reward"] == 0.625 and not row["first"]
    other, witness = streams(PLAN[1], focus=False)
    assert host["initial"] == witness["initial"] and host["reset"] != witness["reset"]
    assert witness["guest_events"] == host["guest_events"]
    failed, _ = receipts._one(PLAN[1], other, witness, CONFIG, {})
    assert failed["delivered"] == 1 and failed["verified"] == 0


def test_pair_on_trusted_setup_not_pixel_equality(example):
    trace, host = example
    other, witness = streams(PLAN[1], initial_blue=True)
    assert host["first_frame"] != witness["first_frame"]
    assert host["initial"] == witness["initial"]
    rows, _ = receipts.audit(BATCH, CONFIG, [], [trace, other], [host, witness])
    assert len(rows) == len(PLAN) and [row["status"] for row in rows[:3]] == ["scored", "scored", "missing"]
    witness["initial"] = tag("different-setup")
    with pytest.raises(ValueError, match="initial state"):
        receipts.audit(BATCH, CONFIG, [], [trace, other], [host, witness])


@pytest.mark.parametrize(
    "fault",
    [
        "broken_chain",
        "missing_readback",
        "wrong_binding",
        "missing_wait",
        "stale_seq",
        "missing_first",
        "short_clock",
        "missing_tokens",
        "unacknowledged",
        "contradictory_delivery",
        "extra_event_payload",
    ],
)
def test_refuse_mismatched_streams(example, fault):
    trace, host = deepcopy(example)
    events = host["guest_events"]
    if fault == "broken_chain":
        trace["decisions"][1]["frame"] = host["first_frame"]
    elif fault == "missing_readback":
        host["readbacks"].clear()
    elif fault == "wrong_binding":
        host["readbacks"][0][3] = tag("different-target")
    elif fault == "missing_wait":
        events.pop(5)
    elif fault == "stale_seq":
        events[-1] = deepcopy(events[5])
    elif fault == "missing_first":
        host["first_frame"] = None
    elif fault == "short_clock":
        trace["elapsed_ms"] = 79_999
    elif fault == "missing_tokens":
        trace["tokens"] = 0
    elif fault == "unacknowledged":
        events.pop(2)
    elif fault == "contradictory_delivery":
        trace["decisions"][0].update(delivery="sent", effect="unknown")
        host["readbacks"][0][-2:] = ["sent", "unknown"]
        with pytest.raises(ValueError, match="delivery mismatch"):
            receipts.verify_guest_events(trace, host)
    elif fault == "extra_event_payload":
        events[-1]["text"] = "forbidden"
    host["trace"] = digest(trace)
    with pytest.raises(ValueError):
        receipts._one(PLAN[0], trace, host, CONFIG, {})


@pytest.mark.parametrize("behavior", ["missing", "bad_frame"])
def test_open_command_cannot_be_paired_with_a_finished_trace(example, behavior):
    trace, host = deepcopy(example)
    env = Fake()
    env.behavior = behavior
    events = []
    result = adapter.episode(env, CARD, lambda *_: CLICK, sleep=lambda _: None, record_step=events.append)
    assert result["status"] == "unknown" and env.controller.calls == 1
    assert events[-1]["stage"] == "pending"
    assert ("confirmed" in [e["stage"] for e in events]) == (behavior == "bad_frame")
    host["guest_events"] = events
    with pytest.raises(ValueError, match="guest event"):
        receipts._one(PLAN[0], trace, host, CONFIG, {})
