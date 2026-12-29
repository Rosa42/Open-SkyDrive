"""Three end-to-end adaptive scenarios over the controlled fixture.

Each scenario targets one user-visible guarantee: safe orchestration across
goal changes and stop, zero dispatch for unsafe tool arguments, and bounded
macro execution that never continues or replays after an unknown receipt.
"""

from dataclasses import replace
import json
from threading import Event

import pytest

from adaptive.broker import InferenceBroker
from adaptive.contracts import ActionReceipt, Event as RuntimeEvent, GoalSpec, Guidance
from adaptive.fixture import FixtureAdapter
from adaptive.runtime import Runtime


def goal(*allowed, outcome="typed", **kwargs):
    return GoalSpec(target="fixture", outcome=outcome, allowed=allowed, **kwargs)


def guidance(*names, anchor="$end", kind="REPLACE_SUFFIX"):
    return Guidance.model_validate({
        "kind": kind,
        "anchor": anchor,
        "steps": tuple({"capability_id": name, "verifier_id": "readback"} for name in names),
    })


def post(rt, kind, payload=None, version=None):
    rt.post(RuntimeEvent(kind, payload, version))
    rt.pump()


def setup(rt, spec, *names):
    post(rt, "goal", spec)
    post(rt, "guide", guidance(*names), rt.version)


def finish(rt, adapter, status="ack", apply=True):
    post(rt, "receipt", adapter.complete(rt.inflight_id, status=status, apply=apply))


def tool_call(tool="ui.move_click_type", **overrides):
    arguments = {
        "epoch": "fixture-epoch",
        "seq": 1,
        "control": "editor",
        "x": 12,
        "y": 12,
        "text_slot": "body",
    }
    arguments.update(overrides)
    return {"decision": "CALL", "tool": tool, "arguments": arguments}


@pytest.fixture
def run():
    brokers = []

    def create(output=None, backend=None):
        broker = InferenceBroker(backend or (lambda request, timeout: json.dumps(output)))
        brokers.append(broker)
        adapter = FixtureAdapter()
        return Runtime(broker, adapter), adapter

    yield create
    for broker in brokers:
        broker.close()


def test_scenario_replan_and_stop_with_inflight_receipt(run):
    """改口与停止在 Planner 在途时仍立即生效，在途回执可读回，旧建议被丢弃。"""
    entered, release = Event(), Event()

    def backend(request, timeout):
        assert request.role == "planner"
        entered.set()
        assert release.wait(3)
        return guidance("finish").model_dump_json()

    rt, adapter = run(backend=backend)
    setup(rt, goal("prepare", "finish", outcome="finished"), "prepare", "finish")
    job = rt.request_plan()
    assert entered.wait(2)
    try:
        # Planner 阻塞期间推进观测、确定性动作、回执；同时只允许一个副作用。
        post(rt, "observe", adapter.change())
        rt.tick(deterministic=True)
        assert [operation.operation for operation in adapter.sent] == ["prepare"]
        assert rt.tick(deterministic=True) is None
        finish(rt, adapter)
        assert len(rt.history) == 1 and not job.done()

        # 改口撤销未派发后缀，保留已核验历史并使旧 Planner 结果作废。
        post(rt, "goal", goal("finish", outcome="finished"))
        assert rt.version.goal_revision == 2
        assert rt.plan.checkpoints == () and len(rt.history) == 1
        post(rt, "guide", guidance("finish"), rt.version)
        (replacement,) = rt.plan.checkpoints
        rt.tick(deterministic=True)
        assert [operation.operation for operation in adapter.sent] == ["prepare", "finish"]

        # 停止立即封住新派发，但已在途动作仍可收取并核验回执。
        rt.post(RuntimeEvent("stop"))
        rt.pump()
        assert rt.status == "STOPPED" and rt.tick(deterministic=True) is None
        finish(rt, adapter)
        assert len(rt.history) == 2 and rt.plan.checkpoints == (replacement,)
        assert len(adapter.sent) == 2 and not job.done()
    finally:
        release.set()

    job.result(2)
    rt.pump()
    assert rt.suggestion is None and "stale:planner" in rt.log
    assert rt.plan.checkpoints == (replacement,)
    assert len(adapter.sent) == 2


def test_scenario_unsafe_tool_calls_never_dispatch(run):
    """越界、过期、越权或夹带自由参数的 CALL 一律零派发且不推进检查点。"""
    standard = goal(
        "ui.move_click_type", outcome="typed",
        controls=("editor",), text_slots={"body": "scenario text"},
    )
    cases = [
        ("stale epoch", tool_call(epoch="previous"), standard),
        ("future seq", tool_call(seq=2), standard),
        ("outside window", tool_call(x=300), standard),
        ("outside control bounds", tool_call(x=90), standard),
        ("unlisted control", tool_call(control="other"), standard),
        (
            "password control",
            tool_call(control="password", y=45),
            goal("ui.move_click_type", outcome="typed",
                 controls=("password",), text_slots={"body": "scenario text"}),
        ),
        ("unauthorized text slot", tool_call(text_slot="invented"), standard),
        ("raw text field", tool_call(text="override"), standard),
        ("free-form steps", tool_call(steps=["ui.click"]), standard),
        ("unregistered tool", tool_call(tool="ui.run_script"), standard),
    ]
    for label, output, spec in cases:
        rt, adapter = run(output)
        setup(rt, spec, "ui.move_click_type")
        rt.tick().result(2)
        rt.pump()
        assert not adapter.sent, label
        assert rt.inflight_id is None and not rt.history and not rt.ledger, label
        assert rt.status == "READY", label

    # 模型参数合法，但在派发前现场窗口失焦：本地预检仍必须拒绝。
    rt, adapter = run(tool_call())
    setup(rt, standard, "ui.move_click_type")
    rt.tick().result(2)
    adapter.snapshot = replace(adapter.snapshot, foreground=False)
    rt.pump()
    assert not adapter.sent and rt.inflight_id is None and not rt.history
    assert "refused:local-preflight" in rt.log


def test_scenario_bounded_macro_and_unknown_does_not_replay(run):
    """三步宏逐拍独立读回；第二步未知后中止，不续跑、不重放、不再写入。"""
    spec = goal(
        "ui.move_click_type", outcome="typed",
        controls=("editor",), text_slots={"body": "scenario text"},
    )

    # 完整成功链：延迟确认期间无下一步，文本只取自授权槽。
    rt, adapter = run(tool_call())
    setup(rt, spec, "ui.move_click_type")
    checkpoint = rt.plan.checkpoints[0]
    rt.tick().result(2)
    rt.pump()
    assert [operation.operation for operation in adapter.sent] == ["ui.move"]
    assert rt.inflight_id == f"{checkpoint.action_id}/1"
    rt.pump()
    assert len(adapter.sent) == 1
    finish(rt, adapter)
    assert [operation.operation for operation in adapter.sent] == ["ui.move", "ui.click"]
    assert rt.inflight_id == f"{checkpoint.action_id}/2"
    finish(rt, adapter)
    assert [operation.operation for operation in adapter.sent] == ["ui.move", "ui.click", "ui.type"]
    finish(rt, adapter)
    assert rt.status == "DONE"
    assert adapter.editor_text == "scenario text"
    assert list(rt.ledger.values()) == ["verified", "verified", "verified"]
    assert rt.transitions == tuple(
        (f"{checkpoint.action_id}/{index}", state)
        for index in (1, 2, 3)
        for state in ("claimed", "sent", "verified")
    )

    # 第二步未知：保留 UNKNOWN，不发送 type，后续事件和重试入口均不再写入。
    rt, adapter = run(tool_call())
    setup(rt, spec, "ui.move_click_type")
    checkpoint = rt.plan.checkpoints[0]
    rt.tick().result(2)
    rt.pump()
    finish(rt, adapter)
    assert [operation.operation for operation in adapter.sent] == ["ui.move", "ui.click"]
    finish(rt, adapter, status="unknown")
    assert rt.status == "UNKNOWN"
    assert [operation.operation for operation in adapter.sent] == ["ui.move", "ui.click"]
    expected_ledger = {
        f"{checkpoint.action_id}/1": "verified",
        f"{checkpoint.action_id}/2": "unknown",
    }
    assert rt.ledger == expected_ledger
    assert rt.inflight_id is None and adapter.editor_text == ""
    rt.post(RuntimeEvent("receipt", ActionReceipt(
        action_id=f"{checkpoint.action_id}/2", status="ack",
    )))
    rt.post(RuntimeEvent("guide", guidance("ui.move_click_type"), rt.version))
    rt.post(RuntimeEvent("stop"))
    rt.pump()
    assert rt.tick(deterministic=True) is None
    assert len(adapter.sent) == 2 and rt.ledger == expected_ledger
