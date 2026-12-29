from dataclasses import replace
import json
from threading import Event
from types import SimpleNamespace

import pytest

from adaptive.broker import InferenceBroker
from adaptive.contracts import ActionReceipt, Event as RuntimeEvent, GoalSpec, Guidance
from adaptive.fixture import FixtureAdapter
from adaptive.runtime import Runtime


def goal(*allowed, outcome="finished", **kwargs):
    return GoalSpec(target="fixture", outcome=outcome, allowed=allowed, **kwargs)


def guide(*names, anchor="$end", kind="REPLACE_SUFFIX"):
    return Guidance.model_validate({
        "kind": kind, "anchor": anchor,
        "steps": tuple({"capability_id": name, "verifier_id": "readback"} for name in names),
    })


def post(rt, kind, payload=None, version=None):
    rt.post(RuntimeEvent(kind, payload, version))
    rt.pump()


def setup(rt, spec, *names):
    post(rt, "goal", spec)
    post(rt, "guide", guide(*names), rt.version)


def finish(rt, adapter, status="ack", apply=True):
    post(rt, "receipt", adapter.complete(rt.inflight_id, status=status, apply=apply))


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


@pytest.mark.parametrize("mutation", ["goal", "guide", "observe"])
def test_late_planner_cannot_publish(run, mutation):
    entered, release = Event(), Event()

    def backend(request, timeout):
        entered.set()
        assert release.wait(3)
        return guide("finish").model_dump_json()

    rt, adapter = run(backend=backend)
    setup(rt, goal("prepare", "finish"), "prepare")
    job = rt.request_plan()
    assert entered.wait(2)
    try:
        if mutation == "goal":
            post(rt, "goal", goal("finish"))
        elif mutation == "guide":
            post(rt, "guide", guide("finish"), rt.version)
        else:
            post(rt, "observe", adapter.change())
        current = rt.plan
    finally:
        release.set()
    job.result(2)
    rt.pump()
    assert rt.suggestion is None
    assert rt.plan == current
    assert "stale:planner" in rt.log


def test_planner_overlaps_wait_dispatch_receipt_and_stop(run):
    entered, release = Event(), Event()

    def backend(request, timeout):
        entered.set()
        assert release.wait(3)
        return guide("finish").model_dump_json()

    rt, adapter = run(backend=backend)
    setup(rt, goal("prepare", "finish"), "prepare", "finish")
    job = rt.request_plan()
    assert entered.wait(2)
    try:
        post(rt, "observe", adapter.change())
        rt.tick(deterministic=True)
        assert len(adapter.sent) == 1 and rt.inflight_id
        rt.tick(deterministic=True)
        assert len(adapter.sent) == 1 and not job.done()
        rt.post(RuntimeEvent("stop"))
        rt.tick(deterministic=True)
        finish(rt, adapter)
        assert rt.status == "STOPPED" and len(rt.history) == 1
        assert len(adapter.sent) == 1 and not job.done()
    finally:
        release.set()
    job.result(2)
    rt.pump()
    assert rt.suggestion is None
    assert len(adapter.sent) == 1


def test_planner_only_suggests_and_adoption_is_versioned(run):
    rt, adapter = run(guide("finish").model_dump(mode="json"))
    post(rt, "goal", goal("finish"))
    rt.request_plan().result(2)
    rt.pump()
    assert rt.suggestion and not rt.plan.checkpoints and not adapter.sent
    stale = rt.version
    post(rt, "observe", adapter.change())
    post(rt, "accept", None, stale)
    assert not rt.plan.checkpoints
    rt.request_plan().result(2)
    rt.pump()
    post(rt, "accept", None, rt.version)
    assert rt.plan.checkpoints[0].step.capability_id == "finish"


def test_guidance_keeps_claimed_history_and_suffix_id(run):
    rt, adapter = run()
    setup(rt, goal("prepare", "finish", "mark", forbidden=("mark",)), "prepare", "finish")
    first, last = rt.plan.checkpoints
    rt.tick(deterministic=True)
    original = rt.plan
    post(rt, "guide", guide("prepare", anchor=last.id, kind="INSERT_BEFORE"), rt.version)
    assert rt.plan == original
    finish(rt, adapter)
    for guidance in (guide("finish", anchor=first.id), guide("mark", anchor=last.id),
                     guide("finish", anchor=last.id).model_copy(update={
                         "steps": ({"capability_id": "finish", "verifier_id": "unregistered"},),
                     })):
        post(rt, "guide", guidance, rt.version)
        assert rt.plan == original
    post(rt, "guide", guide("prepare", anchor=last.id, kind="INSERT_BEFORE"), rt.version)
    assert rt.plan.checkpoints[0] == first
    assert rt.plan.checkpoints[-1].action_id == last.action_id
    assert len(rt.history) == 1
    preserved = rt.plan.checkpoints[:2]
    post(rt, "guide", guide("finish", anchor=last.id), rt.version)
    assert rt.plan.checkpoints[:2] == preserved
    assert rt.plan.checkpoints[-1].action_id != last.action_id


@pytest.mark.parametrize("output", [
    {"decision": "INVENT", "option_id": "act"},
    {"decision": "ACT", "option_id": "wait"},
    {"decision": "ACT", "option_id": "foreign"},
    {"decision": "ACT", "option_id": "act", "coordinates": [1, 2]},
])
def test_reject_illegal_decision(run, output):
    rt, adapter = run(output)
    setup(rt, goal("finish"), "finish")
    rt.tick().result(2)
    rt.pump()
    assert not adapter.sent


@pytest.mark.parametrize("kind", ["WAIT", "OBSERVE", "DEFER", "ASK_USER", "STOP_PROPOSAL"])
def test_nonwriting_decisions(run, kind):
    rt, adapter = run({"decision": kind, "option_id": kind.lower()})
    setup(rt, goal("finish"), "finish")
    rt.tick().result(2)
    rt.pump()
    assert rt.last_decision == kind
    assert not adapter.sent


def test_act_compatibility_and_readback(run):
    rt, adapter = run({"decision": "ACT", "option_id": "act"})
    setup(rt, goal("finish"), "finish")
    rt.tick().result(2)
    rt.pump()
    assert rt.status != "DONE"
    finish(rt, adapter)
    assert rt.status == "DONE"


@pytest.mark.parametrize(("status", "apply"), [("unknown", True), ("ack", False), ("failed", False)])
def test_unknown_or_failed_receipt_never_retries(run, status, apply):
    rt, adapter = run()
    setup(rt, goal("finish"), "finish")
    rt.tick(deterministic=True)
    rt.tick(deterministic=True)
    finish(rt, adapter, status, apply)
    setup(rt, goal("finish"), "finish")
    rt.tick(deterministic=True)
    assert rt.status in {"UNKNOWN", "BLOCKED"}
    assert len(adapter.sent) == 1


def tool_call(tool="ui.move_click_type", **kwargs):
    arguments = {"epoch": "fixture-epoch", "seq": 1, "control": "editor",
                 "x": 12, "y": 12, "text_slot": "body"}
    arguments.update(kwargs)
    return {"decision": "CALL", "tool": tool, "arguments": arguments}


def tool_goal(tool="ui.move_click_type"):
    return goal(tool, outcome="typed", controls=("editor",), text_slots={"body": "authorized text"})


@pytest.mark.parametrize("arguments", [
    {"x": 300}, {"x": -1}, {"x": True}, {"x": "12"}, {"x": 90}, {"seq": 0},
    {"epoch": "foreign"}, {"control": "password"}, {"control": "other"}, {"text_slot": "invented"},
    {"text": "override"}, {"steps": ["loop"]}, {"window": "other"},
])
def test_tool_rejects_unbounded_or_stale_arguments(run, arguments):
    rt, adapter = run(tool_call(**arguments))
    setup(rt, tool_goal(), "ui.move_click_type")
    rt.tick().result(2)
    rt.pump()
    assert not adapter.sent


@pytest.mark.parametrize("change", [{"foreground": False}, {"pid": 900}, {"instance": 3},
                                    {"rect": (0, 0, 20, 20)}])
def test_live_window_drift_without_observation_event(run, change):
    rt, adapter = run(tool_call())
    setup(rt, tool_goal(), "ui.move_click_type")
    rt.tick().result(2)
    adapter.snapshot = replace(adapter.snapshot, **change)
    rt.pump()
    assert not adapter.sent


@pytest.mark.parametrize("change", [{"patch": "different"}, {"enabled": False}, {"password": True}])
def test_live_control_drift_without_observation_event(run, change):
    rt, adapter = run(tool_call())
    setup(rt, tool_goal(), "ui.move_click_type")
    rt.tick().result(2)
    editor, *others = adapter.snapshot.controls
    adapter.snapshot = replace(adapter.snapshot, controls=(replace(editor, **change), *others))
    rt.pump()
    assert not adapter.sent


@pytest.mark.parametrize("interrupt", [None, "stop", "goal", "observe", "unknown", "failed"])
def test_macro_children_verified_in_order_and_never_replayed(run, interrupt):
    rt, adapter = run(tool_call())
    setup(rt, tool_goal(), "ui.move_click_type")
    rt.tick().result(2)
    rt.pump()
    first = rt.inflight_id
    assert [item.operation for item in adapter.sent] == ["ui.move"]
    rt.tick()
    assert len(adapter.sent) == 1
    if interrupt == "stop":
        post(rt, "stop")
    if interrupt == "goal":
        post(rt, "goal", tool_goal())
    if interrupt == "observe":
        post(rt, "observe", adapter.change())
    finish(rt, adapter, interrupt if interrupt in {"unknown", "failed"} else "ack")
    if interrupt:
        assert len(adapter.sent) == 1
        assert rt.status in {"STOPPED", "UNKNOWN", "BLOCKED"}
        assert rt.ledger[first] == {"unknown": "unknown", "failed": "failed"}.get(interrupt, "verified")
    else:
        assert [item.operation for item in adapter.sent] == ["ui.move", "ui.click"]
        finish(rt, adapter)
        assert adapter.sent[-1].text == "authorized text"
        finish(rt, adapter)
        assert rt.status == "DONE"
        assert [item.operation for item in adapter.sent] == ["ui.move", "ui.click", "ui.type"]
        assert list(rt.ledger.values()) == ["verified"] * 3
    rt.tick()
    assert len(adapter.sent) == (1 if interrupt else 3)


@pytest.mark.parametrize(("tool", "outcome", "params"), [
    ("ui.move", "moved", {"x": 12, "y": 12}),
    ("ui.click", "clicked", {"x": 12, "y": 12}),
    ("ui.double_click", "clicked", {"x": 12, "y": 12}),
    ("ui.right_click", "clicked", {"x": 12, "y": 12}),
    ("ui.type", "typed", {"text_slot": "body"}),
    ("ui.key", "keyed", {"key": "tab"}),
    ("ui.invoke", "invoked", {}),
])
def test_each_registered_primitive(run, tool, outcome, params):
    output = {"decision": "CALL", "tool": tool,
              "arguments": {"epoch": "fixture-epoch", "seq": 1, "control": "editor", **params}}
    rt, adapter = run(output)
    setup(rt, goal(tool, outcome=outcome, controls=("editor",), text_slots={"body": "authorized"}), tool)
    rt.tick().result(2)
    rt.pump()
    assert [operation.operation for operation in adapter.sent] == [tool]
    finish(rt, adapter)
    assert rt.status == "DONE"


def test_receipt_timeout_and_late_ack_remain_unknown():
    now = [10]
    with InferenceBroker(lambda request, timeout: "{}") as broker:
        adapter = FixtureAdapter()
        rt = Runtime(broker, adapter, clock=lambda: now[0], action_timeout=5)
        setup(rt, goal("finish"), "finish")
        rt.tick(deterministic=True)
        action_id = rt.inflight_id
        post(rt, "receipt", ActionReceipt(action_id="other", status="ack"))
        assert rt.inflight_id == action_id
        now[0] += 5
        rt.pump()
        post(rt, "receipt", adapter.complete(action_id))
        rt.tick(deterministic=True)
        assert rt.ledger == {action_id: "unknown"}
        assert rt.status == "UNKNOWN" and len(adapter.sent) == 1 and not rt.history


def test_goal_change_during_planning_processes_old_receipt(run):
    entered, release = Event(), Event()

    def backend(request, timeout):
        entered.set()
        assert release.wait(3)
        return guide("finish").model_dump_json()

    rt, adapter = run(backend=backend)
    setup(rt, goal("prepare", "finish"), "prepare")
    rt.tick(deterministic=True)
    job = rt.request_plan()
    assert entered.wait(2)
    try:
        post(rt, "goal", goal("finish"))
        rt.tick(deterministic=True)
        finish(rt, adapter)
        assert len(rt.history) == 1 and not rt.plan.checkpoints and not job.done()
    finally:
        release.set()
    job.result(2)
    rt.pump()
    assert rt.suggestion is None and len(adapter.sent) == 1


@pytest.mark.parametrize("spec", [None, goal("finish", outcome="not_registered"),
                                  goal("finish", forbidden=("finish",))])
def test_goal_without_valid_authorization_clarifies(run, spec):
    rt, adapter = run()
    setup(rt, goal("finish"), "finish")
    post(rt, "goal", spec)
    assert rt.status == "CLARIFY"
    assert rt.request_plan() is None and rt.tick(deterministic=True) is None
    assert not adapter.sent


def test_macro_second_step_unknown_prevents_type_and_has_child_ledger(run):
    rt, adapter = run(tool_call())
    setup(rt, tool_goal(), "ui.move_click_type")
    checkpoint = rt.plan.checkpoints[0]
    rt.tick().result(2)
    rt.pump()
    finish(rt, adapter)
    finish(rt, adapter, status="unknown")
    assert rt.status == "UNKNOWN"
    assert [op.operation for op in adapter.sent] == ["ui.move", "ui.click"]
    first, second = (f"{checkpoint.action_id}/{index}" for index in (1, 2))
    assert rt.transitions == ((first, "claimed"), (first, "sent"), (first, "verified"),
                              (second, "claimed"), (second, "sent"), (second, "unknown"))


def test_queued_observation_invalidates_ready_executor_result(run):
    rt, adapter = run(tool_call())
    setup(rt, tool_goal(), "ui.move_click_type")
    rt.tick().result(2)
    post(rt, "observe", adapter.change())
    assert "stale:executor" in rt.log and not adapter.sent


def test_executor_during_receipt_wait_has_only_passive_options(run):
    def backend(request, timeout):
        assert request.context["inflight_action"]
        assert not any(option["decision"] in {"ACT", "CALL"} for option in request.context["options"])
        return '{"decision":"WAIT","option_id":"wait"}'

    rt, adapter = run(backend=backend)
    setup(rt, goal("finish"), "finish")
    rt.tick(deterministic=True)
    rt.tick().result(2)
    rt.pump()
    assert rt.last_decision == "WAIT" and len(adapter.sent) == 1
    finish(rt, adapter)
    assert rt.status == "DONE"


def test_local_qwen_request_uses_both_schemas_without_desktop_or_network(monkeypatch):
    from jsonschema import validate
    import local_llama

    from smoke_adaptive_dual_role import fake, smoke

    calls = []

    def request(path, body, timeout):
        assert path == "/v1/chat/completions" and body["model"] == local_llama.ALIAS
        schema = body["response_format"]["json_schema"]
        context = json.loads(body["messages"][1]["content"])
        assert "adaptive fixture" not in body["messages"][1]["content"]
        calls.append(schema["name"])
        content = fake(SimpleNamespace(role=schema["name"], context=context), timeout)
        validate(json.loads(content), schema["schema"])
        return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

    monkeypatch.setattr(local_llama, "request", request)
    with InferenceBroker() as broker:
        report = {}
        smoke(broker, report)
    assert calls == ["planner", "executor"]
    assert report["verified"] == 3
