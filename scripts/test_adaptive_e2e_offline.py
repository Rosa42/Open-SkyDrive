"""Offline deterministic end-to-end task: search, organize, archive, reread."""

import json

import pytest

from adaptive.broker import InferenceBroker
from adaptive.contracts import ActionReceipt, Event as RuntimeEvent, GoalSpec, Guidance
from adaptive.offline_scenario import (
    CAPABILITY_ORDER,
    DEFAULT_NOTES,
    DEFAULT_QUERY,
    DEFAULT_RESULT_URL,
    DEFAULT_TITLE,
    SCENARIO_TARGET,
    ScenarioAdapter,
    SearchPage,
)
from adaptive.runtime import Runtime

GOAL_TEXT = (
    "打开记事本写三条垃圾分类要点，用离线受控检索页搜索并摘录首条结果，"
    "回填来源后另存 TXT 并重新读盘核对。"
)


@pytest.fixture
def page():
    fixture = SearchPage()
    yield fixture
    fixture.close()


def scripted(request, timeout):
    if request.role == "planner":
        return json.dumps({
            "kind": "REPLACE_SUFFIX",
            "anchor": "$end",
            "steps": [
                {"capability_id": name, "verifier_id": "readback"}
                for name in CAPABILITY_ORDER
            ],
        })
    options = {(item["decision"], item["id"]) for item in request.context["options"]}
    if ("ACT", "act") in options:
        return json.dumps({"decision": "ACT", "option_id": "act"})
    if ("ASK_USER", "ask_user") in options:
        return json.dumps({"decision": "ASK_USER", "option_id": "ask_user"})
    raise RuntimeError("no scripted executor decision for legal options")


def setup_runtime(broker, page, target_path):
    adapter = ScenarioAdapter(search_base_url=page.base_url, target_path=target_path)
    runtime = Runtime(broker, adapter)
    goal = GoalSpec(
        target=SCENARIO_TARGET,
        outcome="archived",
        intent=GOAL_TEXT,
        allowed=CAPABILITY_ORDER,
    )
    runtime.post(RuntimeEvent("goal", goal))
    runtime.pump()
    planner = runtime.request_plan()
    assert planner is not None
    planner.result(2)
    runtime.pump()
    assert runtime.suggestion is not None
    runtime.post(RuntimeEvent("accept", None, runtime.version))
    runtime.pump()
    assert [item.step.capability_id for item in runtime.plan.checkpoints] == list(CAPABILITY_ORDER)
    return runtime, adapter, goal


def advance(runtime, adapter, capability):
    runtime.tick().result(2)
    runtime.pump()
    assert runtime.inflight_id is not None
    assert adapter.sent[-1].operation == capability
    action_id = runtime.inflight_id
    receipt = adapter.complete(action_id)
    runtime.post(RuntimeEvent("receipt", receipt))
    runtime.pump()
    assert runtime.ledger[action_id] == "verified"
    runtime.post(RuntimeEvent("observe", adapter.observe()))
    runtime.pump()


def test_offline_e2e_search_organize_archive_complete(page, tmp_path):
    target = tmp_path / "垃圾分类.txt"
    with InferenceBroker(scripted) as broker:
        runtime, adapter, _ = setup_runtime(broker, page, target)
        for capability in CAPABILITY_ORDER:
            advance(runtime, adapter, capability)

        expected = f"{DEFAULT_NOTES}\n\n来源：{DEFAULT_TITLE} {DEFAULT_RESULT_URL}"
        assert runtime.status == "DONE"
        assert [item.operation for item in adapter.sent] == list(CAPABILITY_ORDER)
        assert list(runtime.ledger.values()) == ["verified"] * len(CAPABILITY_ORDER)
        assert adapter.browser_observed == (DEFAULT_TITLE, DEFAULT_RESULT_URL)
        assert adapter.notepad_content == expected
        assert adapter.reopened_content == expected
        assert target.read_text(encoding="utf-8") == expected
        assert adapter.file_writes == 1
        assert adapter.front == "viewer"
        assert page.base_url.startswith("http://127.0.0.1:")
        assert page.requests
        assert all(path == "/search" and query == DEFAULT_QUERY for path, query in page.requests)


def test_offline_e2e_existing_target_asks_without_overwrite(page, tmp_path):
    target = tmp_path / "垃圾分类.txt"
    sentinel = "已有文件，禁止覆盖"
    target.write_text(sentinel, encoding="utf-8")
    with InferenceBroker(scripted) as broker:
        runtime, adapter, _ = setup_runtime(broker, page, target)
        for capability in CAPABILITY_ORDER[:5]:
            advance(runtime, adapter, capability)
        assert runtime.status == "READY"

        runtime.tick().result(2)
        runtime.pump()
        assert runtime.status == "CLARIFY" and runtime.last_decision == "ASK_USER"
        assert runtime.inflight_id is None
        assert [item.operation for item in adapter.sent] == list(CAPABILITY_ORDER[:5])
        assert len(runtime.history) == 5
        assert all(value == "verified" for value in runtime.ledger.values())
        assert [item.step.capability_id for item in runtime.plan.checkpoints][5:] == [
            "save_text", "reopen_verify",
        ]
        assert target.read_text(encoding="utf-8") == sentinel
        assert adapter.file_writes == 0 and not adapter.saved and not adapter.reopened


def test_offline_e2e_unknown_save_does_not_retry_or_reopen(page, tmp_path):
    target = tmp_path / "垃圾分类.txt"
    with InferenceBroker(scripted) as broker:
        runtime, adapter, _ = setup_runtime(broker, page, target)
        for capability in CAPABILITY_ORDER[:5]:
            advance(runtime, adapter, capability)

        runtime.tick().result(2)
        runtime.pump()
        assert runtime.inflight_id is not None
        assert adapter.sent[-1].operation == "save_text"
        save_action = runtime.inflight_id
        assert adapter.dialog_open

        receipt = adapter.complete(save_action, status="unknown", apply=True)
        runtime.post(RuntimeEvent("receipt", receipt))
        runtime.pump()
        expected = f"{DEFAULT_NOTES}\n\n来源：{DEFAULT_TITLE} {DEFAULT_RESULT_URL}"
        assert runtime.status == "UNKNOWN"
        assert runtime.ledger[save_action] == "unknown"
        assert len(runtime.history) == 5 and runtime.inflight_id is None
        assert target.read_text(encoding="utf-8") == expected
        assert adapter.file_writes == 1 and not adapter.reopened
        assert adapter.reopened_content is None

        duplicate = ActionReceipt(action_id=save_action, status="ack")
        guidance = Guidance.model_validate({
            "kind": "REPLACE_SUFFIX",
            "anchor": "$end",
            "steps": ({"capability_id": "reopen_verify", "verifier_id": "readback"},),
        })
        runtime.post(RuntimeEvent("receipt", duplicate))
        runtime.post(RuntimeEvent("guide", guidance, runtime.version))
        runtime.post(RuntimeEvent("stop"))
        runtime.pump()
        assert runtime.status == "STOPPED"
        assert runtime.tick() is None and runtime.tick(deterministic=True) is None
        assert [item.operation for item in adapter.sent] == list(CAPABILITY_ORDER[:6])
        assert adapter.file_writes == 1
        assert target.read_text(encoding="utf-8") == expected
        assert not adapter.reopened and adapter.reopened_content is None
        assert runtime.ledger[save_action] == "unknown" and len(runtime.history) == 5
