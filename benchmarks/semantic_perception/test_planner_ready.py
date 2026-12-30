"""Probe the actual local completion path before tasks, without sending a task prompt."""
import json
import pytest

import run_local
import local_planner


def test_ready_is_constant_local_and_cannot_plan(monkeypatch):
    calls = []

    def reply(request, timeout):
        calls.append((request, timeout))
        return json.dumps({"answer": "ok"})

    monkeypatch.setattr(local_planner, "_complete", reply)
    run_local.check_planner()
    (request, timeout), = calls
    assert request.role == "executor"
    assert request.context == {"input": "ok"} and timeout == 80
    assert request.schema["properties"]["answer"]["enum"] == ["ok"]
    assert request.schema["additionalProperties"] is False


@pytest.mark.parametrize("failure", ["wrong", "uncertain", "timeout"])
def test_no_retry_no_unpoison(monkeypatch, failure):
    calls = []

    def reply(*a):
        calls.append(True)
        if failure == "wrong":
            return '{"answer":"ok","actions":[]}'
        if failure == "uncertain":
            raise RuntimeError("previous local inference transport failed")
        raise TimeoutError

    monkeypatch.setattr(local_planner, "_complete", reply)
    with pytest.raises({"wrong": ValueError, "uncertain": RuntimeError, "timeout": TimeoutError}[failure]):
        run_local.check_planner()
    assert len(calls) == 1
