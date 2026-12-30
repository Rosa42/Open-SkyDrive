"""A readback can overlap a decision but cannot replace the final live check."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import agent
else:
    import agent


@pytest.mark.parametrize("fault", ["none", "revision", "voice", "epoch", "text", "control", "position", "wait", "review"])
def test_early_confirmation_never_dispatches_until_revalidated(fault):
    voice = SimpleNamespace(ready=True, revision=4)
    controller = agent.Controller("", None, None, voice)
    controller.workers.shutdown()

    def submit(fn, *args):
        job = Future()
        job.set_result(fn(*args))
        return job

    controller.workers = SimpleNamespace(submit=submit)
    item = dict(
        action="confirm", label="Apply", request="Put heading at the top", option="Align heading",
        uid=3, revision=7, target=44, box=[12, 20, 52, 48], binding=dict(id=21, caption="Nova"),
    )
    current = dict(item, binding=dict(item["binding"]))
    edits = controller.edits = SimpleNamespace(early_confirmation=item, observe=lambda *a: None)
    state = dict(epoch=5, expires_ms=1e15)
    response = dict(selection="wait" if fault == "wait" else "click", review=fault == "review")
    with patch.object(agent.edit_steps, "decide", side_effect=lambda *a: dict(response)) as model:
        assert not controller._edit(None, state) and model.call_count == 1
        assert not controller._edit(None, state) and controller.proposed is None
        edits.early_confirmation = None
        edits.observe = lambda *a: current
        if fault == "revision":
            current["revision"] += 1
        if fault == "voice":
            voice.revision += 1
        if fault == "epoch":
            state["epoch"] += 1
        if fault == "text":
            current["binding"]["caption"] = "North"
        if fault == "control":
            current["target"] += 1
        if fault == "position":
            current["box"] = [32, 20, 72, 48]
        action = controller._edit(None, state)
        if fault == "none":
            assert action["points"] == [(32, 34)] and model.call_count == 1
        else:
            assert not action and controller.proposed is None
