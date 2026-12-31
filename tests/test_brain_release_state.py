"""A successful plan cannot acknowledge a failed input release."""

import asyncio
from unittest.mock import Mock

import pytest

from freefall.act.events import HeldState
from freefall.decide.fake import FakeDecider

from test_brain import make


def scenario(*, fail=True, confidence=0.99):
    brain, _, backend, _ = make(
        'done "completed"\n',
        decider=FakeDecider({"step_done": confidence}),
        dry_run=False,
        verify_done=True,
        max_turns=1,
    )
    brain.executor.live = brain.gate.live = True
    brain.executor.held = HeldState(["shift"])
    brain._log = Mock()
    if fail:
        backend.post = Mock(side_effect=OSError("sensitive backend message"))
    return brain, backend


@pytest.mark.parametrize("already_attempted", [False, True])
def test_unknown_release_invalidates_completion_and_never_replays(already_attempted):
    brain, backend = scenario()
    if already_attempted:
        brain.executor.release_all()
    result = asyncio.run(brain.run("test"))
    assert backend.post.call_count == 1
    assert result.status == "stopped" and result.summary != "completed"
    assert result.error == "input release unconfirmed"
    assert result.verified_p is None
    brain._log.assert_any_call("release_unknown", count=1)
    assert brain._log.call_args.kwargs["status"] == "stopped"
    assert "sensitive backend message" not in repr(brain._log.call_args_list)


def test_successful_cleanup_retains_verdict():
    brain, backend = scenario(fail=False)
    result = asyncio.run(brain.run("test"))
    assert result.status == "done" and result.verified_p == 0.99
    assert [e.kind for e in backend.posted] == ["key_up"]


def test_prior_verification_error_survives_failed_cleanup():
    brain, _ = scenario(confidence=0.05)
    result = asyncio.run(brain.run("test"))
    assert result.status == "stopped" and result.verified_p is None
    assert result.error and result.error != "input release unconfirmed"
    assert result.summary == "input release unconfirmed"


def test_cleanup_does_not_replace_original_exception():
    brain, backend = scenario()

    def cancel():
        raise RuntimeError("original failure")

    with pytest.raises(RuntimeError, match="original failure"):
        asyncio.run(brain.run("test", under_lock=cancel))
    assert backend.post.call_count == 1
    assert brain.executor.release_unknown


def test_failed_cleanup_cancellation_does_not_replace_original_exception():
    brain, backend = scenario()
    backend.post.side_effect = asyncio.CancelledError()

    def cancel():
        raise RuntimeError("original failure")

    with pytest.raises(RuntimeError, match="original failure"):
        asyncio.run(brain.run("test", under_lock=cancel))
    assert backend.post.call_count == 1
    assert brain.executor.release_unknown
