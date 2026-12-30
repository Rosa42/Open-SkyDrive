"""Repeating the same unaccepted speech on a fresh image adds no evidence."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from .test_edit_return import editor, steps
else:
    from test_edit_return import editor, steps


def rejected():
    c, speech, tick, follow = editor("Back to you, keep my work. Showa compass")
    assert not tick(9, stale=True) and not tick(10)
    offer = tick(11)
    decider = SimpleNamespace(choose=lambda *_: pytest.fail("no positive speech evidence"))
    with patch.object(follow, "supported", return_value=False) as read:
        assert steps.decide(decider, offer, c.returned) == dict(review=True, reason="unresolved_speech")
        read.assert_called_once_with(offer["language_check"])
    return c, speech, tick


def test_same_refused_request_must_not_create_more_decision_jobs():
    controller, speech, tick = rejected()
    assert not any(tick(seq) for seq in range(12, 60))
    assert not controller.sent and controller.pending is None
    assert speech.current == controller.returned.sentence


@pytest.mark.parametrize("interrupt", [False, True])
def test_new_final_or_takeover_still_processed_after_refusal(interrupt):
    controller, speech, tick = rejected()
    new = SimpleNamespace(id=10, final=True, text="Hands off" if interrupt else "Use linen", onset_ms=1100, end_ms=1190)
    speech.current = speech.latest_final = new
    speech.sentences.append(new)
    assert not tick(12)
    assert controller.returned is None
    assert controller.paused is interrupt
    assert controller.checked_voice == (new.id, new.text)
    assert not controller.sent and controller.pending is None


def test_stale_job_and_pro_wait_do_not_terminate_fresh_visual_decisions():
    controller, _, tick, follow = editor("Back to you, keep my work. Showa compass")
    assert not tick(9, stale=True) and not tick(10)
    first = tick(11)
    wait = SimpleNamespace(choice="wait", needs_review=True, confidence=0.97, route="mock", latency_ms=0)
    decider = SimpleNamespace(choose=lambda *_: wait)
    with (
        patch.object(follow, "supported", return_value=True) as read,
        patch.object(decider, "choose", wraps=decider.choose) as choose,
    ):
        assert steps.decide(decider, dict(first, uid=0), controller.returned)["review"]
        read.assert_not_called()
        assert steps.decide(decider, first, controller.returned)["selection"] == "wait"
        assert not tick(12, incomplete=True)
        assert not tick(13)
        assert not tick(14)
        second = tick(15)
        assert second["revision"] != first["revision"]
        assert steps.decide(decider, second, controller.returned)["selection"] == "wait"
        assert choose.call_count == 2
        read.assert_called_once()
