from types import SimpleNamespace
from concurrent.futures import Future

if __package__:
    from . import agent
else:
    import agent


def test_new_epoch_clears_both_cached_and_inflight_visual_choices():
    job = Future()
    pair = "R", "Lift"
    binding = SimpleNamespace(legend={}, observe=lambda *_: [])
    controller = SimpleNamespace(
        signal_actions=binding,
        event_choices={pair: {}},
        jobs={"event": (job, pair)},
        speech=SimpleNamespace(ready=False),
    )
    assert not agent.Controller._event(controller, None, dict(reset="time_gap", expires_ms=1))
    assert not controller.event_choices
    assert "event" not in controller.jobs
