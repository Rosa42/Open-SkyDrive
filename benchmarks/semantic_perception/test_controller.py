from types import SimpleNamespace
import pytest
from unittest.mock import patch

if __package__:
    from .agent import Controller, continuing_visual, spoken_match
    from .interaction import independent_pointer, parse_hold
    from . import temporal_query as temporal
else:
    from agent import Controller, continuing_visual, spoken_match
    from interaction import independent_pointer, parse_hold
    import temporal_query as temporal


def controller():
    c = Controller("Operate the display.", None, None, SimpleNamespace(revision=1, ready=True, sentences=[]))
    c.latest = dict(ms=100, seq=4)
    return c


@pytest.mark.parametrize("field", ["epoch", "version", "revision", "speech_revision"])
def test_delayed_association_decision_cannot_authorize_identical_relearned_words(field):
    c = controller()
    c.decision_count = 0
    item = dict(
        source="association", key="place", value="library", box=[1, 2, 25, 20], point=[13, 11],
        epoch=1, version=1, revision=1, speech_revision=1,
    )
    c.associations = SimpleNamespace(plan=dict(answer="Use current pairings."), observe=lambda *args: dict(item))
    c.decider = SimpleNamespace(
        choose=lambda *args: SimpleNamespace(choice="select", needs_review=False, confidence=0.8, route="test", latency_ms=1)
    )
    state = dict(epoch=1, expires_ms=float("inf"))
    try:
        assert c._association(None, state) is None
        c.jobs["association"][0].result()
        item[field] += 1
        state["epoch"] = item["epoch"]
        c.speech.revision = item["speech_revision"]
        assert c._association(None, state) is None and not c.proposed
        c.jobs["association"][0].result()
        assert c._association(None, state)["evidence_record"] == item
        assert c.proposed["grant"]["decision_id"] == 2
    finally:
        c.close()


def test_denial_cannot_be_a_receipt():
    c = controller()
    before = list(c.history)
    for proposal in [dict(signature=("click",)), dict(utterance=4), dict(cue=("x", 4), cycle=object())]:
        c.proposed = proposal
        c.receipt(dict(op="follow", target=3), sent=False)
        assert c.proposed is None and c.pending is None and c.follow is None
        assert not c.repeats and not c.issued and not c.answered and not c.cycles
        assert list(c.history) == before
    c.proposed = dict(utterance=4)
    c.receipt(dict(op="click", target=3), sent=True)
    assert c.answered == {4} and c.pending[-1] == 3
    c.close()


def test_unacknowledged_cannot_dispatch_again():
    c = controller()
    c.proposed = dict(signature=("click",))
    with pytest.raises(RuntimeError, match="receipt"):
        c.tick(None, 101, [])
    c.close()


def test_keyboard_cannot_starve_unrelated_pointer():
    bindings = [dict(visible="Done")]
    assert independent_pointer("Select the marked tile then press X when Done appears.", bindings)
    assert not independent_pointer("Click Start once. Press X or click Done.", bindings)


def test_non_command_partial_does_not_initiate_speech_action():
    binding = dict(heard="Ari close", exclusions=["do not close", "“close”"])
    voice = SimpleNamespace(ready=False, sentences=[])
    assert not continuing_visual(voice, [binding])
    voice.sentences = [SimpleNamespace(text="another listener", final=False)]
    assert continuing_visual(voice, [binding])
    for text in ("Ari", "please close", "Ari, close"):
        voice.sentences = [SimpleNamespace(text=text, final=False)]
        assert not continuing_visual(voice, [binding])
    assert spoken_match(binding, "Ari, please close the door")
    assert not spoken_match(binding, "He wrote “Ari, close”")
    assert not spoken_match(binding, "Ari, do not close")


def test_speculation_can_only_reuse_an_identical_confirmed_menu():
    c = controller()
    c.bindings = [dict(visible="", key="n", heard="Rae, open", meaning="open", exclusions=["do not open"])]
    decision = SimpleNamespace(route="mock", confidence=1.0, choice="0", needs_review=False, latency_ms=2)
    calls = []
    c.decider = SimpleNamespace(choose=lambda *a: calls.append(a) or decision)
    latest = SimpleNamespace(id=1, text="Rae, open", final=False, end_ms=50)
    c.speech.sentences = [latest]
    c.speech.ready = False
    frame = dict(stream="w", epoch=1, ms=100, seq=3, phase="changed", expires_ms=1e18, objects=[])
    assert c._shortcut(frame, None) is None
    c.jobs["cue"][0].result()
    assert c._shortcut(frame, None) is None
    assert c.proposed is None
    latest.final = c.speech.ready = True
    c.speech.current = latest
    latest.text = "Rae do not open"
    assert c._shortcut(frame, None) is None
    c.speech.sentences = [SimpleNamespace(id=2, text="Rae, open.", final=True, end_ms=99)]
    c.speech.current = c.speech.sentences[-1]
    assert c._shortcut(frame, None)["value"] == "n"
    assert len(calls) == 1
    c.close()


def test_gesture_requires_grounded_conjunction():
    entry = {
        "gesture": "Hold the pointer down and follow the moving row",
        "targets": ["greenhouse", "library"],
        "release": ["all clear"],
        "avoid": ["annex"],
    }
    text = entry["gesture"] + ". Choose greenhouse or library. Avoid annex. Release on all clear."
    assert parse_hold(entry, text)["targets"] == ("greenhouse", "library")
    assert not parse_hold({**entry, "targets": ["other"]}, text)
    assert not parse_hold({**entry, "gesture": "follow the moving row"}, text)
    assert not parse_hold({**entry, "avoid": ["library"]}, text)


def test_cancellation_does_not_expire_into_an_action():
    c = controller()
    state = dict(
        phase="quiet",
        ms=500,
        objects=[
            dict(id=30, text="library", status="moved", box=[5, 10, 20, 19]),
            dict(id=31, text="find library", status="tracked", box=[3, 3, 82, 8]),
        ],
    )
    c.gesture = dict(targets=("library",), release=("all clear",), avoid=())
    c.speech.sentences = [SimpleNamespace(text="all clear", end_ms=490, id=1)]
    c.speech.current = c.speech.sentences[-1]
    assert c._locate(state) is None
    state["ms"] = 10000
    assert c._locate(state) is None
    c.speech.sentences = [SimpleNamespace(text="select library", end_ms=9999, id=2)]
    c.speech.current = c.speech.sentences[-1]
    assert c._locate(state)["target"] == 30
    c.close()


def test_recall_trace_and_out_of_vocabulary():
    evidence = {}
    with patch.object(
        temporal,
        "_complete",
        side_effect=['{"quote":"the one before"}', '{"quote":"the one before","relation":"earlier","distance":1}'],
    ):
        assert temporal.resolve("Find the display", "the one before", trace=evidence) == -1
        assert evidence["interpretation"]["relation"] == "earlier"
    with patch.object(temporal, "_complete", return_value='{"quote":"something else"}'):
        assert temporal.resolve("Find the display", "the one before") is None
