"""Synthetic repeated visual events. No live input or inference."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import pytest
from freefall.perception import records

if __package__:
    from . import association_actions as actions
else:
    import association_actions as actions


def test_association_gates_are_content_free_and_only_log_transitions():
    events = []
    observer = actions.Associations({"match": ""}, lambda **event: events.append(event))
    observer.memory.current = {"name one": "value one", "name two": "value one"}
    speech = SimpleNamespace(ready=True, sentences=(), revision=12)
    option = dict(
        id=17,
        text="Value One",
        stable=False,
        point=[160, 40],
        box=[150, 25, 170, 55],
        sources=[dict(seq=1), dict(seq=2)],
    )
    layout = dict(
        kind="options",
        complete=True,
        stable=False,
        ambiguous=False,
        query="Name One",
        query_field=dict(stable=True, sources=[]),
        reason="observed",
        options=[option],
    )
    track = dict(id=17, text="Value One", status="moved")

    def observe(n):
        state = dict(seq=n, ms=100 * n, epoch=7, objects=[track, dict(text=layout["query"])])
        with patch.object(records, "analyze_records", return_value=layout):
            return observer.observe(None, state, speech, None)

    assert not observe(3) and not observe(4)
    track["status"] = "tracked"
    layout["stable"] = option["stable"] = True
    speech.ready = False
    assert not observe(5) and not observe(6)
    speech.ready = True
    first = observe(7)
    assert first and first == observe(8)
    assert actions.scope(first)[5:] == (7, observer.memory.version, observer.memory.revision, 12)
    layout["query"] = "Name Two"
    second = observe(9)
    assert second and second["key"] == "name two" and second["value"] == "value one"
    observer.receipt(second)
    assert not observe(10) and not observe(11)
    layout.update(complete=False, query="Name One")
    assert not observe(12) and not observe(13)
    assert [(e["seq"], e["reason"]) for e in events] == [
        (3, "option_moved"),
        (5, "await_speech"),
        (7, "offered"),
        (9, "offered"),
        (10, "already_answered"),
        (12, "incomplete_options"),
    ]
    assert events[0]["unstable"] == 1 and events[0]["multiple_publications"] == 1
    for e in events:
        assert e["event"] == "association_gate"
        assert set(e) == {"event", "seq", "reason", "unstable", "multiple_publications"}
        assert not any(s in json.dumps(e).lower() for s in ("name one", "name two", "value one"))


def test_association_key_changes_when_identical_words_return_after_an_amendment():
    offer = dict(
        source="association",
        key="inbox",
        value="notes",
        criterion=None,
        observed_value=None,
        epoch=7,
        version=10,
        revision=0,
        speech_revision=5,
    )
    original = actions.scope(offer)
    for field in ("epoch", "version", "revision", "speech_revision"):
        assert original != actions.scope(dict(offer, **{field: offer[field] + 1}))
    assert actions.scope(dict(source="symbol")) == ("symbol", None, None, None, None)


def test_gap_and_inconclusive_amendment_publish_post_change_versions():
    events = []
    observer = actions.Associations({}, lambda **event: events.append(event))
    facts = observer.memory
    assert facts.learn([dict(key="R", value="next"), dict(key="S", value="previous")], 100)
    state = dict(seq=6, epoch=3, ms=600, objects=[])
    job = Mock()
    job.done.return_value = True
    job.result.return_value = None
    observer.pending = job, facts.version, SimpleNamespace(id=4, text="unclear", final=True), ("r",)
    observer._speech(state, SimpleNamespace(sentences=()), None)
    assert events[0]["event"] == "relation_update" and not events[0]["applied"]
    assert (events[0]["version"], events[0]["revision"]) == (facts.version, facts.revision) == (1, 1)
    observer.stage = "match"
    observer.interrupt(dict(state, seq=7), dict(utterance_id=5, t0_ms=450, end_ms=600))
    assert events[1]["event"] == "relation_gap"
    assert (events[1]["version"], events[1]["revision"]) == (facts.version, facts.revision) == (2, 2)
    assert [(e["epoch"], e["seq"]) for e in events] == [(3, 6), (3, 7)]


def surface(ref="a", *, offset=0, hide=False):
    """Two peers and one isolated mark, with user-independent geometry."""
    image = np.full((350, 545, 3), 43, np.uint8)
    regions = []

    def panel(kind, x, y, n):
        regions.append(dict(box=[x, y, x + n, y + n]))
        if kind is None:
            return
        block = image[y : y + n, x : x + n]
        block[:] = (175, 162, 142)
        points = np.array([(2, 4), (6, 4), (6, 2), (10, 6), (6, 10), (6, 8), (2, 8)])
        if kind == "b":
            points[:, 0] = 12 - points[:, 0]
        cv.fillPoly(block, [np.rint((points + 1) * n / 14).astype(np.int32)], (40, 15, 77), lineType=cv.LINE_AA)

    panel(ref, 30, 115, 148)
    panel("a", 320 + offset, 19, 104)
    panel("b", 320 + offset, 218, 104)
    if hide:
        image[:] = 0
    return image, regions


class Replay:
    def __init__(self):
        self.controller = actions.Associations(dict(match="Find the matching control"), lambda **_: None)
        self.seq = 0
        self.speech = SimpleNamespace(sentences=[], ready=True)

    def step(self, mark="a", *, offset=0, hide=False, missing=False, **kwargs):
        self.seq += 1
        image, regions = surface(mark, offset=offset, hide=hide)
        if missing:
            regions.pop(0)
        packet = dict(
            seq=self.seq,
            ms=self.seq * 80,
            stream="sample",
            epoch=1,
            phase="quiet",
            regions=regions,
            objects=[dict(text="Please match")],
        )
        packet.update(kwargs)
        return self.controller.observe(image, packet, self.speech, None)

    def first(self):
        offer = self.step()
        assert offer and offer["source"] == "symbol"
        self.controller.receipt(offer)
        return offer


def test_second_occurrence_requires_real_departure_and_recovery():
    replay = Replay()
    first = replay.first()
    assert not replay.step()
    assert not replay.step(None)
    assert not replay.step(None)
    assert not replay.step()
    again = replay.step()
    assert again["box"] == first["box"]
    assert again["transition"]["departure_seq"] == 3
    assert again["transition"]["return_seq"] == 5
    json.dumps(again, allow_nan=False)
    model = Mock()
    model.choose.return_value = SimpleNamespace(
        choice="wait", needs_review=True, confidence=0.9, route="mock", latency_ms=1
    )
    assert actions.choose(model, "Match", again)["selection"] == "wait"
    # A choice still awaiting authorization did not consume this appearance.
    retry = replay.step()
    assert retry and retry["transition"] == again["transition"]
    replay.controller.receipt(retry)
    assert not replay.step() and not replay.step()


def test_new_reference_can_change_the_matching_control():
    replay = Replay()
    first = replay.first()
    other = replay.step("b")
    assert other and other["box"] != first["box"]
    replay.controller.receipt(other)
    assert not replay.step("b")


@pytest.mark.parametrize(
    "fault",
    [
        "lost_detection",
        "same_mark",
        "short_gap",
        "screen_loss",
        "changed_target",
        "missing_frame",
        "reset",
        "epoch",
        "clock",
        "reordered",
        "flicker",
        "lost_return",
        "baseline",
        "moved_buttons",
        "expired",
        "stream",
        "orphan",
    ],
)
def test_uncertain_transition_never_rearms_a_consumed_source(fault):
    r = Replay()
    r.first()
    if fault == "lost_detection":
        for _ in range(3):
            assert not r.step(missing=True)
    elif fault == "same_mark":
        assert not r.step() and not r.step()
    elif fault == "short_gap":
        assert not r.step(None)
    elif fault == "screen_loss":
        assert not r.step(None, hide=True) and not r.step(None, hide=True)
    elif fault == "changed_target":
        assert not r.step(None, offset=60) and not r.step(None, offset=60)
    elif fault == "orphan":
        assert not r.step(None, regions=[]) and not r.step(None, regions=[])
    elif fault == "moved_buttons":
        assert not r.step(offset=65)
    elif fault == "flicker":
        for _ in range(3):
            assert not r.step(None) and not r.step()
    elif fault == "lost_return":
        assert not r.step(None) and not r.step(None)
        assert not r.step()
        assert not r.step(None) and not r.step(None)
    else:
        assert not r.step(None)
        invalid = dict(
            missing_frame=dict(seq=6),
            reset=dict(reset="interrupt"),
            epoch=dict(epoch=3),
            expired=dict(expires_ms=10),
            stream=dict(stream="another"),
            clock=dict(ms=1000),
            reordered=dict(seq=1),
            baseline=dict(phase="baseline"),
        )
        assert not r.step(None, **invalid[fault])
    assert not r.step() and not r.step() and not r.step()
