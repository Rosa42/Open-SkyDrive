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


class Tables:
    """Two presentations in one session. All labels are synthetic."""

    def __init__(self):
        self.events = []
        self.a = actions.Associations(dict(match=""), lambda **row: self.events.append(row))
        self.speech = SimpleNamespace(sentences=(), ready=True, revision=2)
        self.workers = Mock()
        self.n = 0
        self.show()
        self.show()
        self.first = self.show(kind="options")
        assert self.first and self.a.memory.original
        self.version = self.a.memory.version

    def show(self, kind="records", *, complete=True, stable=True, ambiguous=False, header="Study these examples",
             sample=None, stream="input", value="linen", reset=False, query=None, stale=False):
        self.n += 1
        n = self.n
        source = dict(seq=n, stream=stream, epoch=1, ms=100*n, expires_ms=100*n+50)
        objects = []
        sample = n - 1 if sample is None else sample
        stamp = dict(seq=sample, ms=100*sample - (2000 if stale else 0))

        def line(text, box):
            i = len(objects) + 1
            objects.append(dict(text=text, id=i, box=box, status="observed", since=0, evidence={"text": stamp}))
            return dict(text=text, stable=stable, ambiguous=False, sources=[dict(id=i, **stamp)], box=box)

        rows = []
        if kind == "records":
            if header:
                line(header, [45, 20, 180, 40])
            for i, (name, val) in enumerate([("alpha",value),("beta","cotton")]):
                y = 80 + i*92
                fields = [line(name, [25,y,80,y+20]), line(val, [124,y,184,y+20])]
                rows.append(dict(key=name, value=val, fields=fields, stable=stable, box=[10,y-10,220,y+50]))
        else:
            line("alpha", [25,20,110,45])
            line("linen", [65,60,166,100])
        options = []
        if kind == "options":
            query = "alpha"
            options = [dict(id=20, text="linen", stable=True, point=[110,80], box=[65,60,166,100])]
        layout = dict(kind=kind, complete=complete, ambiguous=ambiguous, stable=stable, records=rows,
                      source=source, axis="horizontal", reason="observed" if complete else "partial",
                      query=query, options=options)
        packet = dict(**source, objects=objects, reset=reset, phase="quiet")
        with patch.object(records,"analyze_records",return_value=layout):
            return self.a.observe(None,packet,self.speech,self.workers)


def test_partial_table_retires_facts_but_does_not_learn_and_rejects_a_late_receipt():
    t = Tables()
    t.show(complete=False)
    assert t.a.memory.original
    t.show(complete=False, sample=3)
    assert t.a.memory.original
    t.show(complete=False)
    assert not t.a.memory.original and t.a.memory.version == t.version + 1
    assert not t.show(kind="options")
    t.a.receipt(t.first)
    assert not t.a.memory.answered
    assert len([r for r in t.events if r["event"] == "relation_retire"]) == 1
    assert len([r for r in t.events if r["event"] == "learn"]) == 1


@pytest.mark.parametrize("fault", [
    {"stable":False}, {"ambiguous":True}, {"kind":"unknown"}, {"kind":"options"},
    {"header":"Select a row"}, {"header":""}, {"query":"alpha"}, {"stale":True},
])
def test_partial_without_an_independent_study_context_does_not_destroy_a_valid_table(fault):
    t = Tables()
    for _ in range(2):
        t.show(complete=False, **fault)
    assert t.show(kind="options") == t.first
    assert t.a.memory.version == t.version


def test_single_partial_flash_does_not_retire_and_cannot_combine_across_other_views():
    t = Tables()
    for kind in ["options", "unknown"]:
        t.show(complete=False)
        t.show(kind=kind)
        t.show(complete=False)
        assert t.show(kind="options") == t.first
    t.show(complete=False)
    t.show(complete=False, value="leather")
    assert t.show(kind="options") == t.first


def test_late_speech_from_an_earlier_table_cannot_mutate_a_relearned_table():
    t = Tables()
    old_sentence = SimpleNamespace(id=44, text="alpha now denim", onset_ms=320, end_ms=350, final=True)
    t.speech.sentences = (old_sentence,)
    late = Mock()
    late.done.return_value = False
    late.result.return_value = dict(operation="assign", subjects=["alpha"],value="denim")
    t.a.pending = late, t.version, old_sentence, ("alpha",)
    t.show(complete=False)
    late.done.return_value = True
    t.show(complete=False)
    assert t.a.pending is None and not t.a.memory.current
    late.result.assert_not_called()
    t.show()
    assert not t.a.memory.current
    t.show()
    assert t.a.memory.current["alpha"] == "linen"
    assert not any(r["event"] == "relation_update" for r in t.events)
    t.workers.submit.assert_not_called()
    t.a.receipt(t.first)
    after = t.show(kind="options")
    assert after and actions.scope(after) != actions.scope(t.first)
    assert after["version"] > t.version and after["revision"] == 0


def test_one_complete_new_reading_freezes_queries_until_two_consecutive_readings():
    t = Tables()
    t.show()
    assert not t.a.memory.current
    assert not t.show(kind="options")
    t.show()
    t.show(stable=False)
    t.show()
    assert not t.show(kind="options")
    t.show()
    t.show()
    current = t.show(kind="options")
    assert current and current["version"] > t.version
    assert len([r for r in t.events if r["event"] == "learn"]) == 2


def test_complete_records_from_a_different_panel_cannot_replace_the_learned_context():
    t = Tables()
    for _ in range(2):
        t.show(header="Choose one", value="wool")
    assert not t.show(kind="options")
    assert len([r for r in t.events if r["event"] == "learn"]) == 1
    for _ in range(2):
        t.show()
    assert t.show(kind="options")["version"] > t.version


def test_changed_table_without_a_transitional_options_view_does_not_leave_prior_answers_live():
    t = Tables()
    t.show()
    t.show()
    assert t.a.learning and t.a.memory.current
    t.show(value="wool")
    assert not t.show(kind="options")
    t.show(value="wool")
    t.show(value="wool")
    assert t.a.memory.current["alpha"] == "wool"


def test_partial_reacquisition_does_not_use_a_different_screen_as_its_second_vote():
    t = Tables()
    t.show(complete=False)
    t.show(complete=False, stream="other")
    assert not t.a.memory.current and t.a.last_observation is None
    t.show(stream="other")
    assert not t.a.memory.current
    t.show(stream="other")
    assert t.a.memory.current["alpha"] == "linen"


def test_reset_cancels_unfinished_work_instead_of_reporting_an_update_on_the_next_table():
    t = Tables()
    job = Mock()
    t.a.pending = job, t.version, SimpleNamespace(id=41, final=True), ("alpha",)
    t.show(reset=True)
    assert t.a.pending is None and not t.a.memory.current
    t.show()
    t.show()
    job.result.assert_not_called()
    assert not any(r["event"] == "relation_update" for r in t.events)
