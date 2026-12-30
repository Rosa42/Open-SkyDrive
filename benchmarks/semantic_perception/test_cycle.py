"""Synthetic observations and already-finished fake decisions. Never call a model."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import agent
import analogy
import action_trace


def view(seq, *, layout=None, swap=False, shifted=False, changed=False, rival=False, missing=False):
    before = [(20, 80, 170), (40, 160, 20), (170, 80, 20)]
    after = [(180, 35, 10), before[1], before[2]]
    if changed:
        after[0] = before[0]
    if rival:
        after[2] = (140, 15, 180)
    refs, controls, pairs = [], [], []
    for i, (left, right) in enumerate(zip(before, after)):
        x = 75 + 90 * i
        y = 40 if shifted else 20
        r = [x - 9, y - 9, x + 9, y + 9]
        c = [x - 20, 105, x + 20, 145]
        refs.append(dict(box=r, bgr=left, confidence=1))
        controls.append(dict(box=c, bgr=right, confidence=1))
        pairs.append(
            dict(
                box=c,
                reference_bgr=left,
                bgr=right,
                point=[x, 125],
                index=i,
                candidate_index=i,
                status="match" if left == right else "mismatch",
                stable_frames=2,
                confidence=0.9,
            )
        )
    if swap:
        refs[1], refs[2] = refs[2], refs[1]
    return dict(
        ms=seq * 90,
        reset=layout,
        status="unknown" if missing else "observed",
        reason="parallel",
        reference=dict(members=refs),
        candidate=dict(members=controls),
        comparisons=pairs,
        stable_frames=2,
    )


class Harness:
    _record = agent.Controller._record

    def __init__(self):
        self.events = []
        self.log = lambda **ev: self.events.append(ev)
        self.analogies = analogy.Analogies({"click": "Click the array to cycle and match the example"}, self.log)
        self.jobs, self.comparison_choices = {}, {}
        self.speech = SimpleNamespace(ready=True, revision=1)
        self.workers = Mock()
        self.decider = None
        self.decision_count = 0
        self.proposed = None
        self.workers.submit.side_effect = lambda *args: Future()

    def step(self, seq, *, ready=True, revision=1, source="screen", ambiguous=False, **kw):
        self.latest = dict(
            seq=seq, ms=seq * 90, stream=source, epoch=1, reset=None, phase="quiet", expires_ms=seq * 90 + 100
        )
        self.speech.ready = ready
        self.speech.revision = revision
        pairs = dict(matches=[], dropped=0, ambiguous=[{}] if ambiguous else [])
        self.proposed = None
        with patch.object(agent, "now", return_value=seq * 90 + 20):
            return agent.Controller._compare(self, None, self.latest, pairs, view(seq, **kw))

    def ready(self):
        self.jobs["comparison"][0].set_result(
            dict(
                selection="click",
                review=False,
                route="zeroshot",
                confidence=0.99,
                menu={"click": "select", "wait": "wait"},
            )
        )

    def begin(self):
        assert not self.step(1)
        assert not self.step(2)
        assert "comparison" in self.jobs


def test_continuous_current_evidence_needs_a_real_model_reply():
    h = Harness()
    h.begin()
    assert not h.step(3)
    h.ready()
    cmd = h.step(4)
    assert cmd and h.workers.submit.call_count == 1
    action_trace.Transport().propose(h, cmd)
    h.speech.revision += 1
    with pytest.raises(ValueError):
        action_trace.Transport().propose(h, cmd)


@pytest.mark.parametrize(
    "fault",
    [
        "reset",
        "active_speech",
        "empty_final",
        "partial_empty",
        "new_caption",
        "other_stream",
        "other_reference",
        "other_member",
        "missing",
        "ambiguous",
        "skipped",
    ],
)
def test_delayed_reply_does_not_resume_after_any_break(fault):
    h = Harness()
    h.begin()
    previous = h.jobs["comparison"][1]
    change = dict(
        reset={"layout": "layout"},
        active_speech={"ready": False, "revision": 2},
        empty_final={"revision": 3},
        partial_empty={"ready": False, "revision": 3},
        new_caption={"revision": 2},
        other_stream={"source": "capture"},
        other_reference={"shifted": True},
        other_member={"swap": True},
        missing={"missing": True},
        ambiguous={"ambiguous": True},
    )
    if fault != "skipped":
        assert not h.step(3, **change[fault])
    h.ready()
    revision = change.get(fault, {}).get("revision", 1) + int(fault in ("active_speech", "partial_empty"))
    assert not h.step(4, revision=revision)
    assert not h.step(5, revision=revision)
    assert h.jobs["comparison"][1][-1] > previous[-1]
    h.ready()
    assert h.step(6, revision=revision)


def test_cached_choice_cannot_return_after_reset_or_rearm_an_already_sent_color():
    h = Harness()
    h.begin()
    h.ready()
    cmd = h.step(3)
    assert cmd
    assert not h.step(4, layout="layout")
    assert not h.step(5)
    h.ready()
    assert h.step(6)
    h.analogies.receipt(h.proposed["comparison"])
    assert not h.step(7, layout="layout")
    assert not h.step(8)


def test_audit_rejects_an_old_choice_published_before_or_after_expiry():
    h = Harness()
    h.begin()
    h.ready()
    cmd = h.step(3)
    proof = action_trace.Transport().propose(h, cmd)
    grant = next(e for e in h.events if e["event"] == "comparison_choice")
    events = [
        dict(event="start"),
        grant,
        dict(event="proposed", seq=3, command=cmd, **proof),
        dict(
            event="sent",
            seq=3,
            op="click",
            dispatch_ms=290,
            **{k: proof[k] for k in ("proposal_id", "decision_id", "command_sha256")},
        ),
    ]
    assert action_trace.verify(events, require_comparison_scope=True)["sent"]
    stripped = [events[0], {k: v for k, v in grant.items() if k != "speech_revision"}, *events[2:]]
    assert action_trace.verify(stripped)["sent"]
    with pytest.raises(ValueError, match="withdrawn_comparison"):
        action_trace.verify(stripped, require_comparison_scope=True)
    for i in (1, 2, 3):
        rows = events.copy()
        rows.insert(i, dict(event="comparison_retire", seq=3, generation=cmd["generation"] + 1))
        with pytest.raises(ValueError):
            action_trace.verify(rows)
    with pytest.raises(ValueError):
        action_trace.verify([dict(event="comparison_retire", seq=0, generation=1)])
    for key in ("epoch", "revision"):
        altered = [*events[:2], dict(events[2], **{key: events[2][key] + 1}), events[3]]
        with pytest.raises(ValueError):
            action_trace.verify(altered)


def test_rejected_decision_cannot_be_retried_by_a_visual_break():
    h = Harness()
    h.begin()
    h.jobs["comparison"][0].set_result(
        dict(
            selection="wait", review=False, route="zeroshot", confidence=0.99, menu={"click": "select", "wait": "wait"}
        )
    )
    assert not h.step(3)
    assert not h.step(4, layout="layout")
    assert not h.step(5)
    assert h.workers.submit.call_count == 1
    assert not h.jobs


def feedback():
    events = []
    meter = analogy.CycleFeedback(lambda **e: events.append(e))
    meter.observe(state(2), view(2), None, 0)
    meter.receipt(dict(op="click", signature=(55, 105, 95, 145), points=[[75, 125]], generation=0))
    return meter, events


def state(n):
    return dict(stream="view", seq=n, ms=n * 90, epoch=1, reset=None, phase="quiet")


def test_only_two_observed_changes_in_an_anchored_group_describe_a_result():
    m, events = feedback()
    m.observe(state(3), view(3, changed=True), None, 0)
    assert not events
    m.observe(state(4), view(4, changed=True), None, 0)
    assert len(events) == 1 and events[0]["outcome"] == "now_matches"
    assert not any(k in events[0] for k in ("point", "action", "op", "decision", "command", "tone"))
    m.observe(state(5), view(5, changed=True), None, 0)
    assert len(events) == 1


@pytest.mark.parametrize(
    "cause",
    [
        "same",
        "reset",
        "other",
        "missing",
        "rival",
        "pulse",
        "revert",
        "stale",
        "gap",
        "epoch",
        "stream",
        "ambiguous",
        "generation",
        "changed_reference",
        "shifted",
    ],
)
def test_uncertain_feedback_is_not_a_verified_change(cause):
    m, events = feedback()
    frame = state(3)
    report = view(
        3, changed=cause != "same", missing=cause == "missing", rival=cause == "rival", shifted=cause == "shifted"
    )
    if cause == "reset":
        frame["reset"] = "interrupted"
    if cause == "other":
        report["candidate"]["members"][1]["bgr"] = (220, 22, 30)
    if cause == "pulse":
        report["reset"] = "layout"
    if cause == "stale":
        report["ms"] -= 1
    if cause == "gap":
        frame["seq"] += 1
    if cause == "epoch":
        frame["epoch"] += 1
    if cause == "stream":
        frame["stream"] = "new"
    if cause == "changed_reference":
        report["reference"]["members"][0]["bgr"] = (200, 100, 150)
    m.observe(
        frame,
        report,
        dict(ambiguous=[1], matches=[], dropped=0) if cause == "ambiguous" else None,
        int(cause == "generation"),
    )
    m.observe(state(4), view(4, changed=cause not in ("same", "revert")), None, 0)
    m.observe(state(5), view(5, missing=True), None, 0)
    assert len(events) == 1 and events[0]["outcome"] == "unverified"


def test_changed_but_unmatched_is_not_an_instruction_to_click_again():
    m, events = feedback()
    for i in (3, 4):
        report = view(i)
        report["candidate"]["members"][0]["bgr"] = report["comparisons"][0]["bgr"] = (80, 192, 100)
        m.observe(state(i), report, None, 0)
    assert len(events) == 1 and events[0]["outcome"] == "still_differs"
