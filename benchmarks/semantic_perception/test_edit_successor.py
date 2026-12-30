"""A dispatch receipt carries no authority over the following instruction."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import edit_steps as steps
    from .speech_context import SpeechContext
else:
    import edit_steps as steps
    from speech_context import SpeechContext


class Surface:
    def __init__(self):
        self.request = self.message = "Make the layout wide"
        self.panel = [140, 10, 360, 125]
        self.caption = "Apply"
        self.selected = True
        self.log = []
        self.voice = SpeechContext()
        self.say(1, self.request, 15)
        plan = steps.extract("Click Apply after each update. Click Close at the end.")
        self.edits = steps.Edits(plan, lambda **kw: self.log.append(kw))

    def say(self, uid, text, ms):
        self.voice.update([dict(kind="final", utterance_id=uid, text=text, revision=1, end_ms=ms)])

    def tick(self, n, fault=""):
        seq = 3 if fault == "same" else n - 1
        ms = seq * 100
        panel = self.panel if fault != "foreign" else [420, 10, 640, 125]
        x = panel[0] + 10
        controls = []
        paragraphs = []
        objects = []

        def reading(uid, text, box, *, control=False, selected=None):
            evidence = dict(seq=seq, ms=ms)
            if fault == "mixed" and uid == 40:
                evidence = dict(seq=1, ms=100)
            objects.append(dict(id=uid, text=text, box=box, status="observed", since=0, evidence=dict(text=evidence)))
            item = dict(text=text, text_ids=[uid], box=box)
            if control:
                controls.append(
                    dict(item, id=uid, score=0.93, group=1 if selected is not None else None, selected=selected)
                )
            else:
                paragraphs.append(dict(item, region=0))

        reading(1, "Wide", [10, 10, 60, 55], control=True, selected=self.selected)
        reading(2, "Compact", [65, 10, 135, 55], control=True, selected=not self.selected)
        reading(30 if self.caption == "Apply" else 31, self.caption, [160, 140, 340, 189], control=True)
        reading(40, self.message, [x, 55, x + 170, 78])
        reading(41, "Editor", [x, 14, x + 90, 31])
        if fault in ("prior", "distant", "stop", "pause", "return", "conflict"):
            extra = dict(prior=self.request, stop="Stop", pause="My turn", conflict="Not finished")
            reading(42, extra.get(fault, "Back to you"), [x, 93, x + 195, 113])
            if fault == "distant":
                paragraphs[-1].update(region=None, text=self.request, box=[30, 230, 210, 253])
                objects[-1].update(text=self.request, box=[30, 230, 210, 253])
        if fault in ("old_button", "old_decorated", "duplicate"):
            caption = {"old_button": "Apply", "old_decorated": "Apply!"}.get(fault, "Close")
            reading(35, caption, [10, 150, 120, 185], control=True)
        rows = [dict(text=obj["text"], box=obj["box"]) for obj in objects]
        sample = SimpleNamespace(stream="window", epoch=1, seq=seq, ms=ms)
        self.edits.submit_text(sample, rows, len(rows) - (fault == "partial"))
        state = dict(
            seq=n, ms=n * 100 + 1400 * (fault == "stale"), epoch=1, stream="window", objects=objects, phase="quiet"
        )
        layout = dict(controls=controls, regions=[panel], paragraphs=paragraphs)
        with patch.object(steps, "analyze_controls", return_value=layout):
            return self.edits.observe(None, state, self.voice)

    def confirm(self):
        assert not self.tick(1)
        offer = self.tick(2)
        assert offer["action"] == "confirm"
        self.edits.receipt(offer)
        return offer

    def end(self):
        self.caption = "Close"
        self.message = "All done"


def test_dispatch_is_not_acceptance_and_finish_needs_its_own_decision():
    s = Surface()
    commit = s.confirm()
    assert not s.edits.confirmed and not s.tick(3)
    s.end()
    assert not s.tick(4) and not s.tick(5)
    finish = s.tick(6)
    assert finish["action"] == "finish" and finish["target"] == 31 and finish["revision"] > commit["revision"]
    assert s.edits.confirmed and "All done" in finish["reason"]
    s.edits.receipt(finish)
    assert not s.tick(7) and not s.tick(8)


@pytest.mark.parametrize("response", ["wait", "review", "click"])
def test_controller_cannot_reuse_confirmation_choice_to_finish(response):
    if __package__:
        from . import agent
    else:
        import agent

    scene = Surface()
    commit = scene.confirm()
    scene.end()
    assert not scene.tick(3) and not scene.tick(4) and not scene.tick(5)
    finish = scene.tick(6)
    jobs = []

    def submit(fn, decider, candidate):
        assert fn is steps.decide
        result = Future()
        selection = "click" if candidate == commit or response == "review" else response
        result.set_result(dict(selection=selection, review=candidate == finish and response == "review"))
        jobs.append(candidate["action"])
        return result

    controller = SimpleNamespace(
        workers=SimpleNamespace(submit=submit),
        jobs={},
        edit_choices={},
        decider=None,
        speech=scene.voice,
        edits=SimpleNamespace(observe=lambda *_: commit),
        _record=lambda *_: None,
    )
    state = dict(epoch=1, expires_ms=1e15)
    assert not agent.Controller._edit(controller, None, state)
    assert agent.Controller._edit(controller, None, state)["role"] == "confirm"
    controller.edits.observe = lambda *_: finish
    assert not agent.Controller._edit(controller, None, state)
    result = agent.Controller._edit(controller, None, state)
    assert jobs == ["confirm", "finish"]
    assert (result["role"] if result else None) == ("finish" if response == "click" else None)


def test_an_existing_silent_readback_does_not_supply_the_independent_terminal_authority():
    s = Surface()
    s.selected = False
    assert not s.tick(1)
    s.edits.receipt(s.tick(2))
    s.say(2, "", 250)
    s.selected = True
    assert not s.tick(3) and not s.tick(4) and not s.tick(5)
    approval = s.tick(6)
    assert approval["action"] == "confirm"
    s.edits.receipt(approval)
    s.end()
    assert not s.tick(7) and not s.tick(8) and not s.tick(9)
    finish = s.tick(10)
    assert finish["action"] == "finish" and finish["revision"] > approval["revision"]


@pytest.mark.parametrize(
    "fault",
    [
        "prior",
        "same",
        "partial",
        "mixed",
        "foreign",
        "stop",
        "conflict",
        "old_button",
        "duplicate",
        "stale",
        "silence",
        "gap",
        "denial",
        "takeover",
        "unknown",
        "no_public_end",
        "old_decorated",
        "distant",
    ],
)
def test_never_infer_finish_from_a_receipt_or_ambiguous_evidence(fault):
    s = Surface()
    if fault == "no_public_end":
        s.edits.plan["finish"] = ""
    s.confirm()
    s.end()
    if fault == "silence":
        s.say(2, "", 260)
    if fault == "gap":
        s.voice.update([dict(kind="gap", utterance_id=2)])
        s.say(3, "All done", 330)
    if fault == "denial":
        s.say(2, "Do not finish", 260)
    if fault == "unknown":
        s.message = "The preview is finished"
    if fault == "takeover":
        assert not s.tick(3, "pause") and s.edits.paused
        assert not s.tick(4, "return") and not s.edits.paused
    for n in range(5, 10):
        assert not s.tick(n, fault)


@pytest.mark.parametrize("fault", ["", "partial"])
def test_new_request_is_independently_grounded_even_if_transition_evidence_is_incomplete(fault):
    s = Surface()
    previous = s.confirm()
    s.message = "Make the layout compact"
    assert not s.tick(3, fault) and not s.tick(4, fault) and not s.tick(5, fault)
    assert bool([e for e in s.log if e["event"] == "edit_successor" and e["kind"] == "changed"]) == (not fault)
    s.say(2, s.message, 540)
    assert not s.tick(6, fault)
    offer = s.tick(7, fault)
    assert offer["uid"] == 2 and offer["action"] == "choose" and offer["revision"] > previous["revision"]


@pytest.mark.parametrize("interruption", ["Stop", "Wait", "Make the layout compact", ""])
def test_a_new_completion_caption_cannot_revive_an_abandoned_confirmation(interruption):
    s = Surface()
    s.confirm()
    s.say(2, interruption, 280)
    assert not s.tick(3)
    s.say(3, "All done", 370)
    s.end()
    assert not any(s.tick(n) for n in range(4, 9))


def test_an_explicit_spoken_completion_still_requires_post_dispatch_visual_proof():
    s = Surface()
    s.confirm()
    s.say(2, "All done", 260)
    assert not s.tick(3) and not s.tick(4)
    s.end()
    assert not s.tick(5) and not s.tick(6)
    assert s.tick(7)["action"] == "finish"


def test_no_transition_from_existing_final_control_or_an_unrelated_receipt():
    for fault in ("duplicate", "changed_target"):
        s = Surface()
        assert not s.tick(1, fault)
        commit = s.tick(2, fault)
        if fault == "changed_target":
            commit["target"] += 10
        s.edits.receipt(commit)
        s.end()
        assert not any(s.tick(n) for n in range(3, 8))


@pytest.mark.parametrize(
    "ending",
    [
        "If permitted, click Close at the end.",
        "Click Close at the end unless interrupted.",
        "Click Apply at the end.",
        "Click Close at the end. Never click Close.",
        "Click Close at the end. Do not click Send at the end.",
    ],
)
def test_no_implicit_or_unverified_conditional_terminal_permission(ending):
    assert not steps.extract("Click Apply after each update. " + ending)["finish"]
