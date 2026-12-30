from types import SimpleNamespace
from threading import Event
import pytest

if __package__:
    from . import agent, edit_steps, field_transfer, slot_actions
    from .test_copy_observation import scene
    from .test_field_projection_memory import example, step
    from .test_edit_successor import Surface
else:
    import agent
    import edit_steps
    import field_transfer
    import slot_actions
    from test_copy_observation import scene
    from test_field_projection_memory import example, step
    from test_edit_successor import Surface


class Model:
    def __init__(self):
        self.ready = Event()
        self.prepared = []
        self.selected = []

    def prepare(self, prompt, menu, *, cancelled):
        self.prepared.append((prompt, menu))
        self.ready.set()
        return True

    def choose(self, prompt, menu):
        self.selected.append((prompt, menu))
        return SimpleNamespace(
            choice=next(iter(menu)), needs_review=False, confidence=0.9, route="zeroshot", latency_ms=4
        )


def controller(monkeypatch, speech):
    monkeypatch.setattr(agent, "now", lambda: 120)
    return agent.Controller("", None, Model(), speech, speculate=True)


def start(c, seq=1):
    c.latest = dict(seq=seq, ms=100 + seq, expires_ms=250, stream="s", phase="quiet", epoch=1)
    c._begin_frame(c.latest)


def test_first_edit_read_is_only_a_hypothesis(monkeypatch):
    surf = Surface()
    surf.edits.forecast_enabled = True
    assert not surf.tick(1)
    preview = surf.edits.forecast
    assert preview
    c = controller(monkeypatch, surf.voice)
    c.edits = surf.edits
    try:
        start(c)
        observe = c.edits.observe
        c.edits.observe = lambda *a: None
        assert c._edit(None, c.latest) is None
        assert c.decider.ready.wait(2) and not c.decider.selected
        start(c, 2)
        c.edits.observe = observe
        actual = surf.tick(2)
        assert actual and "box" in actual and "box" not in preview
        c.edits.observe = lambda *a: actual
        assert c._edit(None, c.latest) is None
        c.jobs["edit"][0].result(timeout=2)
        assert c._edit(None, c.latest)["op"] == "click"
        assert c.decider.prepared == c.decider.selected == [edit_steps.decision_input(preview)]
    finally:
        c.close()


@pytest.mark.parametrize("fault", ["", "old_target", "other_version", "empty", "sent", "wrong_source"])
def test_new_order_can_only_reencode_a_matching_historical_value(monkeypatch, fault):
    form, voice = example()
    form.audio_generation = 0
    c = controller(monkeypatch, voice)
    c.fields = form
    try:
        start(c)
        fact = c.memory.observe("field", form.version, ("Fir", "Size"), "27")
        voice.update([dict(kind="onset", utterance_id=2, revision=1, end_ms=102)])
        start(c, 2)
        voice.update(
            [
                dict(
                    kind="final",
                    utterance_id=2,
                    revision=2,
                    text="" if fault == "empty" else "Copy size again",
                    end_ms=103,
                )
            ]
        )
        start(c, 3)
        if voice.current and fault != "old_target":
            form.handled.add(2)
            form._update(dict(copy=["Size"]), voice.current, *form.fingerprint)
        if fault == "other_version":
            form.version += 1
        if fault == "sent":
            form.sent.add(("copy", "Fir", "Size", "27", 1))
        if fault == "wrong_source":
            form.audio_generation = 99
        form.observe = lambda *a: None
        form.early_copy = None
        assert c._fields(None, c.latest, None) is None
        if not fault:
            assert c.decider.ready.wait(2)
            text = c.decider.prepared[0][0]
            assert "Copy size again" in text and "27" in text
            assert c.memory.recall("field", form.version, ("Fir", "Size")) is fact
        assert not c.proposed and not c.decider.selected and not c.field_choices
    finally:
        c.close()
    assert bool(c.decider.prepared) == (not fault)


@pytest.mark.parametrize("sent", [False, True])
def test_slot_receipt_is_not_selection_or_placement(sent, monkeypatch):
    _, voice = example()
    c = controller(monkeypatch, voice)
    start(c)
    item = dict(role="select", member=3, cell=(1, 2), partial=True, scope=(3, 1, "select", 3, (1, 2), (0, 0, 5, 5)))
    slot = SimpleNamespace(receipt=lambda *a: None)
    c.slots = SimpleNamespace(plan=dict(clause="Allocate available positions"), session=slot, version=3)
    c.proposed = dict(slot=item)
    try:
        c.receipt(dict(op="click"), sent=sent)
        if sent:
            assert c.decider.ready.wait(2)
            assert c.decider.prepared == [slot_actions.decision_input(c.slots.plan, dict(item, role="assign"))]
        assert not c.decider.selected and not c.slot_choices
        assert bool(c.decider.prepared) == sent
    finally:
        c.close()


@pytest.mark.parametrize("sent", [False, True])
def test_field_successor_needs_receipt_and_new_verification(sent, monkeypatch):
    form, voice = example()
    step(form, voice, 3)
    first = step(form, voice, 4)
    second = form.forecast[1]
    c = controller(monkeypatch, voice)
    c.memory.clock = lambda: 702
    c.latest = dict(stream="local", epoch=2, seq=4, ms=700, expires_ms=850)
    c._begin_frame(c.latest)
    c.fields = form
    c.proposed = dict(field=first)
    try:
        c.receipt(dict(op="type"), sent=sent)
        if sent:
            assert c.decider.ready.wait(2)
            assert c.decider.prepared == [field_transfer.decision_input(form.plan, second)]
            assert first["token"] in form.sent and first["token"] not in form.verified
        assert bool(c.decider.prepared) == sent and not c.decider.selected
        assert not c.field_choices
    finally:
        c.close()


@pytest.mark.parametrize("text", ["", "   "])
@pytest.mark.parametrize("speculate", [False, True])
def test_later_stable_frames_cannot_reapprove_old_fields_after_empty_final(monkeypatch, text, speculate):
    form, voice = example()
    form.forecast_enabled = speculate
    c = agent.Controller("", None, Model(), voice, speculate=speculate)
    c.fields = form
    try:
        for n in range(3, 10):
            state, _, grid, image = scene(n)
            monkeypatch.setattr(field_transfer, "analyze_table", lambda *a, table=grid, **k: table)
            monkeypatch.setattr(agent, "now", lambda frame=state: frame["ms"] + 1)
            if c.memory:
                c.memory.clock = agent.now
            if n == 5:
                assert len(c.decider.selected) == 1
                voice.update([dict(kind="onset", utterance_id=2, revision=1, end_ms=state["ms"])])
            if n == 6:
                voice.update([dict(kind="final", utterance_id=2, revision=2, text=text, end_ms=state["ms"])])
            c.latest = state
            c._begin_frame(state)
            assert c._fields(image, state, None) is None
            if "field" in c.jobs:
                c.jobs["field"][0].result(timeout=2)
        assert len(c.decider.selected) == 1 and not c.proposed
        if speculate:
            assert not c.field_choices
    finally:
        c.close()


def test_interrupt_invalidates_authority_but_preserves_observed_fact(monkeypatch):
    form, voice = example()
    c = controller(monkeypatch, voice)
    start(c)
    try:
        c.fields = form
        c.edit_choices["old"] = "approval"
        c.slot_choices["old"] = "approval"
        c.field_choices["old"] = "approval"
        token = c.memory.observe("form", 1, "row", "10")
        voice.update([dict(kind="onset", utterance_id=2, revision=1, end_ms=102)])
        start(c, 2)
        assert c.memory.recall("form", 1, "row") is token
        assert not c.edit_choices and not c.slot_choices and not c.field_choices
        voice.update([dict(kind="final", utterance_id=2, revision=2, text="", end_ms=103)])
        start(c, 3)
        assert c.memory.observe("form", 1, "row", "12") is None
    finally:
        c.close()
