from types import SimpleNamespace
from unittest.mock import patch as intercept
import json

if __package__:
    from . import relation_memory as relation
    from .relation_memory import Memory, extract
else:
    import relation_memory as relation
    from relation_memory import Memory, extract


def memory():
    m = Memory()
    assert m.learn([dict(key="R1", value="invoice"), dict(key="R2", value="memo")], 100)
    return m


def voice(i, text):
    return SimpleNamespace(text=text, final=True, id=i, onset_ms=500, end_ms=1700)


def test_names_must_be_visible_when_the_reference_was_spoken():
    m = memory()

    def see(key, ms):
        m.observe(dict(ms=ms, objects=[dict(text=key, evidence={"text": {"ms": ms}})]))

    see("R1", 600)
    see("R2", 750)
    q = voice(1, "Swap these two")
    assert m.subjects(q) == ("r1", "r2")
    assert not m.subjects(SimpleNamespace(onset_ms=None))
    assert not m.subjects(SimpleNamespace(onset_ms=2000, end_ms=2200, text="Exchange these"))
    assert m.apply(m.version, q, m.subjects(q), dict(operation="swap", subjects=["R1", "R2"], value=""))
    assert m.current == {"r1": "memo", "r2": "invoice"}
    assert m.original == {"r1": "invoice", "r2": "memo"}
    assert not m.apply(m.version, q, m.subjects(q), dict(operation="swap", subjects=["R2", "R1"], value=""))
    update = voice(2, "Restore the original")
    assert m.apply(m.version, update, ("r1",), dict(operation="restore", subjects=["R1"], value=""))
    assert m.current["r1"] == "invoice" and m.current["r2"] == "invoice"


def test_interrupted_change_invalidates_only_subjects_observed_during_that_request():
    m = memory()
    m.observe(dict(ms=800, objects=[dict(text="R1", evidence={"text": {"ms": 740}})]))
    gap = dict(utterance_id=10, t0_ms=500, end_ms=900)
    assert not m.interrupt(dict(gap, t0_ms=None))
    assert not m.interrupt(dict(gap, t0_ms=95))
    assert m.interrupt(gap) == ("r1",)
    assert not m.interrupt(gap)
    assert m.current == {"r1": None, "r2": "memo"} and m.original["r1"] == "invoice"
    assert not m.apply(
        m.version, voice(10, "restore original"), ("r1",), dict(operation="restore", subjects=["r1"], value="")
    )
    assert m.apply(
        m.version, voice(11, "restore original"), ("r1",), dict(operation="restore", subjects=["r1"], value="")
    )
    assert m.current == m.original


def test_an_unresolved_gap_with_multiple_possible_speakers_cannot_retain_stale_values():
    m = memory()
    m.seen_icons.extend([(650, "r1"), (700, "r2")])
    assert m.interrupt(dict(utterance_id=10, t0_ms=500, end_ms=900)) == ("r1", "r2")
    assert not any(m.current.values())


def test_assignment_requires_support_and_explicit_current_choice():
    m = memory()
    cmd = voice(8, "Change this to a letter")
    assert m.apply(m.version, cmd, ("r2",), dict(operation="assign", subjects=["R2"], value="letter"))
    d = dict(
        kind="options",
        query="R2",
        ambiguous=False,
        stable=True,
        complete=True,
        options=[dict(text="Letter", box=[2, 5, 22, 15], point=[12, 10], stable=True)],
    )
    assert m.query(d)["value"] == "letter"
    d["options"] *= 2
    assert not m.query(d)
    old = m.version
    m.clear()
    assert not m.apply(
        old, voice(10, "switch these"), ("r1", "r2"), dict(operation="swap", subjects=["r1", "r2"], value="")
    )


def test_exact_option_still_needs_all_alternatives_resolved():
    m = memory()
    first = dict(text="Invoice", box=[2, 5, 22, 15], point=[12, 10], stable=True)
    second = dict(text="Memo", box=[42, 5, 62, 15], point=[52, 10], stable=True)
    panel = dict(kind="options", query="R1", ambiguous=False, stable=True, options=[first, second])
    assert not m.query(panel)
    assert not m.query(dict(panel, complete=False))
    assert m.query(dict(panel, complete=True))["value"] == "invoice"
    for change in (dict(text=""), dict(text="  "), dict(stable=False), dict(point=None), dict(text="Invoice!")):
        assert not m.query(dict(panel, complete=True, options=[first, dict(second, **change)]))


def test_unresolved_change_cannot_reuse_previous_answer():
    m = memory()
    assert not m.apply(
        m.version,
        voice(3, "Change to document"),
        ("r1",),
        dict(operation="assign", subjects=["R1"], value="fabricated"),
    )
    assert m.current == {"r1": None, "r2": "memo"}
    assert not extract("Memorize the location and wait.")
    assert extract("Remember pairs of departments and files. Click a matching seal. Select the assigned file.")["match"]


def test_interpret_uses_only_grounded_arity_and_permitted_operations():
    recorded = []

    def infer(request, timeout):
        recorded.append(request)
        return json.dumps(dict(operation="unknown", subjects=[], value=""))

    with intercept.object(relation, "_complete", infer):
        relation.interpret("Please go back to my initial setting", ("rack",))
        relation.interpret("Trade these.", ("rack", "shelf"))
        relation.interpret("Give me a folder", ("rack",))
    options = [r.schema["properties"]["operation"]["enum"] for r in recorded]
    assert [set(x) for x in options] == [{"restore", "unknown"}, {"swap", "unknown"}, {"assign", "unknown"}]


def test_explicit_restore_cannot_be_reinterpreted_as_a_direct_assignment():
    m = memory()
    result = dict(operation="assign", subjects=["r1"], value="initial setting")
    assert not m.apply(m.version, voice(1, "Go back to the initial setting"), ("r1",), result)
    assert m.current["r1"] is None


def test_repeated_in_window_icons_only_supplement_missing_first_person_references():
    m = memory()
    q = voice(3, "Change mine to a draft")
    m.speakers = ("roster",)
    with intercept.object(relation.speaker_icons, "identify", return_value=dict(key="R1")):
        m.sample_speaker(None, 200)
        m.sample_speaker(None, 590)
        assert not m.subjects(q)
        m.sample_speaker(None, 670)
        assert not m.subjects(q)
        m.sample_speaker(None, 900)
        assert m.subjects(q) == ("r1",)
        assert not m.subjects(voice(4, "Change this entry"))
        assert m.subjects(voice(5, "Switch R2 to a draft")) == ("r2",)
    m.seen_icons.append((1200, "r2"))
    assert not m.subjects(q)
    m.clear()
    assert not m.seen_icons and not m.speakers


def test_quantity_needs_language_evidence_and_one_exact_visible_complement():
    utterance = voice(1, "Give me a roll of ribbon")
    output = dict(operation="assign", subjects=["r1"], value="roll of ribbon")
    record = dict(
        kind="options",
        stable=True,
        query="R1",
        ambiguous=False,
        complete=True,
        options=[dict(text="Ribbon", point=[42, 33], stable=True, box=[11, 12, 50, 45])],
    )
    for reading in ["unknown", "other", "amount"]:
        m = memory()
        with intercept.object(
            relation, "_complete", side_effect=[json.dumps(output), json.dumps(dict(reading=reading))]
        ):
            result = relation.interpret(utterance.text, ("r1",))
        assert m.apply(m.version, utterance, ("r1",), result)
        offer = m.query(record)
        if reading == "amount":
            assert offer["value"] == "roll of ribbon" and offer["observed_value"] == "Ribbon"
            assert not m.query(dict(record, complete=False))
            assert not m.query(
                dict(record, options=record["options"] + [dict(record["options"][0], text="Silk ribbon")])
            )
        else:
            assert not offer
