from types import SimpleNamespace

if __package__:
    from .relation_memory import Memory, extract
else:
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


def test_assignment_requires_support_and_explicit_current_choice():
    m = memory()
    cmd = voice(8, "Change this to a letter")
    assert m.apply(m.version, cmd, ("r2",), dict(operation="assign", subjects=["R2"], value="letter"))
    d = dict(
        kind="options",
        query="R2",
        ambiguous=False,
        stable=True,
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
