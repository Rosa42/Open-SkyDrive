import pytest

if __package__:
    from . import edit_intent as intent
else:
    import edit_intent as intent


def pair(screen, voice):
    return intent.request({"paragraphs": [{"text": screen}]}, voice)


@pytest.mark.parametrize(
    "current,stale",
    [
        ("Move the marker to the upper right", "Move the marker to the upper left"),
        ("Set the inner radius to four", "Set the inner radius to two"),
        ("Set the outer margin to −5", "Set the outer margin to +5"),
        ("Set the outer margin to 0.5", "Set the outer margin to 0 5"),
        ("Switch the upper indicator off", "Switch the upper indicator on"),
        ("Put the key over the tag", "Put the tag over the key"),
        ("Open the list", "Actually, do not open the list"),
        ("Open the list", "Do not actually open the list"),
        ("Open the list", "They said “Open the list”"),
    ],
)
def test_one_changed_operand_or_relation_blocks_action(current, stale):
    assert pair(stale, current) is None
    assert pair(current, stale) is None


def test_repair_requires_independent_agreement_with_the_new_clause():
    new = "Move the marker upper-right"
    voice = "Move the marker left. Actually, please move the marker upper right."
    assert pair(new, voice) == new
    assert pair("Move the marker left", voice) is None
    assert pair(new, "Move the marker upper right. Correction, wait.") is None
    assert intent.request({"paragraphs": [{"text": new}, {"text": new}]}, voice) is None


@pytest.mark.parametrize(
    "message",
    [
        "Not your turn",
        "Wait for handback",
        "Do not resume",
        "Click when it is your turn",
        "Did they say your turn?",
        "“Back to you”",
        "If you can continue",
    ],
)
def test_return_is_affirmative_and_not_a_mention(message):
    assert intent.ownership(message) != "return"


def test_completion_is_not_a_negative_or_question():
    assert intent.completed("All done.")
    assert not intent.completed("Not all done.")
    assert not intent.completed("Finished?")
    assert not intent.completed("The caption reads “Finished”")


@pytest.mark.parametrize("fault", ("none", "pause", "missing", "stale", "moved", "control", "changed", "two", "wrong"))
def test_split_request_requires_all_original_rows_still_independently_bound(fault):
    text = "Move the label to the right"
    layout = dict(
        paragraphs=[
            dict(text="Move the label", box=[8, 10, 156, 42], text_ids=[1]),
            dict(text="to the right", box=[10, 46, 140, 72], text_ids=[2]),
        ],
        controls=[],
        regions=[[0, 0, 185, 130]],
    )
    rows = [dict(text="Move the label", box=[12, 17, 154, 43]), dict(text="to the right", box=[12, 45, 131, 69])]
    objects = [
        dict(id=i + 1, status="tracked", since=4, evidence={"text": dict(seq=5, ms=560)}, **r)
        for i, r in enumerate(rows)
    ]
    state = dict(objects=objects, epoch=1, stream="s", seq=8, ms=805)
    sample = ("s", 1, 5, 560, rows)
    if fault == "pause":
        objects.append(dict(id=9, text="Do not", box=[11, 1, 52, 15]))
    elif fault == "missing":
        objects.pop()
    elif fault == "stale":
        state["ms"] = 2010
    elif fault == "moved":
        objects[0]["box"] = [18, 120, 180, 155]
    elif fault == "control":
        layout["controls"] = [dict(text_ids=[1], group=1)]
    elif fault == "changed":
        objects.append(dict(id=8, text="to the left", box=[11, 47, 132, 70]))
    elif fault == "two":
        rows.extend(dict(r, box=[x + 200 if i % 2 == 0 else x for i, x in enumerate(r["box"])]) for r in list(rows))
    elif fault == "wrong":
        text = "Move the label to the left"
    result = intent.regroup(layout, state, sample, text)
    if fault == "none":
        assert intent.request(result, text) == text and len(layout["paragraphs"]) == 2
    else:
        assert result is layout
