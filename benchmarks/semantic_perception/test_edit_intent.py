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
