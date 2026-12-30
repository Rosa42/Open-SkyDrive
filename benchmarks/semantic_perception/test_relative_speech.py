"""Temporal requests may contain a number transcribed as its homophone."""

import json
from unittest.mock import patch

import pytest

if __package__:
    from . import temporal_query as query
else:
    import temporal_query as query


RULE = "Count from the card showing when speech starts. Previous indicates the card immediately before."


@pytest.mark.parametrize(
    "direction,word,count,relation",
    [("back", "to", 2, "earlier"), ("forward", "for", 4, "later"), ("ahead", "ate", 8, "later")],
)
@pytest.mark.parametrize("boundary", [". ", ", ", " ", "  please "])
def test_linguistic_reading_and_measured_offset_must_agree(direction, word, count, relation, boundary):
    text = f"Step {direction} {word} cards{boundary}choose that one."
    alternate = text.replace(f" {word} ", f" {count} ")
    records = [dict(quote=text), dict(reading="count"), dict(quote=alternate, relation=relation, distance=count)]
    trace = {}
    with patch.object(query, "_complete", side_effect=map(json.dumps, records)):
        assert query.resolve(RULE, text, trace=trace) == (-count if relation == "earlier" else count)
    assert trace["extraction"]["quote"] == text and trace["reading"]["alternate"] == alternate


@pytest.mark.parametrize(
    "text",
    [
        "Back to home",
        "Forward to accounts",
        "Back to my cards",
        "Go back to card 3",
        "Cancel. Go back to cards",
        "Return to cards. Actually go forward.",
        "Move back to Cards menu",
        "Forward for cards and two steps",
        "Go back to cards?",
        "Go back to cards in the folder",
        "Go back to cardschoose this one",
        "Forward for cards keep this one or that one",
        "Step back to cards choose it unless told otherwise",
        "Back to cards please save this one?",
    ],
)
def test_destination_ambiguity_and_incomplete_instructions_do_not_create_a_number(text):
    assert query.count_reading(RULE, text) is None


@pytest.mark.parametrize("classification", ["unclear", "destination"])
def test_absent_punctuation_does_not_bypass_language_confirmation(classification):
    text = "Look back to cards save it"
    trace = {}
    records = [dict(quote=text), dict(reading=classification)]
    with patch.object(query, "_complete", side_effect=map(json.dumps, records)) as infer:
        assert query.resolve(RULE, text, trace=trace) is None
    assert infer.call_count == 2
    assert trace["reading"]["response"] == dict(reading=classification)


def test_possible_homophone_is_not_authority_for_a_new_distance():
    text = "Move forward to cards."
    assert query.count_reading("Open a card.", text) is None
    for reading, relation, n in [
        ("unclear", "later", 2),
        ("destination", "later", 2),
        ("count", "earlier", 2),
        ("count", "later", 1),
    ]:
        records = [
            dict(quote=text),
            dict(reading=reading),
            dict(quote="Move forward 2 cards.", relation=relation, distance=n),
        ]
        with patch.object(query, "_complete", side_effect=map(json.dumps, records)):
            assert query.resolve(RULE, text) is None
