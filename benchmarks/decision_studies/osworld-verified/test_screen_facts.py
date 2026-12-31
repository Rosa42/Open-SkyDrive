import json

from PIL import Image
import pytest

from screen_facts import read, parse, summarize

GOOD = dict(surface="dialog", heading="Settings", field="Search", cue="caret")


def test_blind_single_frame_without_goal_or_answer():
    sent = []

    def ask(body):
        sent.append(body)
        return dict(choices=[dict(message=dict(content=json.dumps(GOOD)), finish_reason="stop")])

    assert read(ask, Image.new("RGB", (64, 64))) == GOOD
    data = json.dumps(sent[0]["messages"])
    assert "Settings" not in data and "Search" not in data and "goal" not in data
    assert len(sent[0]["messages"]) == 2


@pytest.mark.parametrize("bad", [
    None, [], {}, dict(GOOD, cue="probably"), dict(GOOD, extra="action"),
    dict(GOOD, heading="private\ntext"), dict(GOOD, field="a"*65), dict(GOOD, surface=[]),
])
def test_untrusted_output(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_unsupported_readings_become_unknown():
    assert parse(dict(GOOD, cue="unknown", surface="unknown")) == dict(
        surface="unknown", heading="", field="", cue="unknown")
    assert parse(dict(GOOD, heading="", field="")) == dict(
        surface="unknown", heading="", field="", cue="unknown")


def test_false_positives_and_unobservable_not_credited():
    rows = [
        dict(field="Search", surface="dialog", heading="Settings", result=GOOD),
        dict(field="Name", surface="dialog", heading="Other", result=GOOD),
        dict(field="", surface="unknown", heading="", result=GOOD),
        dict(field="", surface="unknown", heading="", result=parse(dict(GOOD, surface="unknown", cue="unknown"))),
    ]
    assert summarize(rows) == dict(
        focus=dict(positive=2, hit=1, wrong=1, false_alarm=1, negative=2, miss=0),
        overlay=dict(positive=2, hit=1, wrong=1, false_alarm=1, negative=2, miss=0),
    )
