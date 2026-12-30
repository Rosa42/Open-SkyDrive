from unittest.mock import Mock

import pytest

if __package__:
    from . import audio_response as ar
    from .agent import cue_options
else:
    import audio_response as ar
    from agent import cue_options


def test_legend_does_not_imply_audio_event():
    binding = dict(key="K", heard="", visible="Notify", meaning="Press K or click Notify on a complete match")
    prompt = "Hear the example. " + binding["meaning"] + "."
    assert ar.extract(prompt, [binding])["key"] == "K"
    assert not ar.extract(prompt, [])
    assert not ar.extract("Listen to the sample. Do not press K on a complete match.", [binding])
    assert not cue_options([binding], dict(objects=[dict(text="Notify")]), None, prompt)
    assert not ar.phase_from_screen(dict(objects=[dict(text="Listen"), dict(text="Search")]))


def test_phase_and_trigger_come_from_literal_condition():
    binding = dict(key="P", heard="go", visible="Mark")
    text = "Listen to the example. Press P for an exact match."
    assert ar.extract(text, [binding])["key"] == "P"
    assert ar.extract(text.replace("for an", "when told of an"), [binding]) is None
    assert ar.phase_from_screen(dict(objects=[dict(text="Listen first. Do not act.")])) == "learn"
    assert ar.phase_from_screen(dict(objects=[dict(text="Listen for the entire sound")])) == "search"
    assert not ar.phase_from_screen(dict(objects=[dict(text="No input."), dict(text="Search for a match.")]))


def test_matched_window_needs_distinct_recent_reference_and_pro_permission():
    stream = Mock()
    record = dict(matched=True, confidence=0.83, start_ms=420, end_ms=1000)
    stream.poll.return_value = record
    action = ar.Responses({}, dict(selection="respond", review=False), stream, lambda **k: None)

    def observe(t, text, reset=None):
        frame = dict(seq=t, phase="quiet", reset=reset, expires_ms=t + 70, objects=[dict(text=text)])
        return action.observe(frame, lambda: t)

    assert not observe(0, "Search")
    assert not observe(10, "Example")
    assert not observe(300, "Search")
    assert not observe(1010, "No status")
    assert observe(1020, "Search") == record
    action.last_end = record["end_ms"]
    assert not observe(1030, "Search")
    assert not observe(1040, "Search", reset="discontinuity")
    action.last_end = -1
    assert not observe(1050, "Search")
    assert not observe(1100, "Example")
    assert not observe(1300, "Search")
    denied = ar.Responses({}, dict(selection="wait", review=False), stream, lambda **k: None)
    assert not denied.observe({}, lambda: 1100)
    assert not denied.enabled


def test_rejected_live_clock_change_cannot_poll_or_keep_an_old_reference():
    stream = Mock()
    stream.phase.side_effect = [True, False]
    action = ar.Responses({}, dict(selection="respond", review=False), stream, lambda **kw: None)

    def observe(t, label):
        state = dict(seq=t, phase="quiet", reset=None, expires_ms=t + 80, objects=[dict(text=label)])
        return action.observe(state, lambda: t)

    assert not observe(1, "Sample")
    assert not observe(100, "Search")
    assert not observe(200, "Search")
    assert not action.had_reference and action.phase == "reset"
    assert stream.phase.call_count == 2 and stream.phase.call_args.kwargs["expires_ms"] == 180
    stream.poll.assert_not_called()


def test_replacement_monitoring_requires_a_visible_new_reference_and_standing_permission():
    text = "Listen to the example. Press R on a full match. Listen for a new sample. Follow only the new alert."
    rule = ar.extract(text, [dict(key="R")])
    for prefix in ("Do not ", "If uncertain, do not ", "Never "):
        negative = ar.extract(text.replace("Follow only", prefix + "follow only"), [dict(key="R")])
        assert "replacement" not in negative
    stream = Mock()
    stream.poll.return_value = dict(matched=True, start_ms=800, end_ms=1000)
    action = ar.Responses(rule, dict(selection="respond", review=False), stream, lambda **k: None)

    def probe(t, *texts):
        state = dict(seq=t, phase="quiet", reset=None, expires_ms=t + 70, objects=[dict(text=x) for x in texts])
        return action.observe(state, lambda: t)

    assert not probe(1, "Sample")
    assert not probe(100, "Follow only the new alert")
    assert not probe(200, "Search")
    assert not probe(350, "Listen to the new sample. No input yet.")
    assert not probe(980, "Follow only the new alert", "No input")
    assert probe(1010, "Follow only the new alert")
    assert not probe(1015, "Follow only the new alert", "Do not respond")
    assert not probe(1020, "Do not follow only the new alert")


def _transition(fault=None, title="Search"):
    stream = Mock()
    stream.poll.return_value = None
    action = ar.Responses({}, dict(selection="respond", review=False), stream, lambda **row: None)

    def step(n, *rows, **extra):
        state = dict(
            stream="capture", epoch=2, seq=n, ms=800 + 200 * n,
            expires_ms=950 + 200 * n, reset=None, phase="quiet", objects=rows,
        )
        state.update(extra)
        assert not action.observe(state, lambda: state["ms"] + 10)

    def label(text, n):
        return dict(
            text=text, status="observed", id=n, since=n, box=[21, 30, 100, 55],
            evidence={"text": dict(seq=n, ms=800 + 200 * n)},
        )

    step(1, label("Example", 1))
    step(2, **(dict(expires_ms=1201) if fault == "expired_capture" else {}))
    if fault == "intervening_learn":
        step(3, label("Example", 3))
    elif fault == "mixed":
        step(3, label("Example", 3), label("Search", 3))
    elif fault != "missing":
        step(3)
    step(4)
    step(5)
    search = label(title, 2)
    if fault == "projection":
        search["text_projection"] = {}
    if fault == "moving":
        search["evidence"]["moving_text"] = search["evidence"]["text"]
    if fault == "no_receipt":
        search["evidence"] = {}
    if fault == "no_box":
        del search["box"]
    if fault == "wrong_receipt":
        search["evidence"]["text"]["epoch"] = 1
    if fault == "rejected":
        search["evidence"]["text"]["accepted"] = False
    if fault == "not_present":
        search["status"] = "lost"
    if fault == "unborn":
        search["since"] = 3
    if fault == "wrong_clock":
        search["evidence"]["text"]["ms"] += 1
    if fault == "future":
        search = label("Search", 7)
    if fault == "prior":
        search = label("Search", 1)
    if fault == "stale":
        for n in range(6, 9):
            step(n)
    extras = dict(stream=dict(stream="elsewhere"), epoch=dict(epoch=3))
    rows = [search, label("Respond", 3)] if fault == "duplicate" else [search]
    step(9 if fault == "stale" else 6, *rows, **extras.get(fault, {}))
    return stream


def test_search_evidence_uses_actual_capture_and_keeps_dispatch_at_live_time():
    stream = _transition()
    assert stream.phase.call_args.args == ("search", 2010)
    assert stream.phase.call_args.kwargs["search_by_ms"] == 1200
    assert stream.phase.call_count == 2


@pytest.mark.parametrize(
    "fault",
    [
        "stream", "epoch", "intervening_learn", "mixed", "missing", "projection", "moving", "no_receipt",
        "not_present", "unborn", "wrong_clock", "future", "prior", "stale", "duplicate", "expired_capture",
        "wrong_receipt", "no_box", "rejected",
    ],
)
def test_only_unique_direct_fresh_same_source_search_captures_can_separate_bursts(fault):
    stream = _transition(fault)
    assert stream.phase.call_args.kwargs.get("search_by_ms") is None


@pytest.mark.parametrize(
    "phrase",
    [
        "Press R on a full match.", "When there is a match, respond.", "Never search for this one.",
        "Before you listen for the sample.", "Search?", "Listen for a message after the next instruction.",
    ],
)
def test_legend_or_conditional_instruction_is_not_a_current_search_state(phrase):
    stream = _transition(title=phrase)
    assert stream.phase.call_args.kwargs.get("search_by_ms") is None


def _paired_transition(fault=None, *, inverted=False):
    stream = Mock()
    stream.poll.return_value = None
    action = ar.Responses({}, dict(selection="respond", review=False), stream, lambda **row: None)
    before = ["Remember this signal", "No action during playback"]
    if fault == "qualified_old":
        before[0] = "Remember this signal if requested"
    after = ["Mark the event upon an exact match", "Check for the entire signal"]
    locations = [[25, 35, 229, 57], [54, 71, 202, 94]]
    if inverted:
        locations.reverse()

    def row(i, text, q, offset=0):
        b = [value + offset for value in locations[i]]
        return dict(
            id=10 + i, since=1, status="tracked", box=b, text=text,
            evidence=dict(text=dict(seq=q, ms=1000 + 150 * q)),
        )

    def step(n, *objects):
        ms = 1000 + 150 * n
        state = dict(
            stream="window", epoch=5, seq=n, ms=ms, expires_ms=ms + 120,
            phase="quiet", reset=None, objects=objects,
        )
        if fault == "expired_old" and n == 5:
            state["expires_ms"] = ms + 9
        assert not action.observe(state, lambda: ms + 12)

    step(1, row(1, before[1], 1))
    step(2)
    learning = [row(i, s, 2) for i, s in enumerate(before)]
    step(3, *learning)
    step(4, *learning)
    if fault == "different_old_text":
        before[0] = "Remember this image"
    old = [row(i, s, 4, offset=1) for i, s in enumerate(before)]
    if fault == "old_once":
        old = learning
    if fault == "mixed_old":
        old[1] = learning[1]
    if fault == "old_displaced":
        old[1]["box"] = [310, 115, 473, 137]
    if fault in ("same_previous", "old_duplicate", "old_rival"):
        duplicate = dict(learning[0] if fault != "old_duplicate" else old[0], id=88)
        if fault == "old_rival":
            duplicate["text"] = "Remember these patterns"
        old.append(duplicate)
    step(5, *old)
    step(6, *([dict(old[0], text="Pause")] if fault == "intervening_text" else []))
    new = [row(i, s, 6, offset=2) for i, s in enumerate(after)]
    if fault == "mixed_new":
        new[0] = row(0, after[0], 7)
    if fault == "missing_listener":
        new.pop()
    if fault == "missing_match":
        new.pop(0)
    if fault == "new_shadow":
        new.append(dict(new[0], id=99))
    if fault == "new_displaced":
        new[1]["box"] = [360, 190, 540, 212]
    if fault == "overlap":
        new[1]["box"] = new[0]["box"]
    if fault == "projected":
        new[1]["evidence"]["moving_text"] = new[1]["evidence"]["text"]
    if fault == "unknown_identity":
        del new[1]["id"]
    if fault == "same_identity":
        new[1]["id"] = new[0]["id"]
    if fault == "other_line":
        new.append(dict(new[1], id=21, text="Pause"))
    if fault == "old_footnote":
        new.append(dict(new[1], id=84, text="No response"))
    if fault == "conditional":
        new[1]["text"] = "Check for the signal after approval"
    if fault == "qualified_monitor":
        new[1]["text"] = "Check for the signal on command"
    if fault == "negation":
        new[1]["text"] = "Do not listen for a signal"
    if fault == "future":
        new[1]["text"] = "Next, check for a signal"
    if fault == "later":
        new[0]["text"] = "Later mark the event on a match"
    if fault == "stale_learning":
        for n in range(7, 14):
            step(n)
        new = [row(i, s, 13) for i, s in enumerate(after)]
    step(14 if fault == "stale_learning" else 7, *new)
    return stream


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("fault", [None, "same_previous"])
def test_two_confirmed_learning_receipts_and_a_joint_replacement_use_the_first_search_capture(inverted, fault):
    stream = _paired_transition(fault, inverted=inverted)
    assert stream.phase.call_count == 2
    assert stream.phase.call_args.args == ("search", 2062)
    assert stream.phase.call_args.kwargs["search_by_ms"] == 1900


@pytest.mark.parametrize(
    "fault",
    [
        "old_once", "mixed_old", "old_displaced", "old_duplicate", "old_rival", "different_old_text",
        "mixed_new", "missing_listener", "missing_match", "new_shadow", "new_displaced", "overlap",
        "projected", "other_line", "old_footnote", "conditional", "negation", "future", "later", "stale_learning",
        "qualified_old", "expired_old", "intervening_text", "unknown_identity", "same_identity", "qualified_monitor",
    ],
)
def test_partial_or_ambiguous_replacement_never_supplies_a_cut(fault):
    stream = _paired_transition(fault)
    assert stream.phase.call_args.kwargs.get("search_by_ms") is None
