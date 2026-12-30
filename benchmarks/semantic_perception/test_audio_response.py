from unittest.mock import Mock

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
