if __package__:
    from .event_binding import extract, legend, _feedback
else:
    from event_binding import extract, legend, _feedback


def test_explicit_control_and_independent_timing():
    b = [dict(key=k, meaning="Press " + k + " for the indicated motion", heard="") for k in ("L", "Q")]
    assert not extract("Press when it starts", b)
    plan = extract("Watch at “Loading” then tap at “Go ahead”.", b)
    assert plan["trigger"] == "Go ahead" and plan["preparation"] == "Loading"
    controls = dict(groups=[[0, 1]], controls=[dict(box=[20, 60, 45, 90]), dict(box=[45, 60, 75, 90])])
    objects = [
        dict(text="Q", box=[21, 62, 25, 66]),
        dict(text="Down", box=[24, 72, 39, 82]),
        dict(text="L", box=[47, 62, 52, 67]),
        dict(text="Open", box=[53, 72, 73, 82]),
    ]
    actual = legend(controls, objects, plan["allowed"])
    assert actual["open"][0] == "l" and actual["down"][0] == "q"
    assert _feedback(dict(text="Requested · Open", box=[0, 0, 20, 20]), actual) == "open"
    for item in ("Open", "Down · Open", "Open · 500"):
        assert not _feedback(dict(text=item, box=[0, 0, 20, 20]), actual)
    objects[2]["text"] = "Q"
    assert not legend(controls, objects, plan["allowed"])
