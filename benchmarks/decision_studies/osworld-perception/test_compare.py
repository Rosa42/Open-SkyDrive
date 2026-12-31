import pytest

import compare_owl as c


@pytest.mark.parametrize("v", [None, "refuse", [20, 50], [70, 30]])
def test_conflict_never_overrides_a_control(v):
    line = dict(text="Submit", box=[10, 20, 70, 50], confidence=0.99)
    assert c.agree([40, 35], v, [line]) is None
    assert c.agree(None, v, [line]) is None


def test_confirm_single_observation_not_ambiguous_control():
    line = dict(text="Save", box=[10, 20, 70, 50], confidence=0.9)
    assert c.agree([40, 35], [11, 22], [line]) == [11, 22]
    assert c.agree([40, 35], [11, 22], [line, line]) is None
    assert c.agree([40, 35], [11, 22], [dict(line, confidence=0.89)]) is None


@pytest.mark.parametrize("p", [[True, 2], [-1, 0], [1920, 4], [3, 1080], "(45,6)", [3, 2, 1]])
def test_reject_bad_point(p):
    with pytest.raises(ValueError):
        c.check(p, [1920, 1080])


def test_false_refusal_not_a_misclick():
    target = dict(box_type="bbox", box_coordinates=[10, 20, 5, 10])
    absent = dict(box_type="refusal")
    assert c.classify(target, "refuse") == "false_refusal"
    assert c.classify(absent, "refuse") == "refused"
    for case in (target, absent):
        assert c.classify(case, [0, 0]) == "misclick"
        assert c.classify(case, None) == "abstain"


def test_fingerprint_binds_full_boxes_and_text():
    line = dict(box=[5, 5, 15, 15], text="Select", confidence=0.91)
    signature = c.signature({"a": [line], "b": []})
    assert signature == c.signature({"b": [], "a": [line]})
    for change in (dict(box=[4, 4, 16, 16]), dict(text="Cancel"), dict(confidence=0.96)):
        assert signature != c.signature({"a": [line | change], "b": []})


def test_evidence_allows_git_eol_conversions_only():
    raw = b'{"a":1}\r\n{"b":2}\r\n'
    lf = raw.replace(b"\r\n", b"\n")
    assert c.matches(lf, c.digest(raw))
    assert c.matches(raw, c.digest(lf))
    assert not c.matches(raw.replace(b"1", b"3"), c.digest(lf))
    assert not c.matches(lf[:-1], c.digest(raw))
