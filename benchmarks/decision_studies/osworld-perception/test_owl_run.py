from PIL import Image

import pytest

import owl_run as study


def test_repeat_protected_and_timeout(tmp_path):
    picture = Image.new("RGB", (400, 280))
    calls = []

    def broken(payload):
        calls.append(payload["messages"][-1]["content"][1]["text"])
        raise TimeoutError

    with pytest.raises(TimeoutError):
        study.query(broken, picture, "Find a control")
    assert calls == ["Find a control"]


def test_aggregate_and_errors():
    rows = [
        dict(id="a", kind="bbox", status="ok", result="correct", reference="wrong", raw=False, ms=500),
        dict(id="b", kind="polygon", status="invalid", result="abstain", reference="correct", raw=True, ms=200),
        dict(id="c", kind="refusal", status="ok", result="wrong", reference="abstain", raw=None, ms=100),
        dict(id="d", kind="refusal", status="ok", result="refused", reference="wrong", raw=None, ms=20),
    ]
    scored = study.summary(rows)
    assert scored["absent"] == {"wrong": 1, "refused": 1}
    assert scored["target"] == {"correct": 1, "abstain": 1}
    assert scored["gained"] == scored["lost"] == scored["outside_raw"] == scored["invalid"] == 1
    with pytest.raises(ValueError):
        study.summary(rows + [rows[0]])
