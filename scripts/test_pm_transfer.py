"""Independent, never rehearsed chains. No model or desktop."""

from pathlib import Path
import json
from itertools import permutations
import pytest
from benchmarks.procedural_memory import transfer as t


def test_holdout_has_new_goals_and_no_training_chains():
    rows = t.manifest()
    assert len(rows) == 24 == len({r.jobs for r in rows})
    assert {r.jobs for r in rows}.issubset(set(permutations(t.b.JOBS, 3)))
    assert all(r.layout >= 300 for r in rows)
    assert len({r.value for r in rows}) == 24
    assert all(r.value not in c.values for r in rows for c in t.b.cases())


def test_reference_must_be_the_actual_confirmed_previous_receipt():
    submit = t.stage_input(t.manifest()[0], 1, "r001")
    assert submit.values[0].endswith("r001")
    with pytest.raises(ValueError):
        t.stage_input(t.manifest()[0], 1, None)
    assert t.stage_input(t.manifest()[0], 1, "r002").values != submit.values


def test_reports_are_replayed_from_receipts():
    path = Path(t.__file__).parent / "results" / "transfer.json"
    data = json.loads(path.read_text(encoding="utf8"))
    assert t.summarize(data["runs"]) == data["summary"]
    assert data["summary"]["eligible"]
    data["runs"][0]["stages"][0]["effect_matches"] = False
    data["runs"][0]["stages"][0]["success"] = True
    with pytest.raises(ValueError):
        t.summarize(data["runs"])
