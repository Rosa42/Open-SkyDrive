"""No-guest regression checks for the screen-conditioned decision experiment."""

import json
from pathlib import Path

from screen_facts import summarize
from test_recovery_evidence import evidence

HERE = Path(__file__).resolve().parent


def test_unique_frames_and_hidden_focus_controls():
    blind = json.loads((HERE / "blind-results.json").read_bytes())
    unique = {r["digest"]: r for r in blind["rows"]}
    assert len(unique) == len(blind["ms"]) == blind["distinct"] == 14
    assert summarize(unique.values()) == blind["scores"]
    for dark in (False, True):
        rows = {r["state"]: r for r in blind["rows"] if r["dark"] is dark}
        for name in ("hidden0", "hidden1"):
            assert rows[name]["digest"] == rows["idle"]["digest"]
            assert rows[name]["result"] == rows["idle"]["result"]
    pairs = json.loads((HERE / "delta-results.json").read_bytes())
    assert {r["digest"] for r in pairs["drawings"]["rows"]} == set(unique)
    assert not set(unique).intersection(r["digest"] for r in pairs["browser"]["rows"])
    for key in ("drawings", "browser"):
        rows = pairs[key]["rows"]
        assert len(rows) == 14
        targets = [r for r in rows if r["expected"]["field"]]
        neutral = [r for r in rows if not r["expected"]["field"]]
        headings = [r for r in rows if r["expected"]["heading"]]
        assert len(targets) == len(headings) == 4 and len(neutral) == 10
        assert all(r["label"] == r["expected"]["field"] for r in targets)
        assert all(r["label"] is None for r in neutral)
        assert all(r["target"] == "appeared" and r["expected"]["heading"] in r["new"] for r in headings)


def test_paired_screen_conditioned_run():
    left, prior = evidence("recover")
    right, rows = evidence("visible")
    assert right["visible"] and not right["route"] and not right["recover"] and not right["feedback"]
    assert [r["id"] for r in rows] == [r["id"] for r in prior]
    for key in ("source", "upstream", "catalog_sha256", "cohort", "model_revision", "planner_sha256", "max_steps"):
        assert left[key] == right[key]
    for row in rows:
        assert [e["mode"] for e in row["episodes"]] == ["noop", "oracle", "agent"]
        assert [e["reward"] for e in row["episodes"]] == [0, 1, row["reward"]]
        assert all(e["status"] == "ok" and "cleanup_error" not in e for e in row["episodes"][:2])
        actions = row["episodes"][-1]["actions"]
        events = row["decisions"]
        assert len(actions) == len(events) <= 8
        if row["status"] == "scored":
            assert row["episodes"][-1]["status"] == "ok" and "cleanup_error" not in row["episodes"][-1]
        else:
            assert row["reward"] is None
        for i, (event, step) in enumerate(zip(events, actions, strict=True)):
            assert set(event) == set(
                "route selected source proposed forecast labels focus added readback next_view read_ms plan_ms".split()
            )
            assert (event["readback"] == "unspecified") == (i == 0 or not events[i - 1]["forecast"])
            assert 0 <= event["added"] <= event["labels"] <= 48
            actual = event["selected"]
            assert {"left_click": "click", "wait": "screenshot", "done": "terminate"}.get(actual, actual) == step[
                "kind"
            ]
            if actual == "type":
                assert event["focus"] and event["route"] == "type"
            if event["source"] != "model":
                assert not event["forecast"] and actual in {"wait", "done"}
    count = sum(r["status"] == "scored" for r in rows)
    assert right["metrics"]["scored"] == count
    if count == 2:
        assert right["metrics"]["complete_mean"] == sum(r["reward"] for r in rows) / 2
    else:
        assert right["metrics"]["complete_mean"] is None
    for suffix in ("-L0", "-L1"):
        _, a = evidence("recover" + suffix)
        _, b = evidence("visible" + suffix)
        omit = {"ocr_ms", "choose_ms", "core_ms", "jpeg_core_ms"}
        for x, y in zip(a, b, strict=True):
            assert {k: v for k, v in x.items() if k not in omit} == {k: v for k, v in y.items() if k not in omit}
