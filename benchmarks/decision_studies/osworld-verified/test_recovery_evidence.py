"""Check the paired, sanitized reports without loading models, desktops or a private lab."""

from hashlib import sha256
import json
from pathlib import Path

import pytest


def evidence(arm):
    folder = Path(__file__).with_name("contrast-evidence") / arm
    summary = json.loads((folder / "summary.json").read_bytes())
    data = (folder / "trials.jsonl").read_bytes()
    assert sha256(data).hexdigest() == summary["trials_sha256"]
    rows = [json.loads(line) for line in data.splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == summary["rows"]
    return summary, rows


@pytest.mark.parametrize("suffix", ["-L0", "-L1"])
def test_unchanged_lower_tiers(suffix):
    ignored = {"ocr_ms", "choose_ms", "core_ms", "jpeg_core_ms"}
    left, before = evidence("route3" + suffix)
    right, after = evidence("recover" + suffix)
    for key in ("tier", "source", "cohort", "arena_reference", "policy"):
        assert left.get(key) == right.get(key)
    for old, new in zip(before, after, strict=True):
        assert {k: v for k, v in old.items() if k not in ignored} == {
            k: v for k, v in new.items() if k not in ignored
        }


def test_same_lite_inputs_and_complete_calibrated_scores():
    left, before = evidence("route3")
    right, after = evidence("recover")
    for key in ("cohort", "catalog_sha256", "source", "upstream", "model_revision", "planner_sha256"):
        assert left[key] == right[key]
    assert left["max_steps"] == right["max_steps"] == 8
    assert left["route"] and right["route"] and not left.get("recover") and right["recover"]
    assert [r["id"] for r in before] == [r["id"] for r in after]
    for summary, rows in ((left, before), (right, after)):
        assert not summary["dry_run"] and not summary["feedback"]
        assert summary["metrics"]["scored"] == summary["metrics"]["scheduled"] == len(rows) == 2
        assert summary["metrics"]["complete_mean"] == sum(r["reward"] for r in rows) / 2
        for row in rows:
            assert row["status"] == "scored"
            episodes = row["episodes"]
            assert [r["mode"] for r in episodes] == ["noop", "oracle", "agent"]
            assert [r["reward"] for r in episodes] == [0, 1, row["reward"]]
            assert all(r["status"] == "ok" and "cleanup_error" not in r for r in episodes)
            check_sequence(row["decisions"], episodes[-1]["actions"])


def check_sequence(events, actions):
    assert 1 <= len(events) == len(actions) <= 8
    kinds = {"left_click": "click", "wait": "screenshot", "done": "terminate"}
    assert sum(e["source"] == "navigation" for e in events) <= 1
    for i, (step, event) in enumerate(zip(actions, events, strict=True)):
        chosen = event["selected"]
        assert kinds.get(chosen, chosen) == step["kind"]
        assert (event["next_view"] is None) == (i == len(actions) - 1)
        assert set(event) <= {"proposed", "selected", "source", "next_view", "recovery", "reason", "pairs"}
        if event["source"] == "navigation":
            extra = event["recovery"]
            assert set(extra) == {"extra_ms", "used_hint", "reason"}
            assert 0 <= extra["extra_ms"] <= step["decision_ms"]
            assert chosen in ("key", "done", "wait")
            if extra["reason"] == "cycle":
                assert i >= 3 and events[i-1]["next_view"]["alternating_frames"]
                assert event["pairs"] == "same" and event["proposed"] == "left_click"
                assert all(e["selected"] == "left_click" for e in events[i-3:i])
            else:
                assert extra["reason"] == "text" and event["proposed"] == "type"
                assert any(e["proposed"] == "type" and e["source"] == "repeat_guard" for e in events[:i])
        elif event["source"] == "recovery_stop":
            assert chosen == "done" and any(e["source"] == "navigation" for e in events[:i])
        else:
            assert event["source"] == ("model" if event["proposed"] == chosen else "repeat_guard")
