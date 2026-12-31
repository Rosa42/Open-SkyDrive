"""Only bounded, past observations. No scorer, dispatcher, retries or screenshot storage."""

GUIDANCE = """
Progress lists what was observed after recent inputs, oldest first. The step budget includes this decision.
An unchanged or small display change may be only the pointer. A changed display does not prove success.
If an input had no visible effect or a repeat was blocked, check focus and choose a different visible
route or relevant shortcut. Never repeat a submission because its effect is unclear. Verify the goal
against this screenshot. Stop if further input is unsafe."""


def view(event):
    stats = event["next_view"]
    out = dict(action=event["selected"], repeat_blocked=event["source"] == "repeat_guard")
    if stats is None:
        return dict(out, display="unobserved")
    count = stats["changed"]
    out["display"] = "unchanged" if not count else "small" if count <= 1024 else "changed"
    out["changed_pixels"] = count
    if "near_click" in stats:
        out["near_click_changed"] = stats["near_click"]
    return out


def progress(events, limit):
    if type(limit) is not int or not len(events) < limit <= 30:
        raise ValueError("invalid or exhausted step budget")
    return dict(steps_left_including_now=limit - len(events), recent=[view(e) for e in events[-3:]])
