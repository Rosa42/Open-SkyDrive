from copy import deepcopy
from io import BytesIO
import json
from time import perf_counter

from PIL import Image
import pytest

from recovery import Recovery, NAVIGATION
from owl_policy import LITE_KEYS
from route_hint import Route


def frame(level):
    buf = BytesIO()
    Image.new("RGB", (1920, 1080), (level, 20, 10)).save(buf, format="PNG")
    return buf.getvalue()


A, B, C, D = map(frame, (0, 40, 80, 120))
X = dict(action="left_click", coordinate=[100, 200])
Y = dict(action="left_click", coordinate=[800, 700])
T = dict(action="type", text="private sample")
KEY = dict(action="key", key="ctrl+f")
WAIT = dict(action="wait")
DONE = dict(action="done")
HINT = dict(milestones=["Search"], shortcut=KEY["key"], success="Visible")
STOP = dict(action="terminate")


def run(views, choices, *, cls=Recovery, clock=perf_counter):
    calls = []
    it = iter(choices)

    def vision(body):
        calls.append(deepcopy(body))
        reply = next(it)
        if callable(reply):
            reply = reply()
        return dict(choices=[dict(finish_reason="stop", message=dict(content=json.dumps(reply)))])

    policy = cls(lambda *_: HINT, lambda: vision, lite=True, clock=clock)
    moves = []
    for view in views:
        moves.append(policy("private goal", view, list(moves)))
    return policy, moves, calls


def test_alternation_needs_matching_targets_and_one_new_visual_choice():
    p, moves, calls = run([A, B, A, B], [X, Y, X, Y, KEY])
    assert [m["action"] for m in moves] == ["click"] * 3 + ["key"]
    assert len(calls) == 5
    last = p.trace.events[-1]
    assert last["source"] == "navigation" and last["proposed"] == "left_click"
    assert last["selected"] == "key" and last["pairs"] == "same"
    assert last["recovery"]["reason"] == "cycle" and last["recovery"]["used_hint"]
    assert last["recovery"]["extra_ms"] >= 0
    payload = calls[-1]
    assert payload["messages"][1]["content"][0] == calls[-2]["messages"][1]["content"][0]
    data = json.loads(payload["messages"][1]["content"][1]["text"])
    assert data["goal"] == "private goal" and data["available_keys"] == list(NAVIGATION)
    assert set(NAVIGATION) < set(LITE_KEYS)
    schema = payload["response_format"]["json_schema"]["schema"]["oneOf"]
    assert {v["properties"]["action"]["enum"][0] for v in schema} == {"key", "wait", "done"}
    assert all(k not in json.dumps(p.trace.events) for k in ("private", "coordinate", "ctrl+f", "Search"))


@pytest.mark.parametrize("views,choices,pairs", [
    ([A,B,A], [X,Y,X], None),
    ([A,B,C,D], [X,Y,X,Y], None),
    ([A,B,A,B], [X,Y,Y,Y], "different"),
    ([A,B,A,B], [X,Y,X,dict(Y, coordinate=[801,700])], "near"),
    ([A,B,A,B], [X,Y,X,KEY], None),
    ([A,B,A,B], [X,Y,X,DONE], None),
])
def test_unrelated_decisions_match_baseline(views, choices, pairs):
    p, moves, calls = run(views, choices)
    _, original, prompts = run(views, choices, cls=Route)
    assert (moves, calls) == (original, prompts)
    assert p.trace.events[-1].get("pairs") == pairs


def test_one_recovery_only_and_no_blind_hint():
    p, moves, calls = run([A,B,A,B,B,A,B,A], [X,Y,X,Y,WAIT,X,Y,X,Y])
    assert len(calls) == 9 and moves[3] == {"action": "screenshot"} and moves[-1] == STOP
    assert p.trace.events[-1]["source"] == "recovery_stop"
    assert not p.trace.events[3]["recovery"]["used_hint"]


def test_text_first_gets_observation_then_navigation_then_cannot_be_replayed():
    p, moves, calls = run([A,A,A,C], [T,T,T,KEY,T])
    assert [m["action"] for m in moves] == ["type","screenshot","key","terminate"]
    assert p.trace.events[1]["source"] == "repeat_guard"
    assert p.trace.events[2]["recovery"]["reason"] == "text"
    assert p.trace.events[3]["source"] == "recovery_stop"
    assert "private" not in json.dumps(p.trace.events) and len(calls) == 5


def test_delayed_change_after_first_veto_is_not_permission_to_resend():
    p, moves, calls = run([A,A,C], [T,T,T,KEY])
    assert [m["action"] for m in moves] == ["type","screenshot","key"]
    assert p.trace.events[2]["recovery"]["reason"] == "text"


def test_expiry_on_last_clock_check_does_not_publish_an_undelivered_selection():
    def clock():
        return 105 if p.trace.events else 0

    p, moves, calls = run([], [KEY], clock=clock)
    with pytest.raises(TimeoutError):
        p("private goal", A, moves)
    assert len(calls) == 1 and p.trace.events == []


@pytest.mark.parametrize("unsafe", [T, X, dict(action="key", key="ctrl+s"), dict(action="key", key="enter"),
                                     dict(action="key", key="ctrl+alt+t"), dict(DONE, text="x")])
def test_reselection_cannot_expand_access_or_repeat_input(unsafe):
    p, moves, calls = run([A,A], [T,T,T,unsafe])
    with pytest.raises(ValueError):
        p("private goal", A, moves)
    assert len(p.trace.events) == 2 and len(calls) == 4
    with pytest.raises(ValueError):
        p("private goal", A, moves)
    assert len(calls) == 4


def test_cumulative_deadline_covers_both_inferences():
    now = [0]

    def late():
        now[0] += 55
        return KEY

    def repeat():
        now[0] += 50
        return T

    p, moves, calls = run([A,A], [T,T,repeat,late], clock=lambda: now[0])
    with pytest.raises(TimeoutError):
        p("private goal", A, moves)
    assert len(calls) == 4 and len(p.trace.events) == 2


def test_history_fork_or_reuse_refused_before_another_request():
    p, moves, calls = run([A,B], [X,Y])
    moves[0]["coordinate"][0] = 300
    with pytest.raises(ValueError):
        p("private goal", A, moves)
    assert len(calls) == 2
    p, moves, calls = run([A], [DONE])
    with pytest.raises(ValueError):
        p("private goal", A, [])
    assert len(calls) == 1
    p, moves, calls = run([A] * 8, [WAIT] * 8)
    with pytest.raises(ValueError):
        p("private goal", A, moves)
    assert len(calls) == 8
