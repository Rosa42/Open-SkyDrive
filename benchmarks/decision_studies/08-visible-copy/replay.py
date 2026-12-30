"""Two-row local model replay. Only the idle time between API calls comes from the measured host."""

import json
from pathlib import Path
import sys
from time import perf_counter, sleep, process_time_ns
from unittest.mock import patch
from math import ceil
from collections import Counter
from hashlib import sha256

import agent
import compare
from action_trace import Transport
from test_copy_observation import scene
from test_field_projection_memory import example
from freefall.decide import get_decider

HERE = Path(__file__).resolve().parent


def fingerprint():
    source = compare.fingerprint()
    for f in (HERE / "replay.py", HERE / "windows.py", HERE / "intervals.json", HERE / "PLAN.md",
              HERE.parents[1] / "semantic_perception/action_trace.py"):
        source[f.relative_to(compare.BASE).as_posix()] = sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return source


def now():
    return perf_counter() * 1000


def read(c, seq, stamp, *, gap, changed=False):
    before = seq <= 3
    phase = 1 if before else 2 if seq == 4 and gap else 3
    state, _, grid, image = scene(phase, fault="source_value" if changed and not before else "")
    state.update(seq=seq, ms=stamp, expires_ms=stamp + 150, epoch=2 if gap and not before else 1)
    grid["source"].update(seq=seq, ms=stamp, epoch=state["epoch"])
    for obj in state["objects"]:
        obj["evidence"]["text"].update(seq=seq, ms=stamp)
    c.latest = state
    c._begin_frame(state)
    with patch.object(agent.field_transfer, "analyze_table", return_value=grid):
        return c._fields(image, state, None)


def trial(model, row, early, *, changed=False, realtime=True):
    trace = compare.Trace(model)
    form, voice = example()
    version = form.version
    origin = now()
    wall = origin
    cpu = process_time_ns()
    gap = row["gap"]
    results = []
    with patch.object(agent, "now", lambda: wall), patch.object(model, "_embed", side_effect=trace.count):
        c = agent.Controller("local", None, trace, voice, speculate=True)
        c.fields = form
        try:
            for n in (1, 2, 3):
                wall = origin + n * 100
                captured = wall
                command = read(c, n, captured, gap=gap)
                if "field" in c.jobs:
                    c.jobs["field"][0].result(timeout=15)
            assert command and command["row"] == "Oak"
            token = c.proposed["field"]["token"]
            transport = Transport()
            transport.propose(c, command)
            results.append([command["row"], command["value"]])
            wall += row["dispatch"]
            t0 = now()
            reserved = early and c.reserve_visible(command)
            submit_ms = round(now() - t0, 3)
            assert not form.sent and token not in form.verified
            if realtime:
                sleep(max(0, (row["receipt_low"] - row["dispatch"] - (now() - t0)) / 1000))
            wall = captured + row["receipt_low"]
            transport.receipt(c, command["op"], True)
            c.receipt(command, sent=True)
            assert token in form.sent and token not in form.verified
            if realtime:
                sleep(max(0, (row["next"] - row["dispatch"] - (now() - t0)) / 1000))
            ready = bool(reserved and c.memory._work and c.memory._work.done())
            wait = None
            for n in range(4, 10):
                wall = captured + row["next"] + (n - 4) * 100
                t = now()
                command = read(c, n, wall, gap=gap, changed=changed)
                if gap and n == 4:
                    assert not c.memory.recall("field", version, ("Fir", "Size"))
                    assert not c.field_choices
                if "field" in c.jobs:
                    c.jobs["field"][0].result(timeout=15)
                    wait = round(now() - t, 3)
                if command:
                    assert token in form.verified
                    assert (command["row"], command["value"]) == ("Fir", "28" if changed else "27")
                    transport.propose(c, command)
                    results.append([command["row"], command["value"]])
                    c.receipt(command, sent=False)
                    break
            assert wait is not None and len(results) == 2
        finally:
            c.close()
    assert len(trace.results) == 2
    return dict(early=early, changed=changed, reserved=reserved, ready_at_next=ready, submit_ms=submit_ms,
                wait_ms=wait, actions=results, decisions=trace.results, calls=trace.calls, stats=c.memory.stats,
                cpu_ms=round((process_time_ns() - cpu) / 1e6, 2))


def schedule():
    rows = json.loads((HERE / "intervals.json").read_text())["windows"]
    for i, row in enumerate(rows):
        for early in (True, False) if i % 2 else (False, True):
            yield i, row, early, False
    for i in (0, 1, 2):
        for early in (True, False):
            yield i, rows[i], early, True


def run(target):
    if target.exists():
        raise FileExistsError(target)
    model = get_decider("sonic:pro")
    sources = fingerprint()
    data = []
    for i, row, early, changed in schedule():
        with model.embedding_session():
            data.append(dict(index=i, **trial(model, row, early, changed=changed)))
    assert sources == fingerprint()
    with target.open("x", encoding="utf8", newline="\n") as f:
        json.dump(dict(sources=sources, log=data), f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write("\n")


def verify(target):
    raw = json.loads(target.read_text(encoding="utf8"))
    assert raw["sources"] == fingerprint()
    data = raw["log"]
    for (i, row, early, changed), trial_row in zip(schedule(), data, strict=True):
        assert (i, early, changed) == (trial_row["index"], trial_row["early"], trial_row["changed"])
        assert len(trial_row["decisions"]) == 2
        assert trial_row["actions"] == [["Oak", "8"], ["Fir", "28" if changed else "27"]]
        assert not trial_row["reserved"] or early and row["dispatch"] <= 145
    for a, b in zip(data[::2], data[1::2], strict=True):
        for x, y in zip(a["decisions"], b["decisions"], strict=True):
            assert all(x[k] == y[k] for k in ("question", "choice", "confidence", "review"))
    for changed in (False, True):
        for mode in (False, True):
            g = [r for r in data if r["early"] == mode and r["changed"] == changed]

            def pct(key, g=g):
                return [sorted(r[key] for r in g)[ceil(p * len(g)) - 1] for p in (0.5, 0.95)]

            print(changed, mode, len(g), sum(r["reserved"] for r in g), sum(r["ready_at_next"] for r in g),
                  pct("submit_ms"), pct("wait_ms"), pct("cpu_ms"), sum(r["wait_ms"] <= 150 for r in g),
                  Counter(r["decisions"][1]["chosen_backbone"] for r in g))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3 or sys.argv[1] not in ("run", "verify"):
        raise SystemExit("replay.py run|verify PATH")
    file = Path(sys.argv[2])
    if sys.argv[1] == "run":
        run(file)
    verify(file)
