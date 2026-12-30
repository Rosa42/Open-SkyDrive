"""Same local Pro, same synthetic observations, independent cache per trial. No input device."""

from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from threading import local
from time import sleep, process_time_ns
from unittest.mock import patch

import cv2
from freefall.decide import get_decider
import agent
from test_copy_observation import scene
from test_field_projection_memory import example
from test_edit_successor import Surface

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]


def fingerprint():
    paths = [
        HERE / "compare.py",
        HERE / "PLAN.md",
        BASE / "src/freefall/decide/sonic.py",
        BASE / "src/freefall/perception/decision_memory.py",
    ]
    paths.extend(
        BASE / "benchmarks/semantic_perception" / name
        for name in (
            "agent.py",
            "field_transfer.py",
            "edit_steps.py",
            "slot_actions.py",
            "copy_observation.py",
            "test_copy_observation.py",
            "test_edit_successor.py",
            "test_field_projection_memory.py",
        )
    )
    return {p.relative_to(BASE).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


class Trace:
    """Measure actual backbone work in each lane. Never log model input text."""

    def __init__(self, model):
        self.model = model
        self.results = []
        self.local = local()
        self.calls = Counter()
        self.embed = model._embed

    def count(self, inputs):
        self.calls[self.local.lane] += 1
        return self.embed(inputs)

    def prepare(self, *args, **kwargs):
        self.local.lane = "prepare"
        return self.model.prepare(*args, **kwargs)

    def choose(self, prompt, menu):
        self.local.lane = "choose"
        old = self.calls["choose"]
        data = json.dumps([prompt, list(menu.items())], ensure_ascii=False).encode()
        answer = self.model.choose(prompt, menu)
        self.results.append(
            dict(
                question=sha256(data).hexdigest(),
                choice=answer.choice,
                review=answer.needs_review,
                confidence=answer.confidence,
                chosen_backbone=self.calls["choose"] - old,
                ms=round(answer.latency_ms, 3),
            )
        )
        return answer


def frame(c, n, *, completed=False, changed=False):
    state, fields, grid, image = scene(n, fault="source_value" if changed else "")
    ms = agent.now()
    state.update(ms=ms, expires_ms=ms + 150)
    grid["source"]["ms"] = ms
    for obj in state["objects"]:
        obj["evidence"]["text"]["ms"] = ms
    if completed:
        cell = fields["Fir", "Size"]
        l, t, _, _ = cell["box"]
        cell.update(text="27", text_ids=[32], entry=False, ink=True)
        cv2.putText(image, "27", (l + 9, t + 21), 0, 0.5, (220, 211, 200), 1)
        state["objects"].append(
            dict(
                id=32,
                text="27",
                box=[l + 7, t + 5, l + 56, t + 24],
                status="observed",
                evidence=dict(text=dict(seq=n, ms=ms)),
            )
        )
    c.latest = state
    c._begin_frame(state)
    with patch.object(agent.field_transfer, "analyze_table", return_value=grid):
        return c._fields(image, state, None)


def read_edit(c, surface, n):
    t = agent.now()
    state = dict(stream="window", epoch=1, seq=n, ms=t, expires_ms=t + 150)
    c.latest = state
    c._begin_frame(state)
    actual = surface.tick(n)
    with patch.object(c.edits, "observe", return_value=actual):
        return c._edit(None, state)


def wait_to(start, delay):
    sleep(max(0, (start + delay - agent.now()) / 1000))


def trial(model, scenario, advance, enabled):
    trace = Trace(model)
    if scenario == "edit":
        surface = Surface()
        voice = surface.voice
    else:
        form, voice = example(forecast=enabled)
    c = agent.Controller("local", None, trace, voice, speculate=enabled)
    latencies = []
    actions = []

    def complete(channel, start):
        c.jobs[channel][0].result(timeout=10)
        latencies.append(round(agent.now() - start, 3))

    started = agent.now()
    cpu = process_time_ns()
    with patch.object(model, "_embed", side_effect=trace.count):
        try:
            if scenario == "edit":
                c.edits = surface.edits
                c.edits.forecast_enabled = enabled
                assert not read_edit(c, surface, 1)
                wait_to(started, advance)
                start = agent.now()
                assert not read_edit(c, surface, 2)
                complete("edit", start)
                edit = read_edit(c, surface, 3)
                if edit:
                    actions.append((edit["op"], edit["role"]))
                    c.receipt(edit, sent=False)
            else:
                c.fields = form
                assert not frame(c, 3)
                wait_to(started, advance)
                if scenario == "interrupt":
                    voice.update([dict(kind="onset", utterance_id=2, revision=1, end_ms=agent.now())])
                    assert not frame(c, 4)
                    voice.update([dict(kind="final", utterance_id=2, revision=2, text="", end_ms=agent.now())])
                    c.latest = dict(c.latest, ms=agent.now(), seq=5)
                    c._begin_frame(c.latest)
                    assert not c.jobs.get("field")
                    for n in (6, 7, 8):
                        assert not frame(c, n)
                        assert not c.jobs.get("field")
                else:
                    changed = scenario == "changed"
                    if changed:
                        assert not frame(c, 4, changed=True)
                    start = agent.now()
                    n = 4 + int(changed)
                    assert not frame(c, n, changed=changed)
                    complete("field", start)
                    command = frame(c, n + 1, changed=changed)
                    if command:
                        actions.append((command["row"], command["value"]))
                        t = agent.now()
                        c.receipt(command, sent=scenario == "form")
                        if scenario == "form":
                            assert not frame(c, n + 2, completed=True)
                            wait_to(t, advance)
                            start = agent.now()
                            assert not frame(c, n + 3, completed=True)
                            complete("field", start)
                            command = frame(c, n + 4, completed=True)
                            if command:
                                actions.append((command["row"], command["value"]))
                                c.receipt(command, sent=False)
        finally:
            c.close()
    return dict(
        mode="on" if enabled else "off",
        scenario=scenario,
        lead_ms=advance,
        decisions=trace.results,
        actions=actions,
        latency_ms=latencies,
        calls=trace.calls,
        stats=c.memory.stats if enabled else {},
        cpu_ms=round((process_time_ns() - cpu) / 1e6, 2),
        wall_ms=round(agent.now() - started, 2),
    )


def jobs():
    for rep in range(3):
        for i, name in enumerate(("form", "edit", "changed", "interrupt")):
            for j, lead in enumerate((40, 180, 280)):
                for enabled in (False, True) if (rep + i + j) % 2 else (True, False):
                    yield rep, name, lead, enabled


def run(path):
    if path.exists():
        raise FileExistsError(path)
    cv2.setNumThreads(1)
    model = get_decider("sonic:pro")
    lock = fingerprint()
    log = []
    for rep, name, lead, enabled in jobs():
        with model.embedding_session():
            row = trial(model, name, lead, enabled)
            log.append(dict(rep=rep, **row))
    assert lock == fingerprint()
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(dict(sources=lock, log=log), out, ensure_ascii=False, allow_nan=False, indent=1)
        out.write("\n")


def verify(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    assert obj["sources"] == fingerprint()
    rows = obj["log"]
    for job, row in zip(jobs(), rows, strict=True):
        assert job == (row["rep"], row["scenario"], row["lead_ms"], row["mode"] == "on")
        assert len(row["decisions"]) == len(row["latency_ms"])
        assert row["calls"].get("choose", 0) == sum(r["chosen_backbone"] for r in row["decisions"])
        if row["scenario"] == "interrupt":
            assert not row["decisions"] and not row["actions"]
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["actions"] == b["actions"]
        for l, r in zip(a["decisions"], b["decisions"], strict=True):
            assert all(l[k] == r[k] for k in ("question", "choice", "review", "confidence"))
    for name in ("form", "edit", "changed", "interrupt"):
        for mode in ("off", "on"):
            group = [r for r in rows if (r["scenario"], r["mode"]) == (name, mode)]

            def pct(v):
                return [round(sorted(v)[ceil(len(v) * k) - 1], 2) for k in (0.5, 0.95)] if v else []

            print(
                name,
                mode,
                len(group),
                pct([t for r in group for t in r["latency_ms"]]),
                pct([r["cpu_ms"] for r in group]),
                sum(len(r["actions"]) for r in group),
                sum((Counter(r["calls"]) for r in group), Counter()),
            )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3 or sys.argv[1] not in ("run", "verify"):
        raise SystemExit("compare.py run|verify file.json")
    target = Path(sys.argv[2])
    if sys.argv[1] == "run":
        run(target)
    verify(target)
