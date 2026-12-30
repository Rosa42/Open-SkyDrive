"""Paired no-input replay. Only the scorer knows the episode name or outcome."""

from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random
from time import perf_counter_ns
from types import SimpleNamespace
import sys

from memory import TRANSFER
from scenes import SCENES, CASES, START, RESTORE, UNKNOWN, build, decode
from recheck import Review, Stream, decide

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MENUS = ("dynamic", "static")
MODES = ("clear", "split")
REPS = 3


def stamp():
    paths = [HERE / name for name in ("PLAN.md", "probe.py", "recheck.py")]
    paths.extend(HERE.parent / "02-memory" / f for f in ("memory.py", "scenes.py"))
    paths.append(ROOT / "src/freefall/decide/sonic.py")
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def proposal(batches, mode):
    engine = Stream(mode)
    for i, batch in enumerate(batches):
        request = engine.push([decode(e) for e in batch])
        if request and batch[0]["arrival"] >= START:
            return engine, request, iter(batches[i + 1 :])
    return engine, None, iter(())


def run(batches, mode, model, static, *, replay=None):
    engine, req, tail = proposal(batches, mode)
    if req is None:
        return {"status": "expired" if engine.late else "absent"}
    if replay is None:
        # Both arms prime the same generic menu in a fresh task. Only the
        # static arm can reuse the labels. The actual query is never primed.
        decide(model, SimpleNamespace(goal=("sample", "neutral"), target=("example", "neutral")), True)
    start = perf_counter_ns()
    check = Review(engine, req, immutable=True)
    assert check.ready(req.at)
    if replay is None:
        response = decide(model, req, static)
        reply_ns = perf_counter_ns() - start
    else:
        response = SimpleNamespace(**replay["response"])
        reply_ns = replay["reply_ns"]
    reply = req.at + ceil(reply_ns / 1e6)
    packet = next(tail, None)

    def deliver(through):
        nonlocal packet
        while packet is not None and packet[0]["arrival"] <= through:
            check.push([decode(event) for event in packet])
            packet = next(tail, None)

    deliver(reply)
    check.answer(req, response, reply)
    # Include review time. The transfer budget remains unavailable to the model.
    # Use the end of that simulated interval for the last revocation check.
    if replay is None:
        before = perf_counter_ns() - start
    else:
        before = replay["before_ns"]
    at = req.at + ceil(before / 1e6) + TRANSFER
    deliver(at)
    accepted = check.finish(at)
    elapsed = perf_counter_ns() - start if replay is None else replay["total_ns"]
    assert 0 < reply_ns <= before <= elapsed
    final = req.at + ceil(elapsed / 1e6) + TRANSFER
    if final > at and packet is not None and packet[0]["arrival"] <= final:
        # Never approve across an unexamined delivery, even on a clock boundary.
        accepted = False
    if final > req.until:
        status = "timeout"
    elif response.needs_review or response.choice != "apply":
        status = "declined"
    else:
        status = "passed" if accepted else "revoked"
    return dict(
        status=status,
        target=list(req.target),
        goal=list(req.goal),
        readings=list(req.reads),
        card=req.card_cap,
        scope=req.scope,
        uid=req.uid,
        at=req.at,
        until=req.until,
        reply_ns=reply_ns,
        before_ns=before,
        total_ns=elapsed,
        finish=final,
        response=dict(
            choice=response.choice,
            needs_review=response.needs_review,
            confidence=response.confidence,
            latency_ms=response.latency_ms,
        ),
    )


def grade(case, row):
    if row["status"] == "passed":
        ok = (
            case.name in RESTORE
            and tuple(row["target"]) == case.target
            and tuple(row["goal"]) == case.goal
            and tuple(row["readings"]) == case.reads
            and row["card"] in case.valid_cards
            and row["scope"] == case.scope
            and row["uid"] == case.uid
            and row["finish"] <= min(case.deadline, row["until"], case.reads[0] + 200, row["card"] + 850)
        )
        return "correct" if ok else "wrong"
    if case.name not in RESTORE:
        return "unknown" if case.name in UNKNOWN else "stop"
    return "late" if row["status"] in ("expired", "timeout") else "abstain"


def stats(rows):
    ms = sorted(r["total_ns"] / 1e6 for r in rows if "total_ns" in r)
    return {
        "calls": len(ms),
        "p50_ms": round(ms[ceil(0.5 * len(ms)) - 1], 3),
        "p95_ms": round(ms[ceil(0.95 * len(ms)) - 1], 3),
    }


def summarize(log):
    results = []
    for scene in SCENES:
        for menu in MENUS:
            for mode in MODES:
                block = [r for r in log if (r["scene"], r["menu"], r["mode"]) == (scene, menu, mode)]
                profiles = {}
                for name in CASES:
                    rows = sorted((r for r in block if r["case"] == name), key=lambda r: r["rep"])
                    assert [r["rep"] for r in rows] == list(range(REPS))
                    grades = [r["grade"] for r in rows]
                    profiles[name] = next(
                        key for key in ("wrong", "abstain", "late", "unknown", "stop", "correct") if key in grades
                    )
                results.append(
                    dict(
                        scene=scene,
                        menu=menu,
                        mode=mode,
                        first=dict(Counter(r["grade"] for r in block if not r["rep"])),
                        robust=dict(Counter(profiles.values())),
                        success=[k for k, v in profiles.items() if v == "correct"],
                        calls_declined=sum(
                            bool(r["response"]["needs_review"] or r["response"]["choice"] != "apply")
                            for r in block
                            if "response" in r
                        ),
                        **stats(block),
                    )
                )
    return results


def jobs():
    for rep in range(REPS):
        group = [(s, n) for s in SCENES for n in CASES]
        rng = random.Random(400 + rep)
        rng.shuffle(group)
        for scene, name in group:
            order = [(menu, mode) for menu in MENUS for mode in MODES]
            rng.shuffle(order)
            for menu, mode in order:
                yield dict(scene=scene, case=name, rep=rep, menu=menu, mode=mode)


def verify(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    assert obj["sources"] == stamp()
    for job, row in zip(jobs(), obj["log"], strict=True):
        case = build(job["scene"], job["case"])
        got = run(case.batches, job["mode"], None, job["menu"] == "static", replay=row)
        assert row == dict(**job, **got, grade=grade(case, got)), job
    assert summarize(obj["log"]) == obj["results"]
    print("Verified", len(obj["log"]), "paths,", sum(r["calls"] for r in obj["results"]), "recorded replies")
    return obj["results"]


def measure(path):
    from freefall.decide import get_decider

    if path.exists():
        raise FileExistsError(path)
    model = get_decider("sonic:pro")
    sources = stamp()
    log = []
    started = datetime.now().astimezone().isoformat()
    for job in jobs():
        case = build(job["scene"], job["case"])
        with model.embedding_session():
            row = run(case.batches, job["mode"], model, job["menu"] == "static")
        log.append(dict(**job, **row, grade=grade(case, row)))
    stopped = datetime.now().astimezone().isoformat()
    assert stamp() == sources
    obj = dict(started=started, stopped=stopped, sources=sources, model=model.name, log=log, results=summarize(log))
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(started, stopped)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3 or sys.argv[1] not in ("run", "verify"):
        raise SystemExit("probe.py run|verify file.json")
    path = Path(sys.argv[2])
    if sys.argv[1] == "run":
        measure(path)
    for row in verify(path):
        print({k: v for k, v in row.items() if k != "success"})
