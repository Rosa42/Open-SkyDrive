"""Paired schedule projection using the local Pro embedding cache, no control."""

from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import probe
from memory import PROCESS, TRANSFER, CARD_TTL
from recheck import Review, Stream
from scenes import START, decode, build

MENU = {
    "apply": "Set the verified entry to the requested available value",
    "wait": "Wait if identity or permission is unclear",
}


def conditional(m):
    if m.conflict or m.listening or not m.card or not m.goal:
        return None
    uid, (alias, value) = m.goal
    source, cap, (edition, pairs) = m.card
    if (
        not edition
        or source != m.scope
        or m.last + PROCESS > min(cap + CARD_TTL, m.end)
        or uid != m.uid
        or len(dict(pairs)) != len(pairs)
        or len({v for _, v in pairs}) != len(pairs)
        or alias not in dict(pairs)
    ):
        return None
    who = dict(pairs)[alias]
    query = f"Set {alias} ({who}) to {value} only if two new readings confirm identity, availability and permission."
    return (source, uid, m.after, edition, tuple(sorted(pairs)), query)


def start_points(batches, mode):
    m = Stream(mode)
    points = []
    previous = None
    for batch in batches:
        req = m.push([decode(e) for e in batch])
        if m.last < START:
            continue
        key = conditional(m)
        if key and key != previous:
            points.append((m.last + PROCESS, key))
        previous = key
        if req:
            break
    return points


def clock(start, ready, enc, head, match=True):
    return max((start if match else ready) + enc, ready) + head


def measure(model, points, engine, req, key):
    # Independent cache for each stream, with only the common labels warm.
    model.choose("Prepare a choice menu.", MENU)
    costs = []
    for _, info in points:
        start = perf_counter_ns()
        with model._lock:
            model._encode([info[-1]], 383)
        costs.append(perf_counter_ns() - start)
    if not req:
        return dict(costs=costs)
    if key != points[-1][1]:
        raise RuntimeError("A different prompt requires a new measurement")
    start = perf_counter_ns()
    guard = Review(engine, req, immutable=True)
    assert guard.ready(req.at)
    answer = model.choose(key[-1], MENU)
    head = perf_counter_ns() - start
    guard.answer(req, answer, req.at)
    guard.finish(req.at + TRANSFER)
    full = perf_counter_ns() - start
    return dict(
        costs=costs,
        head=head,
        full=full,
        response=dict(
            choice=answer.choice,
            confidence=answer.confidence,
            needs_review=answer.needs_review,
            latency_ms=answer.latency_ms,
        ),
    )


def one(model, job, observed=None):
    c = build(job["scene"], job["case"])
    batches, mode = c.batches, job["mode"]
    points = start_points(batches, mode)
    engine, req, _ = probe.proposal(batches, mode)
    row = dict(**job, starts=[p[0] for p in points], ready=req.at if req else None)
    if points:
        key = conditional(engine) if req else None
        if req:
            assert key == points[-1][1] and points[-1][0] <= req.at
        if observed is None:
            with model.embedding_session():
                sample = measure(model, points, engine, req, key)
        else:
            sample = observed["measurement"]
        done = 0
        for at, cost in zip(row["starts"], sample["costs"], strict=True):
            assert cost > 0
            done = max(done, at * 1000000) + cost
        row["measurement"] = sample
    for method in ("late", "early"):
        timing = {}
        if req:
            assert points and 0 < sample["head"] <= sample["full"]
            enc = sample["costs"][-1]
            lead = done - enc if method == "early" else req.at * 1000000
            residual = clock(lead, req.at * 1000000, enc, 0) - req.at * 1000000
            reply_ns = residual + sample["head"]
            total_ns = residual + sample["full"]
            row[method + "_ns"] = total_ns
            timing = dict(reply_ns=reply_ns, before_ns=total_ns, total_ns=total_ns, response=sample["response"])
        result = probe.run(batches, mode, None, True, replay=timing)
        row[method] = dict(grade=probe.grade(c, result), status=result["status"], finish=result.get("finish"))
    return row


def jobs():
    for job in probe.jobs():
        if job["menu"] == "static":
            yield {k: v for k, v in job.items() if k != "menu"}


def summary(log):
    rows = []
    for r in log:
        for method in ("early", "late"):
            # Only grades and the paired residual latency feed the common summary.
            x = r[method]
            record = dict(
                scene=r["scene"],
                case=r["case"],
                mode=r["mode"],
                rep=r["rep"],
                menu=probe.MENUS[method == "early"],
                grade=x["grade"],
            )
            if r["ready"]:
                sample = r["measurement"]
                record.update(response=sample["response"], total_ns=r[method + "_ns"])
            rows.append(record)
    results = probe.summarize(rows)
    for x in results:
        x["schedule"] = {"dynamic": "late", "static": "early"}[x.pop("menu")]
    return results


def hashes():
    return {
        **probe.stamp(),
        **{
            p.name: probe.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in (Path(__file__), Path(__file__).with_name("OVERLAP.md"))
        },
    }


def main():
    if not __debug__ or len(sys.argv) != 3 or sys.argv[1] not in ("run", "verify"):
        raise SystemExit("overlap.py run|verify file.json")
    path = Path(sys.argv[2])
    if sys.argv[1] == "run":
        from freefall.decide import get_decider

        if path.exists():
            raise FileExistsError(path)
        m = get_decider("sonic:pro")
        stamp = hashes()
        started = datetime.now().astimezone().isoformat()
        log = [one(m, j) for j in jobs()]
        end = datetime.now().astimezone().isoformat()
        assert stamp == hashes()
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(
                dict(started=started, stopped=end, log=log, results=summary(log), sources=stamp, model=m.name),
                f,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            f.write("\n")
    obj = json.loads(path.read_text(encoding="utf-8"))
    assert hashes() == obj["sources"]
    for j, r in zip(jobs(), obj["log"], strict=True):
        assert one(None, j, r) == r
    assert summary(obj["log"]) == obj["results"]
    print(obj["started"], obj["stopped"], len(obj["log"]), "paired streams")
    for s in obj["results"]:
        print({k: v for k, v in s.items() if k != "success"})


if __name__ == "__main__":
    main()
