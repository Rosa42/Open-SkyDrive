"""Offline design comparison using Freefall's actual observer.Edge and synthetic time.

The input is a labelled state stream, not a desktop capture. Every signal only
wakes a simulated authoritative read of the bound turn. No writes or model calls.
See docs/system-trade-study.md for the pinned observer and reproduction commands.
"""

import argparse
from dataclasses import dataclass
from math import ceil
from pathlib import Path
import sys

DEADLINE_MS = 2100
READ_MS = 40
NOTICE_MS = 120
POLL_MS = 2000
PHASES = 100


@dataclass(frozen=True)
class Plan:
    name: str
    fps: int = 3
    notices: bool = False
    periodic: bool = False


PLANS = (
    Plan("3Hz"),
    Plan("12Hz", 12),
    Plan("3Hz+poll", periodic=True),
    Plan("3Hz+event", notices=True),
    Plan("3Hz+event+poll", notices=True, periodic=True),
)


def edge_delay(engine, fps, duration_ms, phase):
    """Steady sampling, zero acquisition cost. Midpoints avoid boundary ties."""
    edge = engine.Edge()
    end = duration_ms / 1000
    i = 0
    while True:
        t = (i + (phase + 0.5) / PHASES) / fps
        if t > end + DEADLINE_MS / 1000:
            return None
        state = "running" if t < end else "idle"
        if edge.update(engine.Frame(state, ("session",), t), t) == "returned":
            assert t >= end
            return (t - end) * 1000
        i += 1


def evaluate(plan, duration, edge, delivered, *, readable=True):
    """Single-flight reads. A notification arriving during a read stays queued.

    A readable oracle reports the status at query start and distinguishes
    the exact run, session and turn. An unknown result cannot confirm a turn.
    """
    wakeups = set()
    if edge is not None:
        wakeups.add(duration + edge)
    if plan.notices and delivered:
        wakeups.add(duration + NOTICE_MS)
    if plan.periodic:
        wakeups.update(range(POLL_MS, duration + DEADLINE_MS + 1, POLL_MS))
    reads = available = 0
    for at in sorted(wakeups):
        start = max(available, at)
        available = start + READ_MS
        reads += 1
        if readable and start >= duration and available - duration <= DEADLINE_MS:
            return available - duration, reads
    return None, reads


def report(rows):
    successful = sorted(delay for delay, _ in rows if delay is not None)

    def percentile(q):
        rank = ceil(q * len(rows))
        return f"{successful[rank - 1]:.1f}" if len(successful) >= rank else "miss"

    return (
        f"{len(successful)}/{len(rows)}",
        percentile(0.50),
        percentile(0.95),
        f"{sum(n for _, n in rows) / len(rows):.2f}",
    )


def study(engine, lost_per_ten, readable):
    # Equal weights for short, medium and sustained work. Missing notices
    # are distributed independently of task duration and frame phase.
    buckets = {"short": [100] * 10, "medium": [500] * 10, "long": list(range(8000, 10000, 200))}
    print("plan,within_deadline,p50_all_ms,p95_all_ms,reads_per_task,short,medium,long")
    for plan in PLANS:
        groups = []
        for durations in buckets.values():
            cases = []
            for duration in durations:
                for phase in range(PHASES):
                    edge = edge_delay(engine, plan.fps, duration, phase)
                    cases.extend(
                        evaluate(plan, duration, edge, i >= lost_per_ten, readable=readable) for i in range(10)
                    )
            groups.append(cases)
        combined = [row for group in groups for row in group]
        print(",".join([plan.name, *report(combined), *(report(g)[0] for g in groups)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", type=Path, help="trusted scripts directory containing observer/state.py")
    parser.add_argument("--lost-per-ten", type=int, choices=range(11), default=1)
    parser.add_argument("--unreadable", action="store_true", help="simulate unknown results from every status read")
    args = parser.parse_args()
    if not (args.scripts / "observer/state.py").is_file():
        parser.error("Missing observer/state.py. See docs/system-trade-study.md.")
    sys.path.insert(0, str(args.scripts.resolve()))
    from observer import state

    # Three boundary checks against the actual implementation and the oracle.
    assert edge_delay(state, 3, 100, 0) is None
    assert evaluate(PLANS[3], 100, None, False) == (None, 0)
    assert evaluate(PLANS[4], 100, None, False) == (1940, 1)
    study(state, args.lost_per_ten, not args.unreadable)


if __name__ == "__main__":
    main()
