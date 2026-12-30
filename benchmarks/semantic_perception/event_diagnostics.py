"""One-way counters for visible event evidence, never authorization.

Only numeric cue IDs, availability and anonymous retrieval diagnostics leave
the observer. A timely candidate is measured *before* the controller checks
speech, Pro and transport. No external game deadline is inferred here.
"""

from __future__ import annotations

from collections import Counter
from math import isfinite

# This is a reporting order, not a choice between two possible actions.
_STAGE = (
    "unobserved",
    "discontinuous",
    "insufficient_motion",
    "stale_motion",
    "no_examples",
    "weak",
    "ambiguous",
    "unlinked_motion",
    "matched",
    "disagreement",
    "missing_control",
    "issued",
    "candidate",
)


def measure(state, signals, hits, assignment, context, regions, offers, issued, at):
    """Snapshot post-filter observations. Do not retain a reference to live state."""
    active = [r for r in signals if r["event"] != "disappeared" and r["phase"] == "trigger"]
    if not active:
        return None
    stamp, deadline = state["ms"], state.get("expires_ms")
    valid = (
        all(type(t) in (int, float) and isfinite(t) for t in (stamp, deadline, at))
        and stamp <= at
        and stamp <= deadline
    )
    preparing = any(r["phase"] == "preparation" and r["event"] != "disappeared" for r in signals)
    offered = {row["id"] for row in offers}
    motion = assignment or {}
    items = []
    for signal in active:
        ident = signal["id"]
        hit = hits.get(ident) or {}
        evidence = hit.get("evidence", {})
        reason = evidence.get("reason", "unobserved")
        if reason not in _STAGE:
            reason = "unobserved"
        vote = regions.get(ident)
        # Record the actual offer. A regional vote alone need not have
        # reached the eligibility check in the binding.
        if ident in offered:
            stage = "candidate"
        elif (
            vote
            and context
            and len(active) == 1
            and not preparing
            and hit.get("label")
            and hit["label"] != vote["label"]
        ):
            stage = "disagreement"
        elif ident in issued:
            stage = "issued"
        elif hit.get("label") or (vote and context and len(active) == 1 and not preparing and reason == "weak"):
            stage = "missing_control"
        else:
            stage = reason
        items.append(
            dict(
                id=ident,
                reason=reason,
                stage=stage,
                has_preparation=signal.get("preparation_id") is not None,
                owned=motion.get("kept", {}).get(ident),
                steps=evidence.get("steps"),
                score=hit.get("score"),
                support=evidence.get("support"),
                runner_up=evidence.get("runner_up"),
                region_vote=bool(vote),
            )
        )
    return dict(
        event="event_observation",
        seq=state["seq"],
        epoch=state["epoch"],
        timely=at <= deadline if valid else None,
        remaining_ms=round(deadline - at, 3) if valid else None,
        preparing=preparing,
        verified_group=bool(context),
        components=motion.get("components"),
        unassigned=motion.get("unassigned"),
        overflow=motion.get("overflow"),
        items=items,
    )


def summarize(rows):
    """Reduce one complete run's logged observations. No retrieval or inputs.

    The per-trigger stage is the farthest boundary reached at least once.
    best_retrieval uses only the main appearance matcher. best includes
    regional evidence and the subsequent control-binding filters.
    This does not claim persistence or correctness. Peaks are separate
    marginal statistics; never combine their votes as if from one frame.
    An observation count is over (frame, trigger) pairs, not unique images.
    """
    events = {}
    frames = 0
    previous = -1
    reasons = Counter()
    for row in rows:
        if row.get("event") != "event_observation":
            continue
        epoch, q = row.get("epoch"), row.get("seq")
        if type(epoch) is not int or type(q) is not int or q <= previous or not row.get("items"):
            raise ValueError("expected ordered nonempty event observations")
        previous = q
        frames += 1
        for r in row["items"]:
            ident = r.get("id")
            if type(ident) is not int or r.get("reason") not in _STAGE or r.get("stage") not in _STAGE:
                raise ValueError("missing cue id or unknown evidence stage")
            key = epoch, ident
            if key not in events:
                events[key] = dict(
                    epoch=epoch,
                    id=ident,
                    first_seq=q,
                    last_seq=q - 1,
                    count=0,
                    concurrent=False,
                    best="unobserved",
                    best_retrieval="unobserved",
                    first_match=None,
                    first_timely_match=None,
                    best_in_time=None,
                    timed=0,
                    first_candidate=None,
                    first_timely_candidate=None,
                    peak_score=None,
                    peak_support=None,
                    frames_with_motion=0,
                    frames_with_rival=0,
                )
            item = events[key]
            if q != item["last_seq"] + 1:
                raise ValueError("missing or duplicate observation during a live trigger")
            item["last_seq"] = q
            item["count"] += 1
            item["concurrent"] |= len(row["items"]) > 1
            item["frames_with_motion"] += int(bool(r["owned"]))
            item["frames_with_rival"] += int(bool(r["runner_up"]))
            reasons[r["reason"]] += 1
            for value in ("score", "support"):
                name = "peak_" + value
                if r[value] is not None and (item[name] is None or item[name] < r[value]):
                    item[name] = r[value]
            if _STAGE.index(r["reason"]) > _STAGE.index(item["best_retrieval"]):
                item["best_retrieval"] = r["reason"]
            if r["reason"] == "matched":
                if item["first_match"] is None:
                    item["first_match"] = q
                if row["timely"] is True and item["first_timely_match"] is None:
                    item["first_timely_match"] = q
            if _STAGE.index(r["stage"]) > _STAGE.index(item["best"]):
                item["best"] = r["stage"]
            if r["stage"] == "candidate" and item["first_candidate"] is None:
                item["first_candidate"] = q
            if row["timely"] is not None:
                item["timed"] += 1
            if row["timely"] is True:
                if item["best_in_time"] is None or _STAGE.index(r["stage"]) > _STAGE.index(item["best_in_time"]):
                    item["best_in_time"] = r["stage"]
                if r["stage"] == "candidate" and item["first_timely_candidate"] is None:
                    item["first_timely_candidate"] = q
    values = list(events.values())
    for event in values:
        if event["best_in_time"] is None:
            event["best_in_time"] = "late" if event["timed"] == event["count"] else "unknown_clock"
    return dict(
        frames=frames,
        observations=sum(reasons.values()),
        triggers=len(values),
        concurrent=sum(item["concurrent"] for item in values),
        frame_reasons=dict(reasons),
        best_retrieval=dict(Counter(v["best_retrieval"] for v in values)),
        best=dict(Counter(v["best"] for v in values)),
        best_in_time=dict(Counter(v["best_in_time"] for v in values)),
        events=values,
    )
