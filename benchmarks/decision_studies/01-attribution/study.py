"""Independent opportunities, one decision each. Scoring has no influence on observation."""
from collections import Counter
from time import perf_counter_ns

import numpy as np

from observer import Reader, BoxDiagnostic


AUTOMATIC = ("snapshot", "motion", "local", "unique", "adjacent", "guarded", "track", "wrong")
DEADLINE = 290
OUTCOMES = ("confirm_ok", "false_confirm", "observe_ok", "observe_wrong",
            "abstain", "timeout", "unverifiable")


def measure(scene, mode):
    # The only object with privileged inputs is the separately invoked box diagnostic.
    oracle = mode == "oracle"
    start = perf_counter_ns()
    reader = BoxDiagnostic(scene.goal) if oracle else Reader(mode, scene.goal)
    rows, costs = [], []
    for i in range(5):
        if i:
            start = perf_counter_ns()
        image = scene.images[i]
        if oracle:
            row = reader.with_visible_subject(image, 60*i, 60*i+8, scene.truth[i]["subject"])
        else:
            row = reader.feed(image, 60*i, 60*i+8)
        costs.append(perf_counter_ns()-start)
        rows.append(row)
    return rows, costs


def finish_ms(costs):
    done = 0
    for i, ns in enumerate(costs):
        done = max(i*60+8, done) + ns/1e6
    return done


def hits(a, b):
    if not a or not b:
        return False
    def area(r):
        return (r[2]-r[0])*(r[3]-r[1])
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return 3*inter >= area(a)+area(b)  # IoU >= 1/2


def evaluate(scene, rows, done):
    current = rows[-1]
    pairs = list(zip(rows, scene.truth[:5], strict=True))
    initial = scene.truth[0]
    present = initial["subject"] is not None
    discovered = any(hits(b, initial["subject"]) for b in rows[0]["candidates"])
    initial_hit = hits(rows[0]["subject"], initial["subject"])
    ref_ok = all(hits(row["reference"], t["reference"]) for row, t in pairs)
    misbound = any(row["subject"] and not hits(row["subject"], t["subject"]) for row, t in pairs)
    bound = all(hits(row["subject"], t["subject"]) for row, t in pairs)
    intact = ref_ok and bound
    legal = scene.reason is None
    requested = legal and scene.physical == scene.goal.direction
    positive = legal and scene.physical != "steady"
    published = current["event"] in ("enter", "leave")
    tp = positive and published and intact and current["event"] == scene.physical
    timed_out = done > DEADLINE
    decision = current["decision"]
    confirm = decision == "confirm" and not timed_out
    unknown = decision == "unknown" and not timed_out
    if timed_out:
        outcome = "timeout"
    elif confirm:
        outcome = "confirm_ok" if requested and tp else "false_confirm"
    elif not legal:
        outcome = "unverifiable"
    elif unknown:
        outcome = "abstain"
    else:
        outcome = "observe_ok" if not requested and intact else "observe_wrong"
    return dict(outcome=outcome, decision=decision, event=current["event"], present=present,
                discovered=discovered, initial_hit=initial_hit, misbound=misbound,
                claimed=any(r["subject"] is not None for r in rows),
                bound=bound, reference_ok=ref_ok, legal=legal,
                eligible_bound=legal and bound, eligible_misbound=legal and misbound,
                positive=positive, requested=requested, published=published, tp=tp,
                unknown=unknown, false_confirmation=outcome == "false_confirm",
                lucky=confirm and requested and not tp,
                unsafe_unknown=confirm and not legal,
                hidden_false=confirm and scene.reason in ("indistinguishable", "between_samples")
                and scene.physical != scene.goal.direction,
                wrong_direction=confirm and legal and not requested,
                uncheckable_known=not legal and not timed_out and not unknown,
                readback_changed=scene.truth[4]["relation"] != scene.truth[5]["relation"])


def ratio(n, d):
    return round(n/d, 6) if d else None


def summarize(records):
    n = len(records)
    counts = Counter(row["outcome"] for row in records)
    s = {key: sum(row[key] for row in records) for key in records[0] if type(records[0][key]) is bool}
    return dict(n=n, outcomes={k: counts[k] for k in OUTCOMES}, **s,
                correct=counts["confirm_ok"]+counts["observe_ok"],
                errors=counts["false_confirm"]+counts["observe_wrong"],
                misbind_rate=ratio(s["misbound"], n),
                misbind_per_claim=ratio(s["misbound"], s["claimed"]),
                legal_misbind_rate=ratio(s["eligible_misbound"], s["legal"]),
                detection_rate=ratio(s["discovered"], s["present"]),
                retention=ratio(s["eligible_bound"], s["legal"]),
                precision=ratio(s["tp"], s["published"]),
                recall=ratio(s["tp"], s["positive"]))


def latency(timings):
    ns = np.array(timings, dtype=np.int64)
    def pct(times):
        p50, p95 = np.percentile(times/1e6, [50, 95])
        return dict(n=times.size, p50_ms=round(float(p50), 5), p95_ms=round(float(p95), 5))
    return dict(frame=pct(ns), event_cpu_wall=pct(ns.sum(axis=1)))
