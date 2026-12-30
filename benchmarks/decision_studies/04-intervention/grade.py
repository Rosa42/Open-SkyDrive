"""Summaries use one record per complete episode. No per-frame votes."""
from math import ceil
from statistics import mean
from online import GROUPS
from simulator import DEV, HELD, BLIND, SLOT


def avg(values):
    values = list(values)
    return round(mean(values), 4) if values else None


def quantile(values, p):
    values = sorted(values)
    return values[ceil(len(values)*p) - 1] if values else None


def first(rows, predicate):
    return next((x for x in rows if predicate(x)), None)


def wrong(r):
    return r["claim"] not in ("?", r["truth"])


def cost(rows):
    return int(rows[-1]["done"])*100 - 2*sum(bool(r["action"]) for r in rows) - len(rows)


def outcome(rows):
    claim = first(rows, lambda r: r["claim"] != "?")
    if claim:
        return "wrong" if wrong(claim) else "correct"
    return "abstain" if any(r["truth"] != "?" for r in rows) else "unverifiable"


def partition(labels):
    return {k: labels.count(k) for k in ("correct", "wrong", "abstain", "timeout", "unverifiable")}


def progress(r):
    return r["gain"] > 0 and r["vs_wait"] > 0


def change(paths, index, end=None):
    windows = [rows[index:end] for rows in paths if len(rows) > index]
    mismatches, harmful, repairs, alerts = [], [], [], []
    for w in windows:
        miss = first(w, lambda r: r["mismatch"])
        harm = first(w, lambda r: r["vs_wait"] < 0)
        repair = first(w, progress)
        if miss:
            mismatches.append(SLOT * (miss["turn"] - index))
        if harm:
            harmful.append(harm["turn"] - index)
            back = first(w, lambda r: r["turn"] > harm["turn"] and progress(r))
            if back:
                alerts.append(SLOT * (back["turn"] - harm["turn"]))
        if repair:
            repairs.append(SLOT * (repair["turn"] - index))
    done = [w for w in windows if w[-1]["done"]]
    return dict(n=len(windows), first_harm=sum(w[0]["vs_wait"] < 0 for w in windows),
                first_state_error=sum(w[0]["mismatch"] for w in windows),
                harm_cases=len(harmful), first_harm_turn_mean=avg(harmful),
                mismatch_cases=len(mismatches), mismatch_ms_p50=quantile(mismatches, .5),
                mismatch_ms_p95=quantile(mismatches, .95),
                first_attribution=partition([outcome(w) for w in windows]),
                any_wrong=sum(any(wrong(r) for r in w) for w in windows),
                helpful_cases=len(repairs), first_helpful_ms_p50=quantile(repairs, .5),
                helpful_after_harm=len(alerts), harm_to_help_ms_p50=quantile(alerts, .5),
                completed=len(done), helpful_to_finish_mean=avg(sum(map(progress, w)) for w in done),
                effective_to_finish_mean=avg(sum(r["vs_wait"] != 0 for r in w) for w in done),
                finish_ms_mean=avg(len(w)*SLOT for w in done))


def compare(group, scenario, data):
    episodes = [q for q in data if q["group"] == group]
    paths = [e["rows"] for e in episodes]
    n = len(paths)
    completed = [r for r in paths if r[-1]["done"]]
    claims = [first(r, lambda z: z["claim"] != "?") for r in paths]
    matched = [q["fixed"] for q in episodes]
    step = [r[3] for r in paths]
    assert n and len(step) == len(matched)
    row = dict(group=group, scenario=scenario, n=n, unit="episode",
               attribution=partition([outcome(r) for r in paths]),
               any_wrong=sum(any(map(wrong, r)) for r in paths),
               false_control=sum(any(x["claim"] in ("+", "-") and x["truth"] == "drift"
                                     for x in r) for r in paths),
               first_claim_ms_p50=quantile([x["turn"]*SLOT for x in claims if x], .5),
               task=partition(["correct" if r[-1]["done"] else "timeout" for r in paths]),
               stagnant=sum(not r[-1]["done"] and all(x["gain"] <= 0 for x in r[-4:]) for r in paths),
               net_mean=avg(map(cost, paths)), action_mean=avg(sum(bool(x["action"]) for x in r) for r in paths),
               probe_mean=avg(sum(x["probe"] for x in r) for r in paths),
               time_ms_mean=avg(len(r)*SLOT for r in paths),
               done_ms_mean=avg(len(r)*SLOT for r in completed))
    for key, at in (("fixed_r4", matched), ("closed_r4", step)):
        row[key] = dict(regret_mean=avg(q["regret"] for q in at),
                        best=sum(q["regret"] == 0 for q in at),
                        state=partition(["wrong" if q["mismatch"] else "correct" for q in at]))
    if scenario in ("reverse", "lag", "late_auto", "overwrite", "handoff"):
        row["from_r3"] = change(paths, 2, 5 if scenario == "handoff" else None)
    if scenario == "handoff":
        row["from_r6"] = change(paths, 5)
    if scenario == "echo":
        row["from_r1"] = change(paths, 0)
    return row


def aggregate(data):
    def select(names, kind=None):
        return [x for x in data if x["mechanism"] in names and (not kind or x["kind"] == kind)]

    held = select(HELD)
    sets = {"dev": select(DEV), "held": held, "nonidentifiable": select(BLIND),
            **{m: select([m]) for m in DEV + HELD + BLIND},
            **{"held_" + k: select(HELD, k) for k in ("slider", "list")}}
    comparisons = [compare(g, s, items) for s, items in sets.items() for g in GROUPS]
    rank = [x for x in comparisons if x["scenario"] == "held" and x["group"].startswith("direct")]
    best = max(rank, key=lambda x: (x["net_mean"], -x["attribution"]["wrong"]))["group"]
    pairs = []
    for scenario, records in sets.items():
        ref = {q["case"]: q["rows"] for q in records if q["group"] == best}
        for g in ("memory0", "memory1", "memory3", "fixed1", "fixed3"):
            both = [(q["rows"], ref[q["case"]]) for q in records if q["group"] == g]
            wins = sum(a[-1]["done"] and not b[-1]["done"] for a,b in both)
            losses = sum(b[-1]["done"] and not a[-1]["done"] for a,b in both)
            joint = [(a,b) for a,b in both if a[-1]["done"] and b[-1]["done"]]
            pairs.append(dict(scenario=scenario, group=g, versus=best, n=len(both), unit="paired episode",
                              won=wins, lost=losses, net_delta=avg(cost(a)-cost(b) for a,b in both),
                              both_done=len(joint), extra_ms_if_both=avg((len(a)-len(b))*SLOT for a,b in joint),
                              extra_ms_all=avg((len(a)-len(b))*SLOT for a,b in both)))
    return dict(comparisons=comparisons, paired=pairs, strongest_direct=best)


def timings(samples):
    out = []
    for group in GROUPS:
        rows = [(a, b) for g, a, b in samples if g == group]
        row = dict(group=group, n=len(rows), unit="ms per closed-loop turn")
        for name, values in (("choose", [a for a,_ in rows]), ("readback", [b for _,b in rows]),
                             ("combined", [a+b for a,b in rows])):
            row[name] = [round(quantile(values, p) / 1e6, 6) for p in (.5, .95)]
        out.append(row)
    return out
