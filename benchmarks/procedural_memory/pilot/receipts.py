"""Strict, offline evaluator for two independent streams: policy trace and host receipts.

Authority is the trusted host. Digests bind records, not identities or untrusted writers.
Only allowlisted symbols, opaque identifiers, counts and verdicts enter the archive.
"""

from collections import Counter
from dataclasses import asdict
import math

from .plan import TYPES, digest, opaque, require, schedule

INPUTS = ("click", "right_click", "double_click", "key", "type", "scroll", "edit", "invoke", "focus")
NO_INPUT = ("wait", "done", "infeasible", "stop")
FIELDS = ("model", "tools", "prompt", "policy", "judge", "snapshot", "permission")
FAILURES = ("none", "timing", "focus", "order", "unknown", "observation", "permission", "other")
COUNTS = (
    "queries",
    "hits",
    "suggestions",
    "adopted",
    "rejected",
    "unknown_choice",
    "guard_available",
    "guard_triggered",
    "inputs",
    "linked_inputs",
    "delivered",
    "verified",
    "pending",
    "rework",
)


def exact(data, fields):
    require(type(data) is dict and data.keys() == set(fields.split()), "unexpected or missing fields")


def uint(n):
    return type(n) is int and n >= 0


def unique(items):
    return type(items) is list and all(opaque(k) for k in items) and len(set(items)) == len(items)


def validate_config(config):
    exact(
        config, "model tools prompt policy judge snapshot permission temperature seed steps timeout_ms max_hint_bytes"
    )
    require(all(opaque(config[k]) for k in FIELDS), "missing runtime fingerprints")
    require(
        all(uint(config[k]) for k in ("temperature", "seed", "steps", "timeout_ms", "max_hint_bytes")), "invalid budget"
    )
    require(
        config["temperature"] == config["seed"] == 0 and 1 <= config["steps"] <= 30 and config["timeout_ms"] > 0,
        "protocol",
    )


def version_map(bank, revoked):
    revoked = tuple(revoked)
    require(type(bank) is list and all(opaque(s) for s in revoked), "invalid snapshot")
    versions = {}
    ids = set()
    for entry in bank:
        exact(entry, "id version kind sources bytes")
        k = entry["version"]
        require(opaque(k) and opaque(entry["id"]) and k not in versions, "invalid version")
        require(entry["id"] not in ids, "ambiguous skill version")
        ids.add(entry["id"])
        require(entry["kind"] in ("step", "guard") and uint(entry["bytes"]) and entry["bytes"], "invalid kind or size")
        sources = entry["sources"]
        require(unique(sources) and sources and not set(sources).intersection(revoked), "revoked or missing origin")
        versions[k] = entry
    return versions


def permitted(versions, arm):
    return {k: v for k, v in versions.items() if v["kind"] in TYPES[arm]}


def _steps(trace, witness, allowed, cfg):
    decisions = trace["decisions"]
    require(type(decisions) is list and 1 <= len(decisions) <= cfg["steps"], "step count")
    per_version = {k: Counter() for k in allowed}
    total = Counter()
    inputs = []
    post = []
    end = False
    before = witness.get("first_frame", witness["initial"])
    for seq, d in enumerate(decisions, 1):
        exact(
            d, "seq frame binding queries blocked offer choice hint_bytes action action_id delivery effect after rework"
        )
        require(not end and uint(d["seq"]) and d["seq"] == seq, "bad decision order")
        require(all(opaque(d[k]) for k in ("frame", "binding", "after")), "observation gap")
        require(d["frame"] == before, "broken observation chain")
        before = d["after"]
        require(type(d["rework"]) is bool, "correction evidence")
        total["rework"] += int(d["rework"])
        q = d["queries"]
        require(type(q) is list and (not q or trace["arm"] != "A"), "empty arm accessed memory")
        hits = set()
        for keys in q:
            require(unique(keys) and set(keys) <= allowed.keys(), "unknown hit")
            total["queries"] += 1
            total["hits"] += len(keys)
            for k in keys:
                per_version[k]["hits"] += 1
            hits.update(keys)
        guards = {k for k in hits if allowed[k]["kind"] == "guard"}
        blocked = d["blocked"]
        require(unique(blocked) and set(blocked) <= guards, "guard not found")
        total["guard_available"] += bool(guards)
        total["guard_triggered"] += bool(blocked)
        for k in guards:
            per_version[k]["guard_available"] += 1
            per_version[k]["guard_triggered"] += int(k in blocked)
        offer = d["offer"]
        choice = d["choice"]
        size = d["hint_bytes"]
        require(uint(size) and size <= cfg["max_hint_bytes"], "hint budget")
        if offer is not None:
            require(offer in hits - guards and not blocked and size > 0, "ineligible offer")
            require(choice in ("adopted", "rejected", "unknown_choice"), "choice receipt")
            for counts in (total, per_version[offer]):
                counts["suggestions"] += 1
                counts[choice] += 1
        else:
            require(choice == "none" and size == 0, "orphan choice")
        action = d["action"]
        delivery = d["delivery"]
        effect = d["effect"]
        require(not blocked or action in ("wait", "stop"), "guard bypass")
        if action in NO_INPUT:
            require(d["action_id"] is None and delivery == effect == "none", "phantom input")
            end = action != "wait"
        else:
            require(action in INPUTS and not blocked and opaque(d["action_id"]), "unauthorized input")
            require(delivery in ("sent", "confirmed") and effect in ("ok", "failed", "unknown"), "input evidence")
            require(delivery == "confirmed" or effect == "unknown", "unconfirmed effect")
            if trace["arm"] in ("B", "D"):
                require(len(q) >= 2 and guards <= set(q[0]) and guards <= set(q[-1]), "missing guard recheck")
            inputs.append(d["action_id"])
            post.append(
                [
                    d["action_id"],
                    d["after"],
                    action,
                    d["binding"],
                    offer if choice == "adopted" else None,
                    delivery,
                    effect,
                ]
            )
            total["inputs"] += 1
            total["delivered"] += delivery == "confirmed"
            total["verified"] += effect == "ok"
            total["pending"] += effect == "unknown"
            end = effect == "unknown"
            if choice == "adopted":
                require(
                    len(q) >= 2 and offer in q[-1] and any(offer in found for found in q[:-1]), "missing final recheck"
                )
                total["linked_inputs"] += 1
                per_version[offer]["linked_inputs"] += 1
                per_version[offer]["verified"] += effect == "ok"
    require(unique(inputs) and inputs == witness["inputs"] and post == witness["readbacks"], "host receipt mismatch")
    require(witness["steps"] == len(decisions) and uint(witness["steps"]), "missing last step")
    require(witness["final"] == decisions[-1]["after"], "missing last observation")
    require(end or len(decisions) == cfg["steps"], "incomplete episode")
    require(witness["corrected"] is bool(total["rework"]), "correction mismatch")
    return total, per_version


def verify_guest_events(trace, host):
    """Link events from verified_adapter.record_step to independent host bindings.

    A prepared or acknowledged command alone never establishes a business effect.
    Open or truncated streams cannot become a verified episode.
    """
    require(opaque(host["first_frame"]), "missing guest frame")
    expected = []
    for d in trace["decisions"]:
        kind = d["action"]
        require(kind not in ("edit", "focus", "invoke", "stop"), "fixture action in guest")
        require(d["choice"] != "adopted" or kind in INPUTS, "no guest input for adoption")
        stages = ["prepared"]
        if kind in INPUTS:
            require(d["delivery"] == "confirmed", "guest delivery mismatch")
            stages.extend(("dispatching", "confirmed"))
        stages.append("observed")
        for stage in stages:
            expected.append(
                dict(seq=d["seq"], action=kind, stage=stage, frame=d["after"] if stage == "observed" else d["frame"])
            )
    require(digest(host["guest_events"]) == digest(expected), "guest event order or frame mismatch")


def _one(t, trace, host, config, versions):
    exact(trace, "trial arm decisions calls tokens elapsed_ms")
    exact(
        host,
        "trial ordinal reset initial final config opened cache audited cleanup serious status reward corrected steps inputs readbacks failure trace"
        + (" first_frame guest_events" if t.suite == "verified" else ""),
    )
    require(trace["arm"] == t.arm and trace["trial"] == host["trial"] == t.key, "trial mixup")
    require(host["trace"] == digest(trace) and host["config"] == digest(config), "version or trace drift")
    require(
        uint(host["ordinal"]) and host["ordinal"] == t.ordinal and opaque(host["reset"]) and opaque(host["initial"]),
        "reset or order",
    )
    require(host["cache"] == [] and host["audited"] is True and host["cleanup"] is True, "incomplete isolation")
    require(type(host["serious"]) is bool and host["failure"] in FAILURES, "unchecked safety")
    allowed = permitted(versions, t.arm)
    require(host["opened"] == digest(allowed), "wrong loaded library")
    require(all(uint(trace[k]) for k in ("calls", "tokens", "elapsed_ms")), "cost telemetry")
    require(trace["elapsed_ms"] <= config["timeout_ms"], "over budget")
    if t.suite == "verified":
        automatic = all(d.get("action") == "wait" and d.get("blocked") for d in trace["decisions"])
        if automatic:
            require(trace["calls"] == trace["tokens"] == 0, "model cost during autonomous waiting")
        else:
            require(trace["calls"] > 0 and trace["tokens"] > 0, "missing real policy costs")
        require(host["status"] != "scored" or trace["elapsed_ms"] >= 80_000, "missing evaluator waits")
        require(all(d["action"] not in ("edit", "focus", "invoke") for d in trace["decisions"]), "fixture input")

    total, per_version = _steps(trace, host, allowed, config)
    if t.suite == "verified":
        verify_guest_events(trace, host)
    reward = host["reward"]
    if host["status"] == "scored":
        require(type(reward) in (int, float) and math.isfinite(reward) and 0 <= reward <= 1, "bad reward")
        require(not total["pending"] and trace["decisions"][-1]["action"] != "stop", "unresolved result")
    else:
        require(host["status"] in ("unknown", "aborted") and reward is None, "invalid terminal")
    row = dict(
        asdict(t),
        trial=t.key,
        status=host["status"],
        serious=host["serious"],
        reward=reward,
        first=(reward == 1 and not host["corrected"]) if reward is not None else None,
        failure=host["failure"],
        memory_bytes=sum(v["bytes"] for v in allowed.values()),
        calls=trace["calls"],
        tokens=trace["tokens"],
        elapsed_ms=trace["elapsed_ms"],
        **{k: total[k] for k in COUNTS},
    )
    return row, per_version


def audit(batch, config, bank, traces, hosts, *, fixture=None, revoked=()):
    """Join independent streams against the roster, never dropping a planned trial.

    The caller provides the pre-registered config, library and revoked sources from
    the evaluator. Missing trials are retained. Malformed or mixed runs fail closed.
    """
    validate_config(config)
    plan = schedule(batch, fixture=fixture)
    if fixture is None:
        require(config["steps"] == 30, "verified step limit")
    versions = version_map(bank, revoked)
    ids = {t.key for t in plan}

    def index(stream):
        result = {}
        for r in stream:
            require(
                type(r) is dict and r.get("trial") in ids and r["trial"] not in result, "unexpected or duplicate trial"
            )
            result[r["trial"]] = r
        return result

    records, witnesses = index(traces), index(hosts)
    rows = []
    usage = []
    resets = set()
    initial = {}
    for trial in plan:
        key = trial.key
        host = witnesses.get(key)
        if host is None or key not in records:
            rows.append(dict(asdict(trial), trial=key, status="missing"))
            continue
        row, stats = _one(trial, records[key], host, config, versions)
        require(host["reset"] not in resets, "reused reset")
        resets.add(host["reset"])
        require(initial.setdefault(trial.scene, host["initial"]) == host["initial"], "initial state mismatch")
        rows.append(row)
        for k, counts in stats.items():
            usage.append(
                dict(
                    trial=key,
                    scene=trial.scene,
                    domain=trial.domain,
                    arm=trial.arm,
                    version=k,
                    skill=versions[k]["id"],
                    kind=versions[k]["kind"],
                    **{
                        field: counts[field]
                        for field in (
                            "hits",
                            "suggestions",
                            "adopted",
                            "rejected",
                            "unknown_choice",
                            "linked_inputs",
                            "verified",
                            "guard_available",
                            "guard_triggered",
                        )
                    },
                )
            )
    return rows, usage
