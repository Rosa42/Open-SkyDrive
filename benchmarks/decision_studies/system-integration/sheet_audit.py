"""Read-only, offline audit of completed or interrupted numeric sheet attempts.

Use --reference <previous result.json> <attempt directory> ... . Attempts are
numbered in argument order. Nothing from an export is passed back to a policy.
A terminal pointer pair is only a submission hint, not proof of a finish.
The product log contains a total count of fixture permissions, not a
per-event token. Readbacks can be checked for ordering, not re-observed.
matched means the available trace, export and reference agree. It does
not imply a passing score or a verified final cell value.
"""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re


def _number(value, maximum=2**53):
    return type(value) is int and 0 <= value <= maximum


def _objects(items):
    return isinstance(items, list) and all(isinstance(x, dict) for x in items)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _load(path):
    try:
        raw = path.read_bytes()
        obj = json.loads(raw, object_pairs_hook=_unique)
        if isinstance(obj, dict):
            return obj, sha256(raw).hexdigest(), "found"
    except FileNotFoundError:
        return {}, None, "missing"
    except (ValueError, OSError, RecursionError):
        pass
    return {}, None, "invalid"


def _receipt(action, events):
    kind, line = action["kind"], action["line"]
    fields = {"type": {"length"}, "enter": {"key"}, "click": {"x", "y"}}
    if kind not in fields or any(set(e) != fields[kind] | {"kind", "t"} for e in events):
        return False
    if kind == "type":
        return (
            line == "type"
            and len(events) == 1
            and events[0]["kind"] == "unicode"
            and _number(events[0]["length"], 20)
            and events[0]["length"] > 0
        )
    if kind == "enter":
        return line == "enter" and [(e["kind"], e["key"]) for e in events] == [
            ("key_down", "return"),
            ("key_up", "return"),
        ]
    click = re.fullmatch(r"click ([0-9]{1,4}) ([0-9]{1,3})", line)
    if kind != "click" or not click or [e["kind"] for e in events] != ["mouse_move", "mouse_down", "mouse_up"]:
        return False
    x, y = map(int, click.groups())
    return x < 1280 and 96 <= y < 800 and all((e["x"], e["y"]) == (x + 0.5, y + 0.5) for e in events)


def _dispatch(actions, events, counts, doc):
    seq = offset = 0
    failures = []
    for index, action in enumerate(actions, 1):
        end = offset + {"click": 3, "type": 1, "enter": 2}.get(action["kind"], 0)
        if not (
            _number(action["seq"])
            and action["seq"] > seq
            and action.get("pressed") is True
            and action.get("error") is False
            and action.get("verdict") == "allow"
            and action.get("backend") == "local"
            and _receipt(action, events[offset:end])
        ):
            failures.append(index)
        seq, offset = action["seq"], end
    previous = -1
    for e in events:
        t = e["t"]
        if type(t) not in (int, float) or not isfinite(t) or t < 0 or t < previous:
            return failures, False
        previous = t
    n = len(actions)
    kinds = Counter(a["kind"] for a in actions)
    expected = dict(
        pressed=n,
        proposals=n,
        surface_permissions=n,
        clicks=kinds["click"],
        typed=kinds["type"],
        entered=kinds["enter"],
    )
    matched = (
        n > 0
        and not failures
        and offset == len(events)
        and all(_number(counts.get(k, 0)) and counts.get(k, 0) == v for k, v in expected.items())
        and _number(doc["clicks"])
        and kinds["click"] <= doc["clicks"]
        and _number(doc["edits"])
        and kinds["type"] <= doc["edits"]
    )
    return failures, matched


def _transactions(txs, actions, counts):
    # Sequence numbers are capture indices. The read and next selection can
    # share a fresh frame. The read and its own Enter must never share one.
    bound, stages = [], []
    revision = last = completed = 0
    valid = True
    for tx in txs:
        if (
            tx["kind"] not in ("assign", "adjust", "sum", "copy", "finish")
            or not _number(tx["revision"])
            or tx["revision"] < revision
        ):
            valid = False
        revision = tx["revision"]
        keys = ("click_seq", "type_seq", "enter_seq", "read_seq")
        present = [k for k in keys if k in tx]
        seqs = [tx[k] for k in present]
        if (
            not seqs
            or present != list(keys[: len(present)])
            or not all(_number(s) and s > 0 for s in seqs)
            or seqs[0] < last
            or any(x >= y for x, y in zip(seqs, seqs[1:]))
        ):
            valid = False
            stages.append("invalid")
            continue
        last = seqs[-1]
        bound.extend(zip(("click", "type", "enter"), seqs))
        if tx["kind"] == "finish":
            valid &= len(seqs) == 1
            stages.append("finish")
        else:
            stages.append(("located", "typed", "entered", "read")[len(seqs) - 1])
        if stages[-1] == "read":
            completed += 1
    valid &= bound == [(a["kind"], a["seq"]) for a in actions]
    valid &= "typed" not in stages[:-1]
    for key, n in (("read_back", completed), ("finished_forms", stages.count("finish"))):
        valid &= _number(counts.get(key, 0)) and counts.get(key, 0) == n
    return stages, valid


def _product(doc):
    p, events = doc["product"], doc["events"]
    actions, counts, txs = p["actions"], p["counts"], p["transactions"]
    if not (all(_objects(x) for x in (actions, events, txs)) and isinstance(counts, dict)):
        raise ValueError("invalid trace")
    failures, dispatch = _dispatch(actions, events, counts, doc)
    stages, transactions = _transactions(txs, actions, counts)
    verified = dispatch and transactions
    reads = stages.count("read") if verified else 0
    typed = sum(e["kind"] == "unicode" for e in events)
    status = p.get("status")
    pointer = p.get("pointer_status")
    permissions = counts.get("surface_permissions", 0)
    return dict(
        status=status
        if status in ("done", "unverified", "stopped", "max_turns", "timeout", "error", "setup_failed")
        else "other",
        pointer_status=pointer
        if pointer in ("stopped", "rejected", "timeout", "error", "unresolved_input", "budget")
        else "other",
        actions=len(actions),
        failed_actions=failures,
        browser_events=len(events),
        surface_permissions=permissions if _number(permissions) else None,
        dispatch_matched=dispatch,
        transactions_matched=transactions,
        stages=stages,
        typed=typed,
        entered=sum(e["kind"] == "key_up" for e in events),
        recorded_reads=stages.count("read"),
        read_back=reads,
        edits_verified=verified and typed > 0 and typed == reads,
        finish=stages.count("finish") if verified else 0,
    )


_SUMMARY = ("lang", "role", "mode", "initialLevel", "complete", "valid", "passed", "average")


def _valid(doc):
    """Mirror the venue's five-round official checks independently of product logs."""
    rounds = doc.get("rounds")
    return (
        _objects(rounds)
        and len(rounds) == 5
        and doc.get("lang") == "en"
        and doc.get("role") == "agent"
        and doc.get("mode") == "ladder"
        and doc.get("initialLevel") == 1
        and doc.get("complete") is True
        and doc.get("valid") == 5
        and _number(doc.get("average"), 1000)
        and _number(doc.get("passed"), 5)
        and all(
            r.get("level") == i
            and r.get("voided") is False
            and type(r.get("pass")) is bool
            and _number(r.get("score"), 1000)
            and all(r.get(k) == doc[k] for k in ("role", "mode", "lang"))
            for i, r in enumerate(rounds, 1)
        )
        and doc["passed"] == sum(r["pass"] for r in rounds)
        and doc["average"] == round(sum(r["score"] for r in rounds) / 5)
    )


def _only(events, kind):
    found = [e.get("data") for e in events if e.get("type") == kind]
    return found[0] if len(found) == 1 and isinstance(found[0], dict) else {}


def _same(a, b, key):
    return key in a and a[key] is not None and type(a[key]) is type(b.get(key)) and a[key] == b[key]


def _script(plan):
    clips = plan.get("plan")
    if _objects(clips) and clips and all(isinstance(c.get("clip"), str) and c["clip"] for c in clips):
        return [c["clip"] for c in clips]
    return None


def _coverage(events, score):
    """Offline destination coverage. Only compare literal integer goals, never expressions."""
    counts = dict(
        goals=None,
        written_goals=None,
        outside_goals=None,
        numeric_goals=None,
        written_numeric=None,
        final_numeric_match=None,
    )
    goals, values = score.get("goals"), score.get("values")
    if not isinstance(goals, dict):
        return counts
    numeric = {key for key, value in goals.items() if type(value) is int}
    counts.update(goals=len(goals), numeric_goals=len(numeric))
    writes = [e.get("data") for e in events if e.get("type") == "desk-write"]
    if not _objects(writes) or not all(isinstance(w.get("cell"), str) and w["cell"] for w in writes):
        return counts
    touched = {w["cell"] for w in writes}
    counts.update(
        written_goals=len(touched & goals.keys()),
        outside_goals=len(touched - goals.keys()),
        written_numeric=len(touched & numeric),
    )
    if isinstance(values, dict) and (touched & numeric) <= values.keys():
        counts["final_numeric_match"] = sum(_same(goals, values, key) for key in touched & numeric)
    return counts


def _round(r, ref):
    events, prior = r["events"], ref.get("events", [])
    if not _objects(events) or not _objects(prior):
        raise ValueError("invalid event list")
    plan, old = _only(events, "desk-plan"), _only(prior, "desk-plan")
    score, base = _only(events, "desk-score"), _only(prior, "desk-score")
    sequence = [e.get("type") for e in events]
    same = dict(
        seed=_same(r, ref, "seed"),
        key=_same(r, ref, "key"),
        script=_script(plan) is not None and _script(plan) == _script(old),
        schedule=_same(plan, old, "plan"),
        rows=_same(plan, old, "rows"),
        sheet_order=_same(plan, old, "sheetOrder"),
        limit=_same(plan, old, "limit"),
        changed=_same(plan, old, "changed"),
        updated=_same(plan, old, "updated"),
        goals=_same(score, base, "goals"),
        keep=_same(score, base, "keep"),
    )
    keep, values = score.get("keep"), score.get("values")
    checked = isinstance(keep, dict) and isinstance(values, dict)
    preserved = sum(k in values and values[k] == v for k, v in keep.items()) if checked else None
    return dict(
        level=r["level"] if _number(r["level"], 5) else None,
        valid=r.get("voided") is False,
        passed=r.get("pass") is True,
        score=r["score"] if _number(r.get("score"), 1000) else None,
        desk_write=sequence.count("desk-write"),
        desk_input=sequence.count("desk-input"),
        write_ok=sum(e.get("type") == "desk-write" and e["data"].get("ok") is True for e in events),
        terminal_pointer_pair=sequence[-3:] == ["pointerdown", "pointerup", "desk-score"],
        accuracy=score["accuracy"] if _number(score.get("accuracy"), 700) else None,
        keep_count=len(keep) if checked else None,
        preserved=preserved,
        same=same,
        **_coverage(events, score),
    )


def _venue(doc, reference):
    by_level = {r["level"]: r for r in reference["rounds"]} if _valid(reference) else {}
    rows = [_round(r, by_level.get(r.get("level"), {})) for r in doc["rounds"]]
    same = (
        len(rows) == len(by_level) == 5
        and all(_same(doc, reference, k) for k in ("version", "edition", "seed", "id"))
        and all(all(r["same"].values()) for r in rows)
    )

    def total(key):
        return sum(r[key] for r in rows) if rows and all(r[key] is not None for r in rows) else None

    return dict(
        valid=_valid(doc),
        complete=doc.get("complete") is True,
        average=doc["average"] if _number(doc.get("average"), 1000) else None,
        passed=doc["passed"] if _number(doc.get("passed"), 5) else None,
        desk_write=sum(r["desk_write"] for r in rows),
        desk_input=sum(r["desk_input"] for r in rows),
        write_ok=total("write_ok"),
        accuracy_points=total("accuracy"),
        keep_count=total("keep_count"),
        preserved=total("preserved"),
        goals=total("goals"),
        written_goals=total("written_goals"),
        outside_goals=total("outside_goals"),
        numeric_goals=total("numeric_goals"),
        written_numeric=total("written_numeric"),
        final_numeric_match=total("final_numeric_match"),
        terminal_pointer_pairs=sum(r["terminal_pointer_pair"] for r in rows),
        same_reference=same,
        rounds=rows,
    )


def _attempt(i, folder, reference):
    doc, _, state = _load(folder / "report.json")
    result, digest, export = _load(folder / "result.json")
    product = venue = None
    if state == "found":
        try:
            product = _product(doc)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            state = "invalid"
    if export == "found":
        try:
            venue = _venue(result, reference)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            export = "invalid"
    settlement = doc.get("settlement")
    linked = (
        digest is not None
        and digest == doc.get("result_sha256")
        and isinstance(settlement, dict)
        and all(_same(result, settlement, k) for k in _SUMMARY)
    )
    writes = bool(
        venue and product and product["typed"] == venue["desk_input"] and product["entered"] == venue["desk_write"]
    )
    finish = bool(venue and product and product["finish"] == venue["terminal_pointer_pairs"])
    matched = bool(
        doc.get("task") == "E2"
        and doc.get("matched") is True
        and linked
        and writes
        and finish
        and venue["valid"]
        and venue["accuracy_points"] is not None
        and venue["preserved"] is not None
        and venue["same_reference"]
        and product["edits_verified"]
        and product["status"] not in ("error", "setup_failed", "other")
        and product["pointer_status"] not in ("error", "rejected", "unresolved_input", "other")
    )
    return dict(
        index=i,
        report=state,
        result=export,
        reported_matched=doc.get("matched") is True,
        product=product,
        venue=venue,
        export_matched=linked,
        write_counts_matched=writes,
        finish_evidence_matched=finish,
        matched=matched,
    )


def audit(reference, folders):
    ref, _, state = _load(reference)
    baseline = dict(state=state, valid=_valid(ref))
    if baseline["valid"]:
        try:
            result = _venue(ref, ref)
            baseline.update({k: v for k, v in result.items() if k not in ("rounds", "same_reference")})
            baseline["rounds"] = [{k: v for k, v in row.items() if k != "same"} for row in result["rounds"]]
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            baseline.update(state="invalid", valid=False)
            ref = {}
    return dict(
        reference=baseline,
        attempts=[_attempt(i, folder, ref) for i, folder in enumerate(folders, 1)],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.reference, args.folders), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
