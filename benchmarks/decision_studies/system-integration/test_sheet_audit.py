"""Synthetic evidence only. Do not import a browser, policy, model or product runtime."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from sheet_audit import audit, main


PRIVATE = "SECRET-ANSWER-CLIP-AND-FILENAME"


def venue():
    settings = dict(role="agent", lang="en", mode="ladder", id=PRIVATE, version="v", edition="release", seed=PRIVATE)
    rounds = []
    for level in range(1, 6):
        plan = dict(
            plan=[dict(clip=PRIVATE)],
            rows=[dict(name=PRIVATE)],
            sheetOrder=[PRIVATE],
            limit=60000,
            changed=1,
            updated=1,
            epoch=844,
        )
        data = dict(accuracy=680, goals={"x": PRIVATE}, keep={"y": 123}, values={"x": "", "y": 123})
        events = [dict(type="desk-plan", data=plan), dict(type="voice", data=dict(clip=PRIVATE))]
        if level == 1:
            events.extend(
                [
                    dict(type="desk-input", data={}),
                    dict(type="desk-write", data=dict(value=PRIVATE, ok=True)),
                    dict(type="pointerdown", data={}),
                    dict(type="pointerup", data={}),
                ]
            )
        events.append(dict(type="desk-score", data=data))
        row = dict(
            settings,
            level=level,
            key=PRIVATE,
            score=701,
            voided=False,
            events=events,
            metrics=dict(Accuracy="680 / 700", Preserved="✓", Review=PRIVATE),
        )
        row["pass"] = False
        rounds.append(row)
    return dict(settings, initialLevel=1, rounds=rounds, complete=True, valid=5, passed=0, average=701)


def product():
    actions = []
    events = []
    for seq, kind in [(17, "click"), (18, "type"), (22, "enter"), (24, "click")]:
        actions.append(
            dict(
                kind=kind,
                seq=seq,
                line="click 201 202" if kind == "click" else kind,
                pressed=True,
                verdict="allow",
                backend="local",
                error=False,
            )
        )
        if kind == "click":
            events.extend(dict(kind=k, x=201.5, y=202.5) for k in ["mouse_move", "mouse_down", "mouse_up"])
        elif kind == "type":
            events.append(dict(kind="unicode", length=3))
        else:
            events.extend(dict(kind=k, key="return") for k in ["key_down", "key_up"])
    for i, event in enumerate(events):
        event["t"] = 0.5 + i
    counts = dict(
        proposals=4, pressed=4, surface_permissions=4, typed=1, entered=1, read_back=1, clicks=2, finished_forms=1
    )
    txs = [
        dict(kind="copy", revision=11, click_seq=17, type_seq=18, enter_seq=22, read_seq=24),
        dict(kind="finish", revision=11, click_seq=24),
    ]
    record = dict(actions=actions, counts=counts, transactions=txs, status="max_turns", pointer_status="stopped")
    return dict(
        task="E2", product=record, events=events, matched=True, edits=10, clicks=10, settlement=None, result_sha256=None
    )


def save(folder, report, export=None):
    folder.mkdir()
    if export:
        raw = json.dumps(export).encode()
        (folder / "result.json").write_bytes(raw)
        report["result_sha256"] = sha256(raw).hexdigest()
        report["settlement"] = {
            k: export[k] for k in ("lang", "role", "mode", "initialLevel", "complete", "valid", "passed", "average")
        }
    (folder / "report.json").write_text(json.dumps(report))
    return folder


@pytest.fixture
def reference(tmp_path):
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(venue()))
    return path


def test_cli_order_redaction_and_independent_game_evidence(reference, tmp_path, capsys):
    result = venue()
    result["rounds"][0]["events"][0]["data"]["epoch"] += 1
    good = save(tmp_path / PRIVATE, product(), result)
    bad = deepcopy(product())
    bad["product"]["status"] = PRIVATE
    bad["product"]["actions"][0]["line"] = PRIVATE
    bad["product"]["transactions"][0]["kind"] = PRIVATE
    broken = save(tmp_path / "neg", bad)
    main(["--reference", str(reference), str(good), str(broken)])
    out = capsys.readouterr().out
    assert PRIVATE not in out and "201.5" not in out
    summary = json.loads(out)
    assert summary["reference"]["average"] == 701 and summary["reference"]["desk_write"] == 1
    ok, negative = summary["attempts"]
    assert ok["matched"] and ok["venue"]["valid"] and ok["venue"]["average"] == 701
    assert ok["venue"]["desk_write"] == ok["venue"]["desk_input"] == ok["product"]["read_back"] == 1
    assert ok["product"]["finish"] == ok["venue"]["terminal_pointer_pairs"] == 1
    first = ok["venue"]["rounds"][0]
    assert first["accuracy"] == 680 and first["preserved"] == first["keep_count"] == 1
    assert first["score"] == 701 and first["passed"] is False and first["same"]["script"]
    assert negative["venue"] is None and not negative["matched"] and not negative["product"]["dispatch_matched"]


@pytest.mark.parametrize("stage", ["located", "typed", "entered", "read"])
def test_unsettled_never_counts_receipt_as_read(reference, tmp_path, stage):
    doc = product()
    p = doc["product"]
    stop = ["located", "typed", "entered", "read"].index(stage)
    n = min(stop + 1, 3)
    p["actions"] = p["actions"][:n]
    doc["events"] = doc["events"][: [3, 4, 6, 6][stop]]
    p["transactions"] = p["transactions"][:1]
    for k in ("type_seq", "enter_seq", "read_seq")[stop:]:
        del p["transactions"][0][k]
    p["counts"].update(
        pressed=n,
        surface_permissions=n,
        proposals=n,
        clicks=1,
        typed=int(n >= 2),
        entered=int(n >= 3),
        read_back=int(stage == "read"),
        finished_forms=0,
    )
    a = audit(reference, [save(tmp_path / "trial", doc)])["attempts"][0]
    assert not a["matched"] and a["venue"] is None
    assert a["product"]["dispatch_matched"] and a["product"]["transactions_matched"]
    assert a["product"]["stages"] == [stage]
    assert a["product"]["read_back"] == int(stage == "read")


@pytest.mark.parametrize(
    "fault",
    [
        "permission",
        "verdict",
        "backend",
        "error",
        "receipt",
        "seq",
        "reorder",
        "coordinate",
        "extra",
        "unicode",
        "enter",
        "coverage",
        "revision",
        "read",
        "premature",
        "late",
        "read_count",
        "budget",
    ],
)
def test_negative_dispatch_or_transaction_retains_valid_venue(reference, tmp_path, fault):
    doc = product()
    actions, events, p = doc["product"]["actions"], doc["events"], doc["product"]
    tx = p["transactions"][0]
    if fault == "permission":
        p["counts"]["surface_permissions"] -= 1
    if fault == "verdict":
        actions[1]["verdict"] = "deny"
    if fault == "backend":
        actions[1]["backend"] = "cloud"
    if fault == "error":
        actions[1]["error"] = True
    if fault == "receipt":
        actions[1]["pressed"] = False
    if fault == "seq":
        actions[0]["seq"] = 18
    if fault == "reorder":
        events[1]["t"] = 999
    if fault == "coordinate":
        events[1]["x"] += 0.1
    if fault == "extra":
        events.append(events[-1])
    if fault == "unicode":
        events[3]["length"] = 0
    if fault == "enter":
        events[4]["key"] = "escape"
    if fault == "coverage":
        tx["type_seq"] = 19
    if fault == "revision":
        tx["revision"] = 12
    if fault == "read":
        del tx["enter_seq"]
    if fault == "premature":
        tx["read_seq"] = 22
    if fault == "late":
        tx["read_seq"] = 25
    if fault == "read_count":
        p["counts"]["read_back"] = 0
    if fault == "budget":
        doc["edits"] = 0
    row = audit(reference, [save(tmp_path / "trial", doc, venue())])["attempts"][0]
    assert row["venue"]["valid"] and row["venue"]["average"] == 701
    assert not row["matched"]


@pytest.mark.parametrize("field", ["script", "seed", "goals", "rows", "sheet_order", "keep", "key", "schedule"])
def test_reference_mismatch_not_score_adjustment(reference, tmp_path, field):
    export = venue()
    r = export["rounds"][2]
    plan, score = r["events"][0]["data"], r["events"][-1]["data"]
    if field == "script":
        plan["plan"][0]["clip"] = "different"
    if field == "seed":
        r["seed"] = "other"
    if field == "key":
        r["key"] = "other"
    if field == "schedule":
        plan["plan"][0]["gap"] = 42
    if field == "goals":
        score["goals"]["x"] += "!"
    if field == "rows":
        plan["rows"].append({})
    if field == "sheet_order":
        plan["sheetOrder"].append("other")
    if field == "keep":
        score["keep"]["y"] = 0
    a = audit(reference, [save(tmp_path / "trial", product(), export)])["attempts"][0]
    assert not a["matched"] and a["venue"]["valid"] and a["venue"]["average"] == 701
    assert a["venue"]["rounds"][2]["same"][field] is False


def test_missing_corrupt_exports_and_hash_mismatch_do_not_drop_attempts(reference, tmp_path):
    bad = save(tmp_path / "bad", product(), venue())
    (bad / "result.json").write_bytes((bad / "result.json").read_bytes() + b" ")
    malformed = tmp_path / "malformed"
    malformed.mkdir()
    (malformed / "report.json").write_text("{")
    (malformed / "result.json").write_text(str(PRIVATE))
    output = audit(reference, [tmp_path / "missing", malformed, bad])
    assert len(output["attempts"]) == 3 and all(not a["matched"] for a in output["attempts"])
    assert PRIVATE not in json.dumps(output)
    assert output["attempts"][2]["venue"]["valid"] and not output["attempts"][2]["export_matched"]


def test_partial_failure_retains_earlier_evidence_but_does_not_claim_finish(reference, tmp_path):
    report = product()
    p = report["product"]
    p["pointer_status"] = "rejected"
    p["actions"][-1].update(pressed=False, verdict="deny")
    p["counts"].update(pressed=3, clicks=1, surface_permissions=3, finished_forms=0)
    report["events"] = report["events"][:-3]
    report["matched"] = False
    row = audit(reference, [save(tmp_path / "denied", report, venue())])["attempts"][0]
    assert not row["matched"] and row["venue"]["valid"]
    assert row["product"]["failed_actions"] == [4]
    assert row["product"]["recorded_reads"] == 1 and row["product"]["finish"] == 0
    assert row["product"]["pointer_status"] == "rejected"


def test_coverage_uses_unique_destinations_and_final_numeric_values_only():
    from sheet_audit import _coverage

    events = [dict(type="desk-write", data=dict(cell=c)) for c in ["n", "n", "m", "f", "other"]]
    result = _coverage(events, dict(goals=dict(n=125, m=1, f=PRIVATE, u=0), values=dict(n=125, m=True, f=PRIVATE, u=0)))
    assert result == dict(
        goals=4, written_goals=3, outside_goals=1, numeric_goals=3, written_numeric=2, final_numeric_match=1
    )
    assert PRIVATE not in json.dumps(result)


def test_coverage_distinguishes_no_writes_from_missing_destinations():
    from sheet_audit import _coverage

    score = dict(goals=dict(a=2), values=dict(a=2))
    assert _coverage([], score)["final_numeric_match"] == 0
    assert _coverage([dict(type="desk-write", data={})], score)["written_goals"] is None
    assert _coverage([], {})["goals"] is None


def test_missing_reference_never_discards_official_negative(tmp_path):
    attempt = save(tmp_path / "trial", product(), venue())
    output = audit(tmp_path / "gone", [attempt])
    assert output["reference"] == {"state": "missing", "valid": False}
    row = output["attempts"][0]
    assert row["venue"]["average"] == 701 and not row["venue"]["same_reference"]
    assert row["venue"]["valid"] and not row["matched"]


def test_missing_score_evidence_fails_closed_even_when_average_is_valid(reference, tmp_path):
    export = venue()
    del export["rounds"][0]["events"][-1]["data"]["accuracy"]
    row = audit(reference, [save(tmp_path / "invalid", product(), export)])["attempts"][0]
    assert row["venue"]["valid"] and row["venue"]["accuracy_points"] is None
    assert not row["matched"]


def test_untrusted_result_keeps_report_but_not_unsupported_score(reference, tmp_path):
    export = venue()
    export["average"] = 999
    export["rounds"][3]["voided"] = True
    row = audit(reference, [save(tmp_path / "invalid", product(), export)])["attempts"][0]
    assert row["product"]["edits_verified"]
    assert not row["venue"]["valid"] and not row["matched"] and not row["venue"]["rounds"][3]["valid"]
    assert row["venue"]["average"] == 999


def test_missed_preservation_rejected_write_and_terminal_pointer_evidence_are_not_regraded(reference, tmp_path):
    export = venue()
    events = export["rounds"][0]["events"]
    events[-1]["data"]["values"]["y"] = None
    events[3]["data"]["ok"] = False
    del events[-3:-1]
    row = audit(reference, [save(tmp_path / "partial", product(), export)])["attempts"][0]
    assert row["venue"]["valid"] and row["venue"]["average"] == 701
    assert row["venue"]["preserved"] == 4 and row["venue"]["keep_count"] == 5
    assert row["venue"]["write_ok"] == 0 and row["venue"]["desk_write"] == 1
    assert row["venue"]["terminal_pointer_pairs"] == 0 and row["product"]["finish"] == 1
    assert row["finish_evidence_matched"] is False and not row["matched"]


@pytest.mark.parametrize("fault", ["extra_flags", "mismatch_task", "failed_runtime", "reported_negative"])
def test_malformed_or_contradictory_evidence(reference, tmp_path, fault):
    doc = product()
    if fault == "extra_flags":
        doc["events"][4]["flags"] = 1
    if fault == "mismatch_task":
        doc["task"] = "other"
    if fault == "failed_runtime":
        doc["product"]["pointer_status"] = "error"
    if fault == "reported_negative":
        doc["matched"] = False
    row = audit(reference, [save(tmp_path / "invalid", doc, venue())])["attempts"][0]
    assert not row["matched"] and row["venue"]["valid"]
