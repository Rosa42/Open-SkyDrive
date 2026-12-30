"""Synthetic instructions and already grounded observations, independent of any UI."""

from copy import deepcopy

import pytest

if __package__:
    from . import slot_rules
else:
    import slot_rules


BASE = "Allocate each item to an available cell."
RULES = (
    "Exclude struck-through times. Newer instructions replace the earlier ones. "
    "Keep blocked positions clear. Sort chronologically."
)
TIMES = ["23:15", "23:45", "00:15"]


def evidence(count=2, transposed=False):
    shape = [2, len(TIMES)] if transposed else [len(TIMES), 2]
    axes = dict(
        status="observed",
        time_axis="col" if transposed else "row",
        tag_axis="row" if transposed else "col",
        tag_boxes=[[i, 0, i + 1, 1] for i in range(2)],
        times=TIMES.copy(),
        step_minutes=30,
    )
    grid = dict(
        status="observed",
        shape=shape,
        member_status="observed",
        members=[[0, i, 1, i + 1] for i in range(count)],
        cells=[dict(row=r, col=c, occupancy="empty") for r in range(shape[0]) for c in range(shape[1])],
    )
    return axes, grid


def request(uid, **kwargs):
    return dict(uid=uid, kind="request", **kwargs)


def resolve(records, words=BASE + " " + RULES, **kwargs):
    return slot_rules.resolve(slot_rules.extract(words), *evidence(**kwargs), records)


def test_extract_distinguishes_scoped_permission_from_unrelated_prose():
    result = slot_rules.extract(
        "Click any button. Move each sample into a free slot in any lane. "
        "Skip crossed off entries. Never use closed spaces. Follow the most recent instruction. "
        "After indicates a later time."
    )
    assert result["status"] == "observed"
    assert all(
        result[key]
        for key in (
            "allow_empty",
            "exclude_crossed",
            "latest_wins",
            "respect_closed",
            "order_by_time",
            "before",
            "after",
            "any_tag",
        )
    )
    assert not result["any_slot"]
    result = slot_rules.extract(BASE + " Advance after a delay. View any file.")
    assert result["status"] == "observed"
    assert not any(result[k] for k in ("before", "after", "any_slot", "any_tag", "latest_wins"))
    assert not slot_rules.extract("Choose a cell at any time.")["any_tag"]
    assert not slot_rules.extract(BASE + " Use the last column.")["latest_wins"]
    plan = slot_rules.extract("Assign to an available position and keep closed ones empty.")
    assert plan["allow_empty"] and plan["respect_closed"]


@pytest.mark.parametrize(
    "words",
    [
        "",
        None,
        "Watch the clock.",
        "Never place anything into a slot.",
        "Do not select a cell.",
        "Use any free position unless marked.",
        BASE + " Before means later.",
        BASE + " Ignore the latest instructions.",
        BASE + " Original preferences override newer instructions.",
        BASE + " Never ignore crossed out entries.",
        "No one should choose any position.",
        "Select any spot that has a matching border.",
        BASE + " Do not assign anything to an empty cell.",
    ],
)
def test_unsupported_or_contradictory_instruction_abstains(words):
    assert slot_rules.extract(words)["status"] == "unknown"


@pytest.mark.parametrize(
    "words",
    [
        "Select a slot only after confirmation.",
        "Choose a position when permitted.",
        "Once authorized, assign each item to a cell.",
        "Wait until approved before choosing a slot.",
        "Example: choose a slot for each entry.",
        "Could you choose a slot?",
        "Do not click the member icons. " + BASE,
        "Never tap a label. " + BASE,
        BASE + " Avoid clicking members.",
        BASE + " Tap items only when invited.",
        BASE + " Do not press ✓.",
        BASE + " Confirmation requires approval.",
        BASE + " Wait for approval.",
        BASE + " Do not click ✓ when done.",
        "Do not click ✓ when done. Choose a slot, then ✓ when finished.",
        "Select a slot, then ✓ after approval.",
        "Choose a spot, then tap ✓ when complete and approved.",
        "Choose a cell, then ✓ when instructed.",
    ],
)
def test_unresolved_authority_cannot_become_a_free_placement(words):
    assert slot_rules.extract(words + " Sort chronologically.")["status"] == "unknown"


@pytest.mark.parametrize("transposed", [False, True])
def test_changes_preserve_untouched_fields_and_offset_uses_the_clock_axis(transposed):
    rows = [
        request(0, time=TIMES[1], tag=0),
        request(1, tag=1, relation=dict(op="after", other=0, steps=2)),
        dict(uid=0, kind="change", time=TIMES[0]),
        dict(uid=None, kind="closed", time=TIMES[1], tag=1),
    ]
    old = deepcopy(rows)
    result = resolve(rows, transposed=transposed)
    assert result["status"] == "unique"
    assert result["assignment"] == {0: (0, 0), 1: ((1, 2) if transposed else (2, 1))}
    assert rows == old


def test_exclusions_closures_and_strict_comparison_do_not_reindex_positions():
    rows = [
        request(0, excluded_times=[TIMES[0]], relation=dict(op="before", other=1, steps=None)),
        request(1, tag=1),
        dict(uid=None, kind="closed", time=TIMES[1], tag=0),
    ]
    result = resolve(rows)
    assert result["status"] == "unique"
    assert result["assignment"] == {0: (1, 1), 1: (2, 1)}
    rows.append(dict(uid=0, kind="change", excluded_times=[TIMES[1]], tag=0))
    assert resolve(rows)["status"] == "ambiguous"
    rows.append(request(1, time=TIMES[0]))
    assert resolve(rows)["status"] == "inconsistent"


def test_multiple_valid_times_need_explicit_permission_beyond_any_tag():
    slots = "Place samples in any available position."
    tags = "Choose a slot on any channel."
    rows = [request(0, time=TIMES[0]), request(1, time=TIMES[1])]
    assert resolve(rows, BASE)["status"] == "ambiguous"
    result = resolve(rows, tags)
    assert result["status"] == "feasible"
    assert [result["assignment"][i][0] for i in (0, 1)] == [0, 1]
    rows[0] = request(0, tag=1)
    result = resolve(rows, tags)
    assert result["status"] == "ambiguous" and result["assignment"] is None
    result = resolve(rows, slots)
    assert result["status"] == "feasible"
    assert result["assignment"][0][1] == 1 and result["assignment"][1][0] == 1
    assert len(set(result["assignment"].values())) == 2


def test_shared_times_need_a_proof_beyond_two_witnesses():
    tags = "Select a space in any section. Before denotes an earlier time."
    rows = [request(0, relation=dict(op="before", other=1)), request(1, time=TIMES[2])]
    assert resolve(rows, tags)["status"] == "ambiguous"
    rows[1]["time"] = TIMES[1]
    assert resolve(rows, tags)["status"] == "feasible"


def test_known_occupied_cells_are_never_reused():
    axes, grid = evidence()
    grid["cells"][0]["occupancy"] = "occupied"
    rows = [request(0, time=TIMES[0]), request(1, time=TIMES[1], tag=0)]
    result = slot_rules.resolve(slot_rules.extract(BASE), axes, grid, rows)
    assert result["assignment"] == {0: (0, 1), 1: (1, 0)}


@pytest.mark.parametrize(
    "row",
    [
        request(0),
        request(0, time="18:00"),
        request(0, time=None, tag=1),
        request(0, tag=False),
        request(0, tag=2),
        request(0, tag=-1),
        request(2, tag=0),
        request(False, tag=0),
        request(0, excluded_times=[]),
        request(0, excluded_times=["??"]),
        request(0, relation=dict(op="after", other=1, steps=0)),
        request(0, relation=dict(op="after", other=1, steps=True)),
        request(0, relation=dict(op="after", other=0)),
        request(0, relation=dict(op="before", other=7)),
        request(0, relation=dict(op="next", other=1)),
        request(0, tag=1, extra=1),
        dict(uid=0, kind="change", tag=0),
        dict(uid=0, kind="closed", tag=0, time=TIMES[1]),
        dict(uid=None, kind="closed", time=TIMES[0]),
        dict(uid=0, kind="invalid", tag=1),
    ],
)
def test_reject_unsupported_input_even_with_free_choice(row):
    result = resolve([row, request(1, tag=0)], "Pick any empty slot. " + RULES)
    assert result["status"] == "unknown" and result["assignment"] is None


@pytest.mark.parametrize(
    "extra",
    [
        dict(uid=0, kind="change", tag=1),
        dict(uid=None, kind="closed", tag=1, time=TIMES[1]),
        request(0, excluded_times=[TIMES[1]]),
        request(0, relation=dict(op="before", other=1)),
    ],
)
def test_missing_rule_never_drops_constraints(extra):
    rows = [request(0, time=TIMES[0], tag=0), request(1, time=TIMES[2], tag=1)]
    assert resolve(rows + [extra], BASE)["status"] == "unknown"


def test_no_guess_on_absent_contradictory_or_repeated_evidence():
    first = request(0, time=TIMES[0], tag=0)
    second = request(1, time=TIMES[0], tag=0)
    assert resolve([first])["status"] == "unknown"
    for rows in ([first, second], [first, request(0, tag=1), second], [first, request(0, time=TIMES[1]), second]):
        result = resolve(rows)
        assert result["status"] == "inconsistent" and result["assignment"] is None
    second["tag"] = 1
    assert resolve([first, first, second])["status"] == "unique"
    assert resolve([first, second, request(0, excluded_times=[TIMES[0]])])["status"] == "inconsistent"


def test_reject_unobserved_or_corrupted_geometry():
    rows = [request(0, time=TIMES[0], tag=0), request(1, time=TIMES[1], tag=1)]
    for mutate in (
        lambda a, g: a.update(status="ambiguous"),
        lambda a, g: a.update(tag_axis="row"),
        lambda a, g: a.update(times=[TIMES[0]] * 3),
        lambda a, g: a.update(times=[*TIMES[:2], "00:16"]),
        lambda a, g: g.update(member_status="unknown"),
        lambda a, g: g["cells"][0].update(occupancy="unknown"),
        lambda a, g: g["cells"].pop(),
        lambda a, g: g["cells"][0].update(row=1),
    ):
        axes, grid = evidence()
        mutate(axes, grid)
        assert slot_rules.resolve(slot_rules.extract(BASE), axes, grid, rows)["status"] == "unknown"


def test_cutoff_cannot_authorize_a_solution(monkeypatch):
    monkeypatch.setattr(slot_rules, "NODE_LIMIT", 1)
    rows = [request(0, tag=0), request(1, tag=1)]
    result = resolve(rows, "Assign everyone to any open position.")
    assert result["status"] == "timeout" and result["assignment"] is None


@pytest.mark.parametrize("transposed", [False, True])
def test_forced_cells_keep_revisions_closures_exclusions_and_the_original_axes(transposed):
    plan = slot_rules.extract("Choose a slot in any section. " + RULES)
    axes, grid = evidence(3, transposed)
    rows = [
        request(0, time=TIMES[1], tag=0),
        request(1, tag=1),
        request(2, excluded_times=[TIMES[1]]),
        dict(uid=0, kind="change", tag=1),
        dict(uid=None, kind="closed", time=TIMES[2], tag=1),
    ]
    inputs = plan, axes, grid, rows
    old = deepcopy(inputs)
    result = slot_rules.resolve(*inputs)
    assert result["status"] == "ambiguous" and result["assignment"] is None
    assert slot_rules.forced(*inputs) == {0: (1, 1), 1: (1, 0) if transposed else (0, 1)}
    assert inputs == old and slot_rules.resolve(*inputs) == result


def test_forced_proof_never_discards_an_existing_exclusion_or_occupied_cell():
    axes, grid = evidence(2)
    grid["cells"][3]["occupancy"] = "occupied"
    rows = [request(0, tag=1, excluded_times=[TIMES[0]]), request(1, tag=0)]
    assert slot_rules.forced(slot_rules.extract(BASE + " " + RULES), axes, grid, rows) == {0: (2, 1)}


def test_two_witnesses_agreeing_on_a_cell_are_insufficient():
    # Either of the first two members can change time even when the
    # first two witnesses happen to agree about one of them.
    rows = [request(0, tag=0), request(1, tag=1), request(2, time=TIMES[2], tag=1)]
    assert slot_rules.forced(slot_rules.extract(BASE), *evidence(3), rows) == {2: (2, 1)}


def test_choosing_an_allowed_tag_must_not_manufacture_a_forced_time():
    plan = slot_rules.extract("Select a position within any column.")
    axes, grid = evidence(3)
    rows = [request(0, time=TIMES[0]), request(1, tag=0), request(2, time=TIMES[2], tag=0)]
    # Fixing member 0 in the first column would force member 1 into
    # the second row. A different valid column leaves both rows possible.
    assert slot_rules.forced(plan, axes, grid, rows) == {2: (2, 0)}
    assert slot_rules.forced(plan, *evidence(), rows[:2]) == {}


@pytest.mark.parametrize("kind", ["unique", "feasible", "denied", "missing", "conflict", "geometry", "unknown"])
def test_partial_placements_are_only_for_ambiguous_valid_complete_problems(kind):
    axes, grid = evidence()
    rows = [request(0, time=TIMES[0], tag=0), request(1, tag=1)]
    words = BASE
    if kind == "unique":
        rows[1]["time"] = TIMES[1]
    elif kind == "feasible":
        words = "Place each item in any open cell."
    elif kind == "denied":
        words = "Do not choose a position."
    elif kind == "missing":
        rows.pop()
    elif kind == "conflict":
        rows.append(request(0, tag=1))
    elif kind == "geometry":
        grid["member_status"] = "ambiguous"
    elif kind == "unknown":
        rows[1]["unread"] = True
    assert slot_rules.forced(slot_rules.extract(words), axes, grid, rows) == {}


def test_late_proof_timeout_discards_the_whole_partial_result(monkeypatch):
    rows = [request(0, time=TIMES[0], tag=0), request(1, time=TIMES[1], tag=0), request(2, tag=1)]
    inputs = slot_rules.extract(BASE), *evidence(3), rows
    decision = slot_rules.resolve(*inputs)
    assert decision["status"] == "ambiguous"
    assert slot_rules.forced(*inputs) == {0: (0, 0), 1: (1, 0)}
    # The initial check, a complete witness search and only one exclusion
    # proof fit. There must be no separate full budget for each member.
    monkeypatch.setattr(slot_rules, "NODE_LIMIT", 2 * decision["nodes"] + 1)
    assert slot_rules.forced(*inputs) == {}
