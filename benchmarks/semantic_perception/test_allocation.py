"""Small finite examples, checked against independent permutation enumeration."""

from copy import deepcopy
from itertools import permutations, product
from random import Random

import pytest

from freefall.perception.allocation import MAX_CELLS, MAX_ITEMS, MAX_NODES, MAX_RELATIONS, MAX_SOLUTIONS, solve


def exhaustive(items, cells, *, allowed=None, forbidden=None, blocked=(), relations=()):
    def coord(cell, axis):
        return dict(row=cell[0], col=cell[1], cell=cell, order=cells.index(cell))[axis]

    def valid(item, cell):
        for key, choices in (allowed or {}).get(item, {}).items():
            if coord(cell, key) not in choices:
                return False
        for key, choices in (forbidden or {}).get(item, {}).items():
            if coord(cell, key) in choices:
                return False
        return cell not in blocked

    def relation(mapping, rule):
        a, op, b, axis, *args = rule
        x, y = coord(mapping[a], axis), coord(mapping[b], axis)
        if op == "before":
            return x < y
        if op == "after":
            return x > y
        if op == "equal":
            return x == y
        if op == "different":
            return x != y
        if op == "offset":
            return y == x + args[0]
        assert op == "distance"
        return abs(x - y) == args[0]

    out = []
    for arrangement in permutations(cells, len(items)):
        mapping = dict(zip(items, arrangement))
        if all(valid(k, v) for k, v in mapping.items()) and all(relation(mapping, r) for r in relations):
            out.append(mapping)
    return out


def compare(items, cells, **rules):
    expected = exhaustive(items, cells, **rules)
    observed = solve(items, cells, max_solutions=800, **rules)
    assert observed["exhaustive"] and observed["stop"] is None
    assert len(observed["solutions"]) == len(expected)
    assert {tuple(row[i] for i in items) for row in observed["solutions"]} == {
        tuple(row[i] for i in items) for row in expected
    }
    status = ("inconsistent", "unique", "ambiguous")[min(2, len(expected))]
    assert observed["status"] == status
    assert observed["assignment"] == (expected[0] if len(expected) == 1 else None)
    certain = {}
    for i in items:
        locations = {s[i] for s in expected}
        if len(locations) == 1:
            certain[i] = locations.pop()
    assert observed["forced"] == certain


def test_original_order_includes_unavailable_cells_and_differs_from_numeric_axes():
    cells = [(10, -2), (7, 5), (1, 3)]
    rules = dict(blocked=[cells[1]], relations=[("b", "offset", "a", "order", -2), ("a", "after", "b", "row")])
    result = solve(["a", "b"], cells, **rules)
    assert result["status"] == "unique"
    assert result["assignment"] == dict(a=cells[0], b=cells[-1])
    assert result == solve({"b", "a"}, cells, **rules)
    compare(["a", "b"], cells, blocked=[cells[1]], allowed={"a": {"order": [2]}}, forbidden={"b": {"order": [2]}})
    rules["relations"][0] = ("b", "offset", "a", "order", -1)
    assert solve(["a", "b"], cells, **rules)["status"] == "inconsistent"


def test_allow_intersection_and_exclude_union_on_nonrectangular_grid():
    cells = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 1)]
    rules = dict(
        blocked=[(2, 1)],
        allowed={"x": {"row": [0, 1], "col": [1], "cell": [(0, 0), (1, 1), (1, 2)]}},
        forbidden={"y": {"row": [1], "cell": [(0, 0)]}, "z": {"col": [0]}},
    )
    before = deepcopy(rules)
    result = solve(["z", "x", "y"], cells, **rules)
    assert rules == before
    assert result["assignment"] == dict(x=(1, 1), y=(0, 1), z=(1, 2))
    compare(["x", "y", "z"], cells, **rules)
    assert solve(["x"], cells, allowed={"x": {"row": []}})["status"] == "inconsistent"
    assert solve(["x"], cells, forbidden={"x": {"row": []}})["status"] == "ambiguous"


def test_mixed_id_types_json_lists_and_repeated_constraints():
    result = solve(
        [1, "1", -42],
        [[4, 10], [4, 12], [7, 12], [7, 10]],
        allowed={-42: {"cell": [[7, 10]]}},
        relations=[
            [1, "before", "1", "col"],
            ["1", "distance", 1, "col", 2],
            ["1", "equal", 1, "row"],
            [-42, "different", 1, "row"],
        ],
    )
    assert result["assignment"] == {1: (4, 10), "1": (4, 12), -42: (7, 10)}
    assert result["nodes"] == 1


def test_inconsistent_collisions_and_empty_products():
    assert solve([], [])["assignment"] == {}
    assert solve(["x"], [])["status"] == "inconsistent"
    assert solve(["x", "y"], [(1, 1)])["status"] == "inconsistent"
    cells = [(1, 2), (1, 4)]
    assert solve([1, 2], cells, relations=[(1, "equal", 2, "col")])["status"] == "inconsistent"
    assert solve([1], cells, relations=[(1, "different", 1, "order")])["status"] == "inconsistent"
    compare([1], cells, relations=[(1, "offset", 1, "col", 0)])
    compare([1, 2], cells, relations=[(1, "distance", 2, "row", 0)])
    compare([1, 2], cells, relations=[(1, "before", 2, "order"), (1, "after", 2, "order")])


def test_budget_never_turns_one_witness_into_uniqueness_or_no_witness_into_impossibility():
    grid = [(0, 2), (1, 7)]
    for budget in range(3):
        response = solve(["a", "b"], grid, max_nodes=budget)
        assert response["nodes"] == budget
        assert response["status"] == "timeout" and response["stop"] == "node_limit"
        assert not response["exhaustive"] and response["assignment"] is None and not response["forced"]
        assert len(response["solutions"]) == int(budget == 2)
    result = solve(["a", "b"], grid, max_nodes=3)
    assert result["status"] == "ambiguous" and result["exhaustive"]
    assert len(result["solutions"]) == 2 and result["assignment"] is None


def test_partial_witness_agreement_does_not_establish_fixed_positions():
    grid = [(0, 0), (0, 1), (0, 2)]
    partial = solve(["a", "b", "c"], grid)
    assert partial["solutions"][0]["a"] == partial["solutions"][1]["a"]
    assert partial["stop"] == "solution_limit" and not partial["exhaustive"]
    assert not partial["forced"] and partial["assignment"] is None
    limited = solve(["a", "b", "c"], grid, max_solutions=6, max_nodes=partial["nodes"])
    assert limited["status"] == "ambiguous" and limited["stop"] == "node_limit"
    assert not limited["forced"]
    full = solve(["a", "b", "c"], grid, max_solutions=6)
    assert full["exhaustive"] and not full["forced"] and len(full["solutions"]) == 6
    fixed = solve(["a", "b", "c"], grid, allowed={"b": {"col": [2]}})
    assert fixed["exhaustive"] and fixed["forced"] == {"b": (0, 2)}


def test_every_binary_operation_and_axis_against_permutation_enumeration():
    cells = [(2, 8), (0, 8), (0, 9), (3, 7)]
    for a, b, axis in product(range(2), range(2), ("row", "col", "order")):
        for op in ("before", "after", "equal", "different"):
            compare([0, 1], cells, relations=[(a, op, b, axis)])
        for step in range(-4, 5):
            compare([0, 1], cells, relations=[(a, "offset", b, axis, step)])
            compare([0, 1], cells, relations=[(a, "distance", b, axis, abs(step))])


def test_mixed_constraints_against_independent_enumeration():
    rng = Random(81)
    pool = list(product((-2, 1, 4), (0, 1, 7)))
    for _ in range(140):
        cells = rng.sample(pool, rng.randint(2, 6))
        items = list(range(rng.randint(1, min(4, len(cells)))))
        allowed = {rng.choice(items): {"cell": rng.sample(cells, rng.randint(1, len(cells)))}}
        forbidden = {rng.choice(items): {"row": [rng.choice(cells)[0]] if rng.getrandbits(1) else []}}
        relations = []
        for _ in range(rng.randrange(5)):
            a, b = rng.choices(items, k=2)
            op = rng.choice(["equal", "different", "before", "after", "distance", "offset"])
            axis = rng.choice(["row", "col", "order"])
            args = [rng.randint(0 if op == "distance" else -4, 4)] if op in ("distance", "offset") else []
            relations.append((a, op, b, axis, *args))
        compare(
            items,
            cells,
            allowed=allowed,
            forbidden=forbidden,
            blocked=rng.sample(cells, rng.randrange(2)),
            relations=relations,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"items": [False]},
        {"items": ["  "]},
        {"items": ["x", "x"]},
        {"items": range(MAX_ITEMS + 1)},
        {"cells": {(0, 0), (1, 0)}},
        {"cells": [(0, 0), (0, 0)]},
        {"cells": [(0, 0.1)]},
        {"cells": [(i, 0) for i in range(MAX_CELLS + 1)]},
        {"blocked": [(0, True)]},
        {"allowed": {"missing": {"row": [2]}}},
        {"forbidden": {"x": {"other": [3]}}},
        {"forbidden": {"x": {"col": "123"}}},
        {"allowed": {"x": {"cell": [1, 2]}}},
        {"relations": [("x", "offset", "x", "col")]},
        {"relations": [("x", "distance", "x", "row", -1)]},
        {"relations": [("x", "distance", "x", "order", True)]},
        {"relations": [("x", "before", "x", "row", 2)]},
        {"relations": [("x", "after", "unknown", "col")]},
        {"relations": [("x", "bad", "x", "order")]},
        {"relations": [("x", "equal", "x", "cell")]},
        {"relations": [("x", "equal", "x", "row")] * (MAX_RELATIONS + 1)},
        {"max_nodes": MAX_NODES + 1},
        {"max_nodes": -1},
        {"max_nodes": True},
        {"max_solutions": 1},
        {"max_solutions": MAX_SOLUTIONS + 1},
    ],
)
def test_rejects_invalid_or_unbounded_requests(overrides):
    with pytest.raises(ValueError):
        solve(**dict({"items": ["x"], "cells": [(0, 0)]}, **overrides))
