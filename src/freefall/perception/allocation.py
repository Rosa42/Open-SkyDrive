"""Pure bounded assignment of opaque IDs to distinct, ordered grid positions.

All evidence must be supplied by the caller. The search never interprets an ID,
learns a preference from enumeration order, or decides whether to act.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from functools import reduce
from operator import or_

MAX_ITEMS = 32
MAX_CELLS = 128
MAX_RELATIONS = 256
MAX_NODES = 200_000
MAX_SOLUTIONS = 4096
_INVERSE = {
    "before": "after",
    "after": "before",
    "equal": "equal",
    "different": "different",
    "distance": "distance",
    "offset": "offset",
}


def _collection(values, name, limit, *, ordered=False):
    accepted = (tuple, list, range) if ordered else (tuple, list, range, set, frozenset)
    if not isinstance(values, accepted) or len(values) > limit:
        raise ValueError(f"expected a bounded collection for {name} (limit {limit})")
    return values


def _id(value):
    if type(value) is int or (type(value) is str and value.strip()):
        return value
    raise ValueError("expected a nonempty string or integer ID")


def _cell(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(type(v) is not int for v in value):
        raise ValueError("expected an integer (row, col) position")
    return tuple(value)


def _limit_domains(domains, ids, positions, rules, *, forbid):
    if rules is None:
        return
    if not isinstance(rules, Mapping) or len(rules) > len(ids):
        raise ValueError("expected restrictions indexed by known IDs")
    for item, fields in rules.items():
        if _id(item) not in ids or not isinstance(fields, Mapping) or not fields.keys() <= positions.keys():
            raise ValueError("unknown ID or invalid restriction fields")
        i = ids[item]
        for axis, values in fields.items():
            values = _collection(values, axis, MAX_CELLS)
            if axis == "cell":
                selected = {_cell(v) for v in values}
            else:
                if any(type(v) is not int for v in values):
                    raise ValueError("expected integer axis values")
                selected = set(values)
            mask = sum(1 << j for j, value in enumerate(positions[axis]) if value in selected)
            domains[i] &= ~mask if forbid else mask


def _table(values, op, step):
    """For each source cell, return a bitset of compatible destination cells."""
    groups = {}
    for j, v in enumerate(values):
        groups[v] = groups.get(v, 0) | (1 << j)
    all_bits = (1 << len(values)) - 1
    if op in ("before", "after"):
        # Strict comparisons. Ties are excluded even on a sparse grid.
        active = 0
        support = {}
        for v in sorted(groups, reverse=op == "before"):
            support[v] = active
            active |= groups[v]
        return tuple(support[v] for v in values)
    if op == "equal":
        return tuple(groups[v] for v in values)
    if op == "different":
        return tuple(all_bits ^ groups[v] for v in values)
    if op == "offset":
        return tuple(groups.get(v + step, 0) for v in values)
    return tuple(groups.get(v + step, 0) | groups.get(v - step, 0) for v in values)


def _arcs(domains, ids, positions, relations):
    arcs = [{} for _ in ids]
    cache = {}

    def add(i, j, op, axis, step):
        key = op, axis, step
        if key not in cache:
            cache[key] = _table(positions[axis], op, step)
        support = cache[key]
        if i == j:
            domains[i] &= sum(1 << k for k, mask in enumerate(support) if mask & (1 << k))
        elif j in arcs[i]:
            arcs[i][j] = tuple(a & b for a, b in zip(arcs[i][j], support))
        else:
            # Distinct items cannot occupy one cell, even for zero offset.
            arcs[i][j] = tuple(mask & ~(1 << k) for k, mask in enumerate(support))

    for rule in _collection(relations, "relations", MAX_RELATIONS):
        if not isinstance(rule, (list, tuple)) or len(rule) not in (4, 5):
            raise ValueError("expected (a, op, b, axis[, step])")
        a, op, b, axis = rule[:4]
        if _id(a) not in ids or _id(b) not in ids:
            raise ValueError("unknown relation ID")
        if type(op) is not str or op not in _INVERSE or axis not in ("row", "col", "order"):
            raise ValueError("unknown operation or axis")
        if op in ("distance", "offset"):
            if len(rule) != 5 or type(rule[4]) is not int or (op == "distance" and rule[4] < 0):
                raise ValueError("expected an integer step, nonnegative for distance")
            step = rule[4]
        else:
            if len(rule) != 4:
                raise ValueError("unexpected step")
            step = 0
        i, j = ids[a], ids[b]
        add(i, j, op, axis, step)
        if i != j:
            add(j, i, _INVERSE[op], axis, -step if op == "offset" else step)
    return arcs


def _propagate(domains, arcs, changed):
    """Only remove unsupported values. Every queued update shrinks a finite domain."""
    pending = deque(range(len(domains))) if changed is None else deque([changed])
    queued = set(pending)
    while pending:
        i = pending.popleft()
        queued.remove(i)
        choices = domains[i]
        if not choices:
            return False
        single = choices.bit_count() == 1
        neighbors = range(len(domains)) if single else arcs[i]
        for j in neighbors:
            if i == j:
                continue
            before = domains[j]
            remaining = before & ~choices if single else before
            if j in arcs[i]:
                support = arcs[i][j]
                unexamined = choices
                allowed = 0
                while unexamined and remaining & ~allowed:
                    bit = unexamined & -unexamined
                    allowed |= support[bit.bit_length() - 1]
                    unexamined ^= bit
                remaining &= allowed
            if not remaining:
                return False
            if remaining != before:
                domains[j] = remaining
                if j not in queued:
                    queued.add(j)
                    pending.append(j)
    return reduce(or_, domains, 0).bit_count() >= len(domains)


def solve(
    items,
    cells,
    *,
    allowed=None,
    forbidden=None,
    blocked=(),
    relations=(),
    max_nodes=20_000,
    max_solutions=2,
):
    """Enumerate injective placements subject to unary and binary constraints.

    Items are distinct integer or nonblank string IDs. Cells are an ordered
    sequence of distinct integer (row, col) pairs. Blocked cells stay in the
    order index but are unavailable. Allowed and forbidden are mappings
    from ID to any subset of {"row": [...], "col": [...], "order": [...],
    "cell": [...]}.
    Values within an allowed field are alternatives, all allowed fields must
    hold, and a match on any forbidden field excludes a cell.

    Relations are (a, op, b, axis[, k]). Axes are row, col and order (the
    original zero-based index). Before/after compare strict numeric values,
    equal/different allow or exclude ties on the axis. Use lowercase names.
    Distance requires abs(b-a) == k, offset requires b-a == k. Coordinates
    are never compacted, including on grids with missing positions.

    The root counts as one node. 'unique' and 'inconsistent' require an
    exhaustive search. 'ambiguous' requires two witnessed solutions.
    'timeout' means the node budget left fewer than two witnesses and at
    least one branch unexamined. 'stop' reports any truncation even when
    ambiguity is already proved. 'solutions' contains examples, never a
    preferred order. 'assignment' is populated only for a unique solution.
    'forced' reports common placements only after exhaustive enumeration.
    Invalid structures and oversized inputs raise ValueError.
    """
    if type(max_nodes) is not int or not 0 <= max_nodes <= MAX_NODES:
        raise ValueError(f"expected max_nodes in 0..{MAX_NODES}")
    if type(max_solutions) is not int or not 2 <= max_solutions <= MAX_SOLUTIONS:
        raise ValueError(f"expected max_solutions in 2..{MAX_SOLUTIONS}")
    values = [_id(k) for k in _collection(items, "items", MAX_ITEMS)]
    grid = [_cell(c) for c in _collection(cells, "cells", MAX_CELLS, ordered=True)]
    if len(set(values)) != len(values) or len(set(grid)) != len(grid):
        raise ValueError("duplicate ID or cell")
    values.sort(key=lambda v: (type(v).__name__, v))
    ids = {item: i for i, item in enumerate(values)}
    unavailable = {_cell(c) for c in _collection(blocked, "blocked", MAX_CELLS)}
    positions = dict(row=[r for r, _ in grid], col=[c for _, c in grid], order=range(len(grid)), cell=grid)
    initial = sum(1 << j for j, cell in enumerate(grid) if cell not in unavailable)
    domains = [initial] * len(ids)
    _limit_domains(domains, ids, positions, allowed, forbid=False)
    _limit_domains(domains, ids, positions, forbidden, forbid=True)
    arcs = _arcs(domains, ids, positions, relations)
    nodes = 0
    solutions = []

    def search(current, changed):
        nonlocal nodes
        if len(solutions) == max_solutions:
            return "solution_limit"
        if nodes == max_nodes:
            return "node_limit"
        nodes += 1
        if not _propagate(current, arcs, changed):
            return None
        remaining = ((domain.bit_count(), i) for i, domain in enumerate(current) if domain.bit_count() > 1)
        _, i = min(remaining, default=(0, None))
        if i is None:
            solutions.append({item: grid[d.bit_length() - 1] for item, d in zip(values, current)})
            return None
        choices = current[i]
        while choices:
            child = current.copy()
            child[i] = choices & -choices
            choices ^= child[i]
            stop = search(child, i)
            if stop:
                return stop
        return None

    stop = search(domains, None)
    if len(solutions) >= 2:
        status = "ambiguous"
    elif stop:
        status = "timeout"
    else:
        status = "unique" if solutions else "inconsistent"
    forced = {}
    if not stop and solutions:
        forced = {k: v for k, v in solutions[0].items() if all(s[k] == v for s in solutions[1:])}
    return dict(
        status=status,
        assignment=solutions[0].copy() if status == "unique" else None,
        solutions=solutions,
        forced=forced,
        nodes=nodes,
        exhaustive=stop is None,
        stop=stop,
    )
