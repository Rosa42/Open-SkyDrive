"""Experimental, offline, one-step focus preferences. No executor or recording service.

A trusted caller supplies independently scoped, reviewed synthetic observations.
No judgment about real application identity, permissions or a terminal score is
possible here. Rebuild from allowed sources before a fold or after withdrawal.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from .symbols import assert_id

ROLES = ("label", "field")
LAYOUTS = ("above", "left")


@dataclass(frozen=True)
class Episode:
    """One verified focus attempt, possibly followed by a verified correction."""

    origin: str
    family: str
    layout: str
    first: str
    outcome: str  # focused / corrected / neither / unknown

    def __post_init__(self):
        assert_id(self.origin)
        assert_id(self.family)
        if (
            self.layout not in LAYOUTS
            or self.first not in ROLES
            or self.outcome not in ("focused", "corrected", "neither", "unknown")
        ):
            raise ValueError("invalid focus transition")


@dataclass(frozen=True)
class Preference:
    """Role only. Never a coordinate, text value, executable action or assertion of focus."""

    layout: str
    role: str
    support: int
    total: int


@dataclass(frozen=True)
class Snapshot:
    local: tuple[tuple[str, str, Preference | None], ...]
    shared: tuple[Preference, ...]

    def schemas(self) -> Snapshot:
        """Remove local instances. Call freeze with source-only data BEFORE exporting."""
        return Snapshot((), self.shared)

    def prefer(self, family: str, layout: str, *, target_bound: bool, vacant: bool, ledger_clear: bool):
        if target_bound is not True or vacant is not True or ledger_clear is not True:
            return None
        assert_id(family)
        if layout not in LAYOUTS:
            return None
        for source, relation, hint in self.local:
            if (source, relation) == (family, layout):
                # An inconclusive local observation overrides a broad default.
                return hint
        return next((x for x in self.shared if x.layout == layout), None)


def _local(layout, episodes):
    # A failed label click alone does not prove that the field works. Only
    # credit an alternative that was observed to focus this very object.
    votes = Counter()
    for row in episodes:
        if row.outcome == "focused":
            votes[row.first] += 1
        elif row.outcome == "corrected":
            votes["field" if row.first == "label" else "label"] += 1
    for role, hits in votes.items():
        if hits >= 2 and 4 * hits >= 3 * len(episodes):
            return Preference(layout, role, hits, len(episodes))
    return None


def freeze(records, *, allowed_families: frozenset[str], excluded_families: frozenset[str]) -> Snapshot:
    """Whitelist audited origins' families, exclude targets first, then recompute votes."""
    if not isinstance(allowed_families, frozenset) or not isinstance(excluded_families, frozenset):
        raise ValueError("immutable source boundaries required")
    for key in allowed_families | excluded_families:
        assert_id(key)
    if allowed_families & excluded_families:
        raise ValueError("target in source set")
    origins = {}
    buckets = defaultdict(list)
    for item in records:
        if type(item) is not Episode or item.family not in allowed_families:
            raise ValueError("unaudited source")
        if item.origin in origins:
            if origins[item.origin] != item:
                raise ValueError("conflicting provenance")
            continue
        origins[item.origin] = item
        buckets[item.family, item.layout].append(item)
    local = tuple((family, layout, _local(layout, rows)) for (family, layout), rows in sorted(buckets.items()))
    shared = []
    for layout in LAYOUTS:
        votes = [p for _, rel, p in local if rel == layout]
        # One vote per family. Require three agreeing families, not three replays.
        if len(votes) >= 3 and all(p and p.role == votes[0].role for p in votes):
            shared.append(Preference(layout, votes[0].role, len(votes), len(votes)))
    return Snapshot(local, tuple(shared))
