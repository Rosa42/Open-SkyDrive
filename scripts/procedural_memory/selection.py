"""Select a reviewed V1 method without importing an executor or opening an effects journal."""

from __future__ import annotations

from dataclasses import dataclass

from .catalog import Catalog
from .contract import Pattern, Profile
from .release import ensure_current


class ValidationRequired(ValueError):
    """No otherwise eligible program waits for positive validation."""


class UncertainProgram(ValueError):
    """An unknown-heavy winner requires independent revalidation. Never pick a runner-up."""


@dataclass(frozen=True)
class GuardCondition:
    """Conditional veto only. Even a satisfied wait requires a fresh host check."""

    mid: str
    version: int
    when: str
    wait_for: str
    restriction: str


@dataclass(frozen=True)
class Selection:
    profile: Profile
    identity: str
    epoch: int
    program: str | None
    version: int
    pattern: Pattern
    candidates: tuple[str, ...]

    rules: tuple[str, ...]
    recoveries: tuple[str, ...]
    semantics: tuple[str, ...]

    @property
    def used_versions(self):
        return self.candidates[:1] + self.rules + self.recoveries + self.semantics


@dataclass(frozen=True)
class Review:
    choice: Selection
    conditions: tuple[GuardCondition, ...]
    validation_required: bool


def select(catalog: Catalog, profile: Profile, button: int, *, root, clock, require_valid=False) -> Selection:
    """The host chooses the effect. A missing program is NOT an executable recommendation.

    The existing explicit desktop path can preview the original field order in that
    case. Read-only integrations must hand control back to their caller instead.
    """
    result = review(catalog, profile, button, root=root, clock=clock, require_valid=require_valid)
    if result.validation_required:
        raise ValidationRequired("no eligible method waits for validation")
    return result.choice


def review(
    catalog: Catalog, profile: Profile, button: int, *, root, clock, require_valid=False, guards_only=False
) -> Review:
    """Read conditions and candidate IDs in one checked snapshot, including a no-winner outcome."""
    expected = tuple(range(len(profile.fields)))
    fallback = Pattern("program", expected, button, "none", "any")
    fallback.check(profile)
    with catalog.planning(profile.key, button) as current:
        epoch = current.epoch()
        constraints = current.guards(profile.key, button)
        programs = [] if guards_only else current.rank(profile.key, button=button, now=clock())
        related = [] if guards_only else current.related(profile.key, button)
        rows = []
        skipped_unvalidated = False
        for entry in programs:
            p = entry.pattern
            p.check(profile)
            if p.button == button and sorted(p.fields) == list(expected) and p.when == "any":
                if require_valid and p.wait_for != "valid":
                    skipped_unvalidated = True
                    continue
                rows.append(entry)
                if len(rows) >= 20:
                    break
        winner = rows[0] if rows else None
        if winner and current.uncertain(winner.mid, now=clock()):
            raise UncertainProgram("近期结果不明比例过高，须独立重验程序")
        for entry in constraints + related:
            entry.pattern.check(profile)
        result = Selection(
            profile,
            catalog.identity(),
            epoch,
            winner.mid if winner else None,
            winner.version if winner else 0,
            winner.pattern if winner else fallback,
            tuple(row.mid for row in rows),
            tuple(row.mid for row in constraints),
            tuple(
                row.mid
                for row in related
                if row.pattern.kind == "recovery" and row.pattern.when == "checking" and row.pattern.wait_for == "valid"
            ),
            tuple(
                row.mid
                for row in related
                if row.pattern.kind == "semantic" and sorted(row.pattern.fields) == list(expected)
            ),
        )
        inspected = tuple(e for e in rows[:1] + constraints + related if e.mid in result.used_versions)
        ensure_current(root, result.identity, result.used_versions, now=clock(), entries=inspected)
        conditions = tuple(
            GuardCondition(
                e.mid,
                e.version,
                e.pattern.when,
                e.pattern.wait_for,
                "REOBSERVE" if e.pattern.wait_for == "valid" else "STOP",
            )
            for e in constraints
        )
        return Review(result, conditions, winner is None and skipped_unvalidated)
