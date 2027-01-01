"""Transparent preference estimates for already-authorized, interchangeable programs.

No scores here are permission, applicability, or an estimate of causal effect.
The unselected alternatives have no outcome and get no update.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp2

DAY_MS = 86_400_000
RECENT_MS = 7 * DAY_MS
DORMANT_MS = 30 * DAY_MS
HALF_LIFE_MS = 3 * DAY_MS
RECENT_LIMIT = 64
HALF_LIFE_USES = 10
REVIEW_WINDOW = 16


def needs_review(outcomes):
    """Flag missing evidence, independently of success rates or preference scores."""
    return len(outcomes) >= 6 and outcomes.count("unknown") * 2 >= len(outcomes)


@dataclass(frozen=True)
class Estimate:
    score: float
    confidence: float
    effective_success: float
    effective_failure: float
    effective_unknown: float
    posterior: float
    vote_adjustment: float
    uncertainty_cost: float

    def details(self):
        return {
            **{k: round(v, 8) for k, v in asdict(self).items()},
            "prior": [1, 1],
            "half_life_ms": HALF_LIFE_MS,
            "half_life_uses": HALF_LIFE_USES,
            "history_limit": RECENT_LIMIT,
        }


def estimate(recent, source_count: int, *, now: int) -> Estimate:
    """Input ordered newest first, one row per use, at most RECENT_LIMIT.

    Two clocks allow drift both during a burst and after a long absence.
    Explicit preferences break close ties, bounded at five percentage points.
    Neither bare use counts nor ratings ever count as verified success.
    """
    totals = {"success": 0.0, "failure": 0.0, "unknown": 0.0}
    signed_votes = weight_votes = 0.0
    for pos, (used, outcome, vote) in enumerate(recent):
        if used > now:
            raise ValueError("future observation")
        w = exp2((used - now) / HALF_LIFE_MS - pos / HALF_LIFE_USES)
        totals[outcome] += w
        if vote is not None:
            signed_votes += w if vote else -w
            weight_votes += w

    success, failure, unknown = (totals[key] for key in ("success", "failure", "unknown"))
    known = success + failure
    total = known + unknown
    posterior = (1.0 + success) / (2.0 + known)
    adjustment = 0.05 * signed_votes / (2.0 + weight_votes)
    uncertainty = 0.20 * unknown / (2.0 + total)
    # Independent source support is a reliability signal, never a positive reward.
    confidence = (known + min(4, source_count) * 0.25) / (2.0 + total)
    score = max(0.0, min(1.0, posterior + adjustment - uncertainty))
    return Estimate(score, confidence, success, failure, unknown, posterior, adjustment, uncertainty)
