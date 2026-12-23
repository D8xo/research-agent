"""Aggregate all attempts for one configuration, without loading cases or answers."""

from collections import Counter
from collections.abc import Sequence
from math import ceil, fsum, isfinite
from statistics import median

from .scoring import Score


def _rate(hits: int, total: int) -> float | None:
    return hits / total if total else None


def _completion(passed: int, attempted: int) -> dict:
    return {
        "passed": passed,
        "attempted": attempted,
        "completion_rate": _rate(passed, attempted),
    }


def summarize(scores: Sequence[Score]) -> dict:
    """Pool counts across attempts. Missing measurements invalidate their whole metric."""
    attempted = Counter(score.category for score in scores)
    passed = Counter(score.category for score in scores if score.passed)
    # Count affected workflows once per cause, even when several claims failed.
    failures = Counter(cause for score in scores for cause in set(score.failures))
    links = sum(score.citation_links for score in scores)
    supported_links = sum(score.supported_links for score in scores)
    claims = sum(score.material_claims for score in scores)
    supported_claims = sum(score.supported_claims for score in scores)
    targets = sum(score.numerical_targets for score in scores)
    correct = sum(score.correct_numbers for score in scores)
    recovery_attempts = sum(score.recovered is not None for score in scores)
    recovered = sum(score.recovered is True for score in scores)

    latencies = sorted(score.latency_ms for score in scores if score.latency_ms is not None)
    costs = [score.cost_usd for score in scores if score.cost_usd is not None]
    median_ms = p95_ms = total_cost = None
    if latencies and len(latencies) == len(scores) and all(
        isfinite(t) and t >= 0 for t in latencies
    ):
        median_ms = median(latencies)
        # Nearest rank is one-based. Never interpolate away a slow failed attempt.
        p95_ms = latencies[ceil(0.95 * len(latencies)) - 1]
    if costs and len(costs) == len(scores) and all(isfinite(c) and c >= 0 for c in costs):
        total_cost = fsum(costs)

    return {
        **_completion(passed.total(), len(scores)),
        "by_category": {
            name: _completion(passed[name], attempted[name]) for name in sorted(attempted)
        },
        "failure_causes": dict(sorted(failures.items())),
        "supported_links": supported_links,
        "citation_links": links,
        "citation_support": _rate(supported_links, links),
        "supported_claims": supported_claims,
        "material_claims": claims,
        "citation_coverage": _rate(supported_claims, claims),
        "correct_numbers": correct,
        "numerical_targets": targets,
        "numerical_accuracy": _rate(correct, targets),
        "recovered": recovered,
        "recovery_attempts": recovery_attempts,
        "recovery_rate": _rate(recovered, recovery_attempts),
        "duplicate_calls": sum(score.duplicate_calls for score in scores),
        "tool_attempts": sum(score.tool_attempts for score in scores),
        "median_latency_ms": median_ms,
        "p95_latency_ms": p95_ms,
        "total_cost_usd": total_cost,
    }
