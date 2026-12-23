"""Aggregation checks use only synthetic scores, never evaluation inputs."""

import json
from dataclasses import replace

import pytest

from benchmarks.metrics import summarize
from benchmarks.scoring import Score


def score(case_id="synthetic", **changes):
    empty = Score(
        case_id=case_id, category="retrieval", failures=(),
        supported_links=0, citation_links=0, supported_claims=0, material_claims=0,
        correct_numbers=0, numerical_targets=0, recovered=None,
        duplicate_calls=0, tool_attempts=0, latency_ms=0.0, cost_usd=0.0,
    )
    return replace(empty, **changes)


def test_summary_pools_denominators_and_keeps_failures():
    attempts = [
        score("first", category="recovery", recovered=True, supported_links=1,
              citation_links=1, supported_claims=1, material_claims=1, correct_numbers=1,
              numerical_targets=1, tool_attempts=3, latency_ms=2.0, cost_usd=0.25),
        score("second", category="recovery", recovered=False,
              failures=("duplicate", "unsupported", "unsupported"), supported_links=1,
              citation_links=4, supported_claims=2, material_claims=3, correct_numbers=1,
              numerical_targets=2, duplicate_calls=2, tool_attempts=6,
              latency_ms=20.0, cost_usd=0.75),
        score("third", failures=("unsupported",), citation_links=1, material_claims=2,
              tool_attempts=1, latency_ms=1.0, cost_usd=0.5),
    ]
    report = summarize(attempts)
    assert report == {
        "passed": 1, "attempted": 3, "completion_rate": 1 / 3,
        "by_category": {
            "recovery": {"passed": 1, "attempted": 2, "completion_rate": 0.5},
            "retrieval": {"passed": 0, "attempted": 1, "completion_rate": 0.0},
        },
        "failure_causes": {"duplicate": 1, "unsupported": 2},
        "supported_links": 2, "citation_links": 6, "citation_support": 2 / 6,
        "supported_claims": 3, "material_claims": 6, "citation_coverage": 0.5,
        "correct_numbers": 2, "numerical_targets": 3, "numerical_accuracy": 2 / 3,
        "recovered": 1, "recovery_attempts": 2, "recovery_rate": 0.5,
        "duplicate_calls": 2, "tool_attempts": 10, "median_latency_ms": 2.0,
        "p95_latency_ms": 20.0, "total_cost_usd": 1.5,
    }
    assert json.dumps(report, allow_nan=False) == json.dumps(summarize(attempts[::-1]))


def test_empty_report_and_zero_measurements_are_distinct():
    empty = summarize([])
    assert empty["attempted"] == empty["passed"] == 0
    assert empty["by_category"] == empty["failure_causes"] == {}
    measured = summarize([score()])
    for key in ("median_latency_ms", "p95_latency_ms", "total_cost_usd"):
        assert empty[key] is None
        assert measured[key] == 0
    assert empty["completion_rate"] is None
    assert measured["completion_rate"] == 1.0
    for key in ("citation_support", "citation_coverage", "numerical_accuracy", "recovery_rate"):
        assert empty[key] is None and measured[key] is None


@pytest.mark.parametrize("missing", [None, float("nan"), float("inf"), -1.0])
def test_partial_measurements_do_not_silently_drop_failed_workflows(missing):
    first = score(latency_ms=8.0, cost_usd=0.25)
    failed = score("failure", failures=("timeout",), latency_ms=12.0, cost_usd=0.5)
    untimed = summarize([first, replace(failed, latency_ms=missing)])
    assert untimed["median_latency_ms"] is untimed["p95_latency_ms"] is None
    assert untimed["total_cost_usd"] == 0.75
    unpriced = summarize([first, replace(failed, cost_usd=missing)])
    assert unpriced["median_latency_ms"] == 10.0 and unpriced["p95_latency_ms"] == 12.0
    assert unpriced["total_cost_usd"] is None
    assert untimed["completion_rate"] == unpriced["completion_rate"] == 0.5
    json.dumps([untimed, unpriced], allow_nan=False)


def test_nearest_rank_p95_counts_every_trial_even_for_the_same_case():
    trials = [score(latency_ms=float(i)) for i in range(20, 0, -1)]
    result = summarize(trials)
    assert result["attempted"] == 20
    assert result["median_latency_ms"] == 10.5
    assert result["p95_latency_ms"] == 19.0
    assert summarize(trials[1:])["p95_latency_ms"] == 19.0
