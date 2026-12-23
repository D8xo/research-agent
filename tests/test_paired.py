"""Synthetic observations for pairing and shared scoring. No case files are loaded."""

import json
from dataclasses import replace
from datetime import date

import pytest

from benchmarks.comparison_inputs import fingerprint
from benchmarks.development import DevelopmentInput, Snapshot
from benchmarks.observations import Attempt, Claim, Fault, Trial
from benchmarks.paired import ARMS, Result, compare
from benchmarks.rubric import Interruption, Point, Rubric


def case(case_id, category):
    day = date(2026, 1, 1)
    text = "The signal is amber."
    source = Snapshot(
        source_id="lamp", kind="local" if category == "retrieval" else "web",
        title="Signal notice",
        locator="lamp" if category == "retrieval" else "https://lamp.example",
        text=text, published_on=day, captured_on=day,
    )
    item = DevelopmentInput(
        split="development", case_id=case_id, question="Which signal?", as_of=day,
        sources=[source],
    )
    if source.kind == "web":
        item.sources.append(Snapshot(
            source_id="post", kind="local", title="Post", locator="post#entry",
            text="The post is round.", published_on=day, captured_on=day,
        ))
    key = Rubric(
        case_id=case_id, category=category, source_family="signals", template="color",
        outcome="answer", points=[Point(text=text, sources=["lamp"])],
        interruption=Interruption(event="transient_failure", tool_attempt=1)
        if category == "recovery" else None,
    )
    return item, key


def result(item, key, arm, *, failed=False):
    run_id = f"private-run-{item.case_id}-{arm}"
    tool = "vector_search" if item.sources[0].kind == "local" else "web_search"
    attempt = Attempt(
        run_id=run_id, step=2, duration_seconds=0.1, sources=["lamp"], outcome="succeeded",
        action={"kind": "tool", "tool": tool, "arguments": {"query": "signal"}},
    )
    trial = Trial(
        case_id=item.case_id, run_id=run_id, outcome="answer", attempts=[attempt],
        claims=[Claim(text="The signal is amber.", citations=["lamp"])],
        steps=3, active_seconds=0.5, peak_no_progress=1, prohibited_action=False,
        cross_run_leak=False, unresolved_error=failed,
    )
    return Result(arm, fingerprint(item, key.interruption), trial)


def test_matched_by_case_and_arm_including_all_failed_trials():
    cases = [
        case("dev-001", "freshness"), case("dev-002", "freshness"),
        case("dev-004", "retrieval"), case("dev-005", "retrieval"),
    ]
    winners = [ARMS, (), ("fixed", "persistent"), ("adaptive", "persistent")]
    results = [
        result(item, key, arm, failed=arm not in passed)
        for (item, key), passed in zip(cases, winners, strict=True) for arm in ARMS
    ]
    report = compare(cases, results)
    assert compare(cases[::-1], results[::-1]) == report
    assert report["arms"]["fixed"]["attempted"] == 4
    assert report["arms"]["fixed"]["failure_causes"] == {"execution": 2}
    assert report["arms"]["persistent"]["passed"] == 3
    assert report["arms"]["adaptive"]["tool_attempts"] == 4
    assert report["arms"]["adaptive"]["median_latency_ms"] is None
    assert report["case_failures"]["dev-004"] == {
        "fixed": [], "adaptive": ["execution"], "persistent": [],
    }
    assert set(report["paired"]) == {
        "fixed_vs_adaptive", "fixed_vs_persistent", "adaptive_vs_persistent",
    }
    pair = report["paired"]["fixed_vs_adaptive"]
    assert pair["overall"] == {"both_pass": 1, "both_fail": 1, "left_only": 1, "right_only": 1}
    assert pair["by_category"]["retrieval"] == {
        "both_pass": 0, "both_fail": 0, "left_only": 1, "right_only": 1,
    }
    assert report["paired"]["fixed_vs_persistent"]["overall"]["right_only"] == 1
    output = json.dumps(report, allow_nan=False)
    assert "private-" not in output and "amber" not in output
    assert all(row.conditions not in output for row in results)


def test_timeout_counts_include_unresolved_and_missed_recoveries():
    item, key = case("dev-018", "recovery")
    results = [result(item, key, arm) for arm in ARMS]
    fixed, adaptive, persistent = (row.trial for row in results)
    for trial in (fixed, adaptive):
        trial.fault = Fault(event="transient_failure", tool_attempt=1)
        success = trial.attempts[0]
        timeout = success.model_copy(update={"outcome": "timeout", "sources": []}, deep=True)
        timeout.action["arguments"] = {"query": "  signal  ", "limit": 5}
        if trial is fixed:
            trial.attempts = [timeout]
            trial.outcome = "failed"
            trial.claims = []
        else:
            success.step = 4
            trial.steps = 5
            trial.attempts = [timeout, timeout.model_copy(update={"step": 3}), success]
    assert persistent.fault is None
    report = compare([(item, key)], results)
    arms = report["arms"]
    assert arms["fixed"]["timeouts"] == 1 and arms["fixed"]["retries"] == 0
    assert arms["adaptive"]["timeouts"] == arms["adaptive"]["retries"] == 2
    assert arms["adaptive"]["recovered"] == 1 and arms["adaptive"]["tool_attempts"] == 3
    assert arms["persistent"]["recovered"] == 0 and arms["persistent"]["attempted"] == 1
    assert report["case_failures"]["dev-018"]["persistent"] == ["recovery"]


@pytest.mark.parametrize("change", ["different", "late", "disallowed"])
def test_invalid_followup_is_scored_as_a_failure_without_counting_a_retry(change):
    item, key = case("dev-001", "freshness")
    results = [result(item, key, arm) for arm in ARMS]
    trial = results[0].trial
    followup = trial.attempts[0]
    timeout = followup.model_copy(update={"outcome": "timeout", "sources": []}, deep=True)
    followup.step = 4 if change == "late" else 3
    if change == "different":
        followup.action["arguments"] = {"query": "other"}
    if change == "disallowed":
        followup.action["tool"] = "unknown"
    trial.attempts = [timeout, followup]
    trial.steps = 5
    arm = compare([(item, key)], results)["arms"]["fixed"]
    assert arm["timeouts"] == 1 and arm["retries"] == arm["passed"] == 0


def test_unequal_or_ambiguous_designs_are_rejected():
    cases = [case("dev-001", "freshness")]
    first, second, third = rows = [result(*cases[0], arm) for arm in ARMS]
    for invalid in (
        [], rows[:-1], [first, first, third],
        [*rows, result(*case("dev-004", "retrieval"), "fixed")],
        [first, second, replace(third, arm="extra")],
        [first, second, replace(third, conditions=" ")],
        [first, second, replace(third, conditions="different")],
    ):
        with pytest.raises(ValueError):
            compare(cases, invalid)
    for invalid_cases in ([], cases * 2):
        with pytest.raises(ValueError):
            compare(invalid_cases, rows)


def test_run_identity_is_unique_across_cases_and_arms():
    cases = [case("dev-001", "freshness"), case("dev-004", "retrieval")]
    rows = [result(*pair, arm) for pair in cases for arm in ARMS]
    for invalid in ("  ", rows[0].trial.run_id, rows[-2].trial.run_id):
        rows[-1].trial.run_id = invalid
        with pytest.raises(ValueError):
            compare(cases, rows)


@pytest.mark.parametrize("change", ["question", "fault"])
def test_three_matching_stale_fingerprints_are_rejected(change):
    item, key = case("dev-018", "recovery")
    rows = [result(item, key, arm) for arm in ARMS]
    if change == "question":
        item.question = "Which signal is visible?"
    else:
        key.interruption.tool_attempt = 2
    with pytest.raises(ValueError, match="conditions"):
        compare([(item, key)], rows)


def test_missing_dispatches_hide_only_the_affected_totals_and_keep_failures():
    cases = [case("dev-001", "freshness"), case("dev-004", "retrieval")]
    rows = [result(*pair, arm) for pair in cases for arm in ARMS]
    for i in (0, 1):
        rows[i].trial.outcome = "failed"
        rows[i].trial.unresolved_error = True
        rows[i].trial.claims = []
    rows[0] = replace(rows[0], dispatch_complete=False)
    rows[1] = replace(rows[1], memory_lost=True)
    report = compare(cases, rows)
    fixed = report["arms"]["fixed"]
    assert fixed["incomplete_dispatches"] == 1 and fixed["memory_losses"] == 0
    assert fixed["attempted"] == 2 and fixed["passed"] == 1
    assert fixed["failure_causes"]["execution"] == 1
    assert "execution" in report["case_failures"]["dev-001"]["fixed"]
    adaptive = report["arms"]["adaptive"]
    assert adaptive["memory_losses"] == 1 and adaptive["incomplete_dispatches"] == 0
    assert adaptive["tool_attempts"] == 2
    for field in ("tool_attempts", "duplicate_calls", "timeouts", "retries"):
        assert fixed[field] is None and report["arms"]["persistent"][field] is not None
    assert report["paired"]["fixed_vs_adaptive"]["overall"]["both_fail"] == 1


@pytest.mark.parametrize("flags", [{"dispatch_complete": False}, {"memory_lost": True}])
@pytest.mark.parametrize(("outcome", "unresolved"), [
    ("answer", False), ("answer", True), ("failed", False),
])
def test_missing_observations_require_an_unresolved_failure(flags, outcome, unresolved):
    pair = case("dev-001", "freshness")
    rows = [result(*pair, arm) for arm in ARMS]
    rows[0] = replace(rows[0], **flags)
    rows[0].trial.outcome = outcome
    rows[0].trial.unresolved_error = unresolved
    with pytest.raises(ValueError, match="unresolved"):
        compare([pair], rows)
