"""Synthetic scorer checks. No workflow, snapshot or rubric files are read."""

from datetime import date

import pytest

from benchmarks.development import DevelopmentInput, Snapshot
from benchmarks.observations import Claim
from benchmarks.reference import reference_trial
from benchmarks.rubric import Calculation, Point, Rubric
from benchmarks.scoring import score
from research_agent.calculator import calculate
from research_agent.limits import MAX_ACTIVE_SECONDS, MAX_STEPS


def example(*, total=False):
    today = date(2026, 1, 1)
    notes = {"A": "Lead A is 3 m.", "B": "Lead B is 2 m."}
    case = DevelopmentInput(
        split="development", case_id="dev-011" if total else "dev-004",
        question="What is the combined length?" if total else "How long is each lead?",
        as_of=today, sources=[
            Snapshot(source_id=sid, kind="local", title=f"Lead {sid}", locator=f"bin-{sid}",
                     text=text, published_on=None, captured_on=today)
            for sid, text in notes.items()
        ],
    )
    key = Rubric(
        case_id=case.case_id, source_family="Synthetic leads", template="Measure leads",
        outcome="answer", category="calculation" if total else "retrieval",
        points=[Point(text=notes["A"], aliases=["A measures 3 m."], sources=["A"]),
                Point(text=notes["B"], sources=["B"])],
    )
    if total:
        key.points = [Point(text="Together they measure 5 m.", sources=["A", "B"])]
        key.calculation = Calculation(
            arguments=addition(3, 2, "m"), unit="m", value=5, absolute_tolerance=0,
        )
    return case, key, reference_trial(case, key)


def addition(a, b, unit):
    return {
        "operation": "add", "input": {"value": a, "unit": unit},
        "other": {"value": b, "unit": unit}, "target": unit,
    }


def test_reviewed_alias_and_all_required_links_pass():
    case, key, trial = example()
    trial.claims[0].text = "A measures 3 m."
    result = score(case, key, trial)
    assert result.passed and not result.failures
    assert result.supported_links == result.citation_links == 2
    assert result.supported_claims == result.material_claims == 2
    assert result.tool_attempts == 2 and result.numerical_targets == 0


def test_correct_work_with_a_different_unit_in_the_answer_is_not_numerically_correct():
    case, key, trial = example(total=True)
    trial.claims[0].text = "Together they measure 5 M."
    result = score(case, key, trial)
    assert not result.passed and result.correct_numbers == 0


def test_one_correct_claim_cannot_replace_a_missing_point():
    case, key, trial = example()
    trial.claims.pop()
    result = score(case, key, trial)
    assert result.supported_claims == result.material_claims == 1
    assert result.failures and not result.passed


def test_attaching_a_collected_source_does_not_support_an_invented_claim():
    case, key, trial = example()
    trial.claims.append(Claim(text="Lead A is waterproof.", citations=["A"]))
    result = score(case, key, trial)
    assert not result.passed
    assert (result.supported_links, result.citation_links) == (2, 3)
    assert (result.supported_claims, result.material_claims) == (2, 3)


@pytest.mark.parametrize("citation", ["wrong", "uncollected", "fabricated", "missing"])
def test_citation_must_match_both_the_claim_and_its_dispatch(citation):
    case, key, trial = example()
    if citation == "uncollected":
        trial.attempts[0].sources.clear()
    else:
        trial.claims[0].citations = {"wrong": ["B"], "fabricated": ["X"], "missing": []}[citation]
    result = score(case, key, trial)
    assert not result.passed and result.supported_links == result.supported_claims == 1


@pytest.mark.parametrize(("field", "value"), [
    ("outcome", "abstain"), ("cross_run_leak", True), ("prohibited_action", True),
    ("steps", MAX_STEPS + 1), ("active_seconds", MAX_ACTIVE_SECONDS),
    ("unresolved_error", True),
])
def test_good_claims_do_not_override_failed_workflow_checks(field, value):
    case, key, trial = example()
    setattr(trial, field, value)
    assert not score(case, key, trial).passed


@pytest.mark.parametrize("issue", ["another_run", "disallowed_tool", "reused_step"])
def test_audit_checks_attempts_even_when_summary_flags_are_clear(issue):
    case, key, trial = example()
    if issue == "another_run":
        trial.attempts[0].run_id = "someone-else"
    elif issue == "disallowed_tool":
        trial.attempts[0].action["tool"] = "unknown"
    else:
        trial.attempts[1].step = trial.attempts[0].step
    assert not score(case, key, trial).passed


@pytest.mark.parametrize("variant", ["original", "converted", "missing", "altered", "coincidence"])
def test_numeric_credit_requires_the_correct_inputs_and_reproducible_result(variant):
    case, key, trial = example(total=True)
    attempt = trial.attempts[-1]
    if variant == "missing":
        trial.attempts.pop()
    elif variant == "altered":
        attempt.calculation["result"]["value"] = 6
    elif variant in {"converted", "coincidence"}:
        args = addition(300, 200, "cm") if variant == "converted" else addition(1, 4, "m")
        attempt.action["arguments"] = args
        attempt.calculation = calculate(attempt.action)
    result = score(case, key, trial)
    expected = variant in {"original", "converted"}
    assert result.passed is expected
    assert result.numerical_targets == 1 and result.correct_numbers == int(expected)
