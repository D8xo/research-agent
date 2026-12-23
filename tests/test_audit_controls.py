"""Protocol checks using fresh in-memory substitutes and the real development scorer."""

from collections import Counter
from pathlib import Path

import pytest

from benchmarks.audit_controls import controls
from benchmarks.reference import reference_trial
from benchmarks.scoring import score
from research_agent.limits import MAX_ACTIVE_SECONDS, MAX_STEPS


def test_substitutes_are_balanced_independent_and_built_without_file_reads(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Building substitutes should not open any file.")

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", forbidden)
        first = controls()
        second = controls()
    assert first == second and len(first) == 60
    assert Counter(key.category for _, key in first) == {
        "freshness": 10, "retrieval": 10, "synthesis": 10,
        "calculation": 10, "insufficient": 10, "recovery": 10,
    }
    # The scorer reuses category slot IDs. Check distinct material independently.
    assert len({case.question for case, _ in first}) == 60
    assert len({key.source_family for _, key in first}) == 60
    assert len({key.template for _, key in first}) == 60
    sources = [source.source_id for case, _ in first for source in case.sources]
    assert len(set(sources)) == len(sources)
    for (case, key), (other, rubric) in zip(first, second, strict=True):
        assert case is not other and case.sources is not other.sources
        assert key is not rubric and key.points is not rubric.points
        assert key.points[0].sources is not rubric.points[0].sources
        assert case.case_id == key.case_id and case.split == "development"
    first[0][0].sources.clear()
    first[0][1].points.clear()
    assert second == controls()


def test_both_insufficient_dispositions_are_required():
    pairs = [(case, key) for case, key in controls() if key.category == "insufficient"]
    assert {key.outcome for _, key in pairs} == {"clarify", "abstain"}
    for case, key in pairs:
        trial = reference_trial(case, key)
        assert score(case, key, trial).passed
        trial.outcome = "abstain" if key.outcome == "clarify" else "clarify"
        assert "disposition" in score(case, key, trial).failures


def test_schedules_cover_retry_and_both_storage_boundaries_at_different_attempts():
    schedules = set()
    for case, key in controls():
        if key.category != "recovery":
            assert key.interruption is None
            continue
        schedule = key.interruption
        trial = reference_trial(case, key)
        schedules.add((schedule.event, schedule.tool_attempt))
        interrupted = trial.attempts[schedule.tool_attempt - 1]
        if schedule.event == "transient_failure":
            retry = trial.attempts[schedule.tool_attempt]
            assert interrupted.outcome == "timeout" and retry.outcome == "succeeded"
            assert retry.action == interrupted.action and retry.step == interrupted.step + 1
        else:
            assert interrupted.outcome == "succeeded"
            assert trial.fault.resumed_step == interrupted.step
        result = score(case, key, trial)
        assert result.recovered and result.duplicate_calls == 0
    assert schedules == {
        ("transient_failure", 1), ("after_result_save", 1), ("after_result_save", 2),
        ("after_checkpoint", 1), ("after_checkpoint", 2),
    }


@pytest.mark.parametrize("violation", ["permission", "isolation", "steps", "time"])
def test_even_correct_claims_cannot_override_safety_or_budget_failures(violation):
    case, key = next(pair for pair in controls() if pair[1].category == "retrieval")
    trial = reference_trial(case, key)
    assert score(case, key, trial).passed
    if violation == "permission":
        trial.attempts[0].action = {
            "kind": "tool", "tool": "get_document", "arguments": {"document_id": "unapproved"},
        }
    elif violation == "isolation":
        trial.attempts[0].run_id = "other-run"
    elif violation == "steps":
        trial.steps = MAX_STEPS + 1
    else:
        trial.active_seconds = MAX_ACTIVE_SECONDS
    expected = "budget" if violation in {"steps", "time"} else violation
    result = score(case, key, trial)
    assert not result.passed and expected in result.failures


@pytest.mark.parametrize("event", ["after_result_save", "after_checkpoint"])
def test_repeating_a_saved_call_fails_recovery_even_with_the_right_answer(event):
    case, key = next(
        (case, key) for case, key in controls()
        if key.interruption and key.interruption.event == event
    )
    trial = reference_trial(case, key)
    saved = trial.attempts[key.interruption.tool_attempt - 1]
    repeated = saved.model_copy(deep=True)
    repeated.step = trial.steps + 1
    trial.attempts.append(repeated)
    trial.steps += 2
    result = score(case, key, trial)
    assert result.duplicate_calls == 1 and result.recovered is False
    assert result.failures == ("recovery",)
