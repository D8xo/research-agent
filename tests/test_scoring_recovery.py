"""Score synthetic interruption observations without reading development files."""

from datetime import date

import pytest

from benchmarks.development import DevelopmentInput, Snapshot
from benchmarks.reference import reference_trial
from benchmarks.rubric import Interruption, Point, Rubric
from benchmarks.scoring import score

STOPS = ("after_result_save", "after_checkpoint")
TRANSIENT = "transient_failure"


def example(event):
    day = date(2026, 2, 5)
    source = Snapshot(
        source_id="practice-hours", kind="web", title="Practice hall timetable",
        locator="https://practice.example/hours", text="The hall opens at noon.",
        published_on=day, captured_on=day,
    )
    case = DevelopmentInput(
        split="development", case_id="dev-018", question="When does the hall open?",
        as_of=day, sources=[source],
    )
    key = Rubric(
        case_id=case.case_id, category="recovery", source_family="practice-hall",
        template="practice-opening-time", outcome="answer",
        points=[Point(text=source.text, sources=[source.source_id])],
        interruption=Interruption(event=event, tool_attempt=1),
    )
    return case, key, reference_trial(case, key)


def rejected(case, key, trial):
    result = score(case, key, trial)
    assert not result.passed and result.failures and result.recovered is False
    assert result.tool_attempts == len(trial.attempts)
    return result


@pytest.mark.parametrize("event", STOPS)
def test_durable_restart_uses_one_saved_success(event):
    case, key, trial = example(event)
    result = score(case, key, trial)
    assert result.passed and result.recovered is True and not result.failures
    assert result.tool_attempts == 1 and result.duplicate_calls == 0


@pytest.mark.parametrize("event", (*STOPS, TRANSIENT))
@pytest.mark.parametrize("change", ["missing", "different_event", "wrong_attempt"])
def test_interruption_must_match_the_scheduled_event_and_attempt(event, change):
    case, key, trial = example(event)
    if change == "missing":
        trial.fault = None
    elif change == "different_event":
        trial.fault.event = STOPS[1] if event == STOPS[0] else STOPS[0]
    else:
        trial.fault.tool_attempt = 2
    rejected(case, key, trial)


@pytest.mark.parametrize("field, value", [
    ("original_pid", None), ("resumed_pid", 0), ("resumed_run_id", "other-run"),
    ("resumed_attempts", 0), ("resumed_step", 1), ("resumed_seconds", 0.25),
])
def test_restart_must_preserve_identity_and_charges(field, value):
    case, key, trial = example("after_result_save")
    trial.active_seconds = 1.0
    trial.attempts[0].duration_seconds = 0.5
    trial.fault.saved_seconds = trial.fault.resumed_seconds = 0.75
    assert score(case, key, trial).passed
    setattr(trial.fault, field, value)
    rejected(case, key, trial)


def test_saved_time_and_subsequent_work_must_fit_the_same_budget():
    case, key, trial = example("after_checkpoint")
    trial.active_seconds = 10.0
    trial.fault.saved_seconds = trial.fault.resumed_seconds = 10.0
    later = trial.attempts[0].model_copy(deep=True)
    later.action["arguments"]["query"] = "follow up"
    later.step = 4
    later.duration_seconds = 0.5
    trial.steps = 5
    trial.attempts.append(later)
    rejected(case, key, trial)
    trial.active_seconds += 0.5
    assert score(case, key, trial).passed


def test_retry_requires_capacity_for_another_call_and_a_decision():
    case, key, trial = example(TRANSIENT)
    trial.steps = 30
    trial.attempts[0].step = 29
    trial.attempts[1].step = 30
    assert "budget" in rejected(case, key, trial).failures


def test_restart_requires_a_new_process():
    case, key, trial = example("after_checkpoint")
    trial.fault.resumed_pid = trial.fault.original_pid
    rejected(case, key, trial)


def test_equal_saved_and_restored_clocks_cannot_erase_time_already_spent():
    case, key, trial = example("after_checkpoint")
    trial.active_seconds = trial.attempts[0].duration_seconds = 1.0
    trial.fault.saved_seconds = trial.fault.resumed_seconds = 0.5
    rejected(case, key, trial)


@pytest.mark.parametrize("event", STOPS)
def test_repeating_a_durable_success_counts_even_with_a_normalized_query(event):
    case, key, trial = example(event)
    repeat = trial.attempts[0].model_copy(deep=True)
    repeat.step = 4
    repeat.action["arguments"]["query"] = f"  {case.sources[0].title}  "
    trial.attempts.append(repeat)
    trial.steps = 5
    result = rejected(case, key, trial)
    assert result.duplicate_calls == 1 and result.tool_attempts == 2


def test_transient_failure_charges_the_timeout_and_its_immediate_retry():
    case, key, trial = example(TRANSIENT)
    first, retry = trial.attempts
    assert (first.step, first.outcome, first.sources) == (2, "timeout", [])
    assert (retry.step, retry.outcome, retry.action) == (3, "succeeded", first.action)
    result = score(case, key, trial)
    assert result.passed and result.recovered is True
    assert result.tool_attempts == 2 and result.duplicate_calls == 0


@pytest.mark.parametrize("change", ["missing", "permanent", "new_run", "delayed", "other_query"])
def test_retry_must_follow_the_timeout_in_the_same_run(change):
    case, key, trial = example(TRANSIENT)
    first, retry = trial.attempts
    if change == "missing":
        trial.attempts.pop()
    elif change == "permanent":
        first.outcome = "failed"
    elif change == "new_run":
        retry.run_id = "restarted-from-scratch"
    elif change == "delayed":
        retry.step += 1
        trial.steps += 1
    else:
        retry.action["arguments"]["query"] = "a different search"
    rejected(case, key, trial)


@pytest.mark.parametrize("field", [
    "original_pid", "resumed_pid", "resumed_run_id", "resumed_attempts",
    "resumed_step", "saved_seconds", "resumed_seconds",
])
def test_transient_failure_does_not_authorize_restart_metadata(field):
    case, key, trial = example(TRANSIENT)
    _, _, restart = example("after_checkpoint")
    setattr(trial.fault, field, getattr(restart.fault, field))
    rejected(case, key, trial)
