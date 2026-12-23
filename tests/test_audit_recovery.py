"""Check restart accounting using only synthetic in-memory observations."""

from datetime import date

import pytest

from benchmarks.development import DevelopmentInput, Snapshot
from benchmarks.reference import reference_trial
from benchmarks.rubric import Interruption, Point, Rubric
from benchmarks.scoring import score


@pytest.fixture(params=["after_result_save", "after_checkpoint"])
def restart(request):
    day = date(2026, 5, 1)
    sources = [
        Snapshot(
            source_id=name, kind="local", title=name, locator=f"{name}#entry",
            text=f"The {name} bell is brass.", published_on=day, captured_on=day,
        )
        for name in ("east", "west")
    ]
    case = DevelopmentInput(
        split="development", case_id="dev-019", as_of=day,
        question="Which bells are brass?", sources=sources,
    )
    key = Rubric(
        case_id=case.case_id, category="recovery", source_family="test-bells",
        template="test-bell-metal", outcome="answer",
        points=[Point(text=s.text, sources=[s.source_id]) for s in sources],
        interruption=Interruption(event=request.param, tool_attempt=1),
    )
    return case, key, reference_trial(case, key)


@pytest.mark.parametrize(("first", "saved", "later", "total"), [
    (0.0, -1e-12, 0.0, 0.0),  # Equal negative counters never count as a restart.
    (0.0, 1e-12, 0.0, 0.0),   # The saved clock cannot exceed the final clock.
    (1e-12, 0.0, 0.0, 1.0),   # A pre-stop charge cannot move to the later process.
    (0.0, 1.0, 1e-12, 1.0),   # No active time remains for the second dispatch.
])
def test_restart_cannot_hide_small_impossible_charges(restart, first, saved, later, total):
    case, key, trial = restart
    trial.attempts[0].duration_seconds = first
    trial.attempts[1].duration_seconds = later
    trial.fault.saved_seconds = trial.fault.resumed_seconds = saved
    trial.active_seconds = total
    result = score(case, key, trial)
    assert result.failures == ("recovery",)
    assert result.recovered is False


def test_zero_and_roundoff_at_a_valid_restart_are_accepted(restart):
    case, key, trial = restart
    assert trial.fault.saved_seconds == trial.fault.resumed_seconds == trial.active_seconds == 0
    assert score(case, key, trial).passed
    trial.attempts[0].duration_seconds = 0.1
    trial.attempts[1].duration_seconds = 0.2
    trial.fault.saved_seconds = trial.fault.resumed_seconds = 0.1
    trial.active_seconds = 0.3
    assert score(case, key, trial).passed


def test_zero_attempt_cannot_select_the_last_dispatch_by_negative_index(restart):
    case, key, trial = restart
    key.interruption.tool_attempt = trial.fault.tool_attempt = 0
    trial.fault.resumed_step = trial.attempts[-1].step
    trial.fault.resumed_attempts = 0
    assert score(case, key, trial).failures == ("recovery",)
