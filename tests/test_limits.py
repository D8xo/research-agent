"""Exercise step admission and accounting without sleeping or calling any tools."""

import json

import pytest

from research_agent import create_initial_state
from research_agent.contracts import GetDocument, InvalidToolCall, WebSearch
from research_agent.limits import LimitReached, run_step


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def search(query="example"):
    return {"kind": "tool", "tool": "web_search", "arguments": {"query": query}}


@pytest.fixture
def state():
    return create_initial_state("A development question")


def attempts(state):
    return sum(state["budget"]["attempts_by_request"].values())


def test_new_runs_share_no_counters_or_active_time(state):
    clock = Clock()
    other = create_initial_state(state["question"])
    with run_step(state, search(), clock=clock) as step:
        assert isinstance(step.request, WebSearch)
        assert step.timeout_seconds == 15.0
        clock.now += 2
    assert attempts(state) == 1
    assert state["budget"]["active_seconds"] == 2
    assert other["step_count"] == 0
    assert other["budget"] == {
        "active_seconds": 0.0, "no_progress_steps": 0, "attempts_by_request": {},
    }


def test_invalid_request_costs_a_step_but_never_reaches_a_tool(state):
    with pytest.raises(InvalidToolCall):
        with run_step(state, {"kind": "tool", "tool": "shell", "arguments": {}}):
            pytest.fail("unregistered tool admitted")
    assert state["step_count"] == 1
    assert attempts(state) == 0
    assert state["budget"]["no_progress_steps"] == 1


def test_document_permission_is_checked_before_admission(state):
    raw = {"kind": "tool", "tool": "get_document", "arguments": {"document_id": "A"}}
    with pytest.raises(InvalidToolCall):
        with run_step(state, raw):
            pytest.fail("missing permissions")
    with run_step(state, raw, documents={"A": set()}) as step:
        assert isinstance(step.request, GetDocument)
        step.made_progress = True
    assert attempts(state) == 1
    assert state["budget"]["no_progress_steps"] == 0


def test_last_step_is_allowed_and_next_one_is_blocked(state):
    for _ in range(30):
        with run_step(state) as step:
            assert step.request is None
            step.made_progress = True
    with pytest.raises(LimitReached, match="Step limit"):
        with run_step(state):
            pytest.fail("step 31 admitted")
    assert state["step_count"] == 30
    assert attempts(state) == 0


def test_total_attempt_limit_includes_failed_calls_and_allows_non_tool_steps(state):
    with pytest.raises(TimeoutError):
        with run_step(state, search()):
            raise TimeoutError
    for i in range(11):
        with run_step(state, search(str(i))) as step:
            step.made_progress = True
    with pytest.raises(LimitReached, match="Tool attempt"):
        with run_step(state, search("one more")):
            pytest.fail("attempt 13 admitted")
    with run_step(state) as step:
        step.made_progress = True
    assert attempts(state) == 12


def test_retry_identity_survives_resume_and_normalizes_defaults(state):
    action = search("  sensitive-marker  ")
    for _ in range(3):
        with pytest.raises(TimeoutError):
            with run_step(state, action):
                raise TimeoutError
        # Other progress resets the stall counter but not this call's retry count.
        with run_step(state) as step:
            step.made_progress = True
        action["arguments"] = {"limit": 5, "query": "sensitive-marker"}
    resumed = json.loads(json.dumps(state, allow_nan=False))
    assert "sensitive-marker" not in json.dumps(resumed["budget"])
    with pytest.raises(LimitReached, match="Retry limit"):
        with run_step(resumed, search("sensitive-marker")):
            pytest.fail("third retry admitted")
    assert attempts(resumed) == 3
    with run_step(resumed, search("different query")) as step:
        step.made_progress = True
    assert attempts(resumed) == 4


def test_no_progress_stops_after_three_consecutive_steps(state):
    for _ in range(2):
        with run_step(state):
            pass
    with run_step(state) as step:
        step.made_progress = True
    for _ in range(3):
        with run_step(state):
            pass
    with pytest.raises(LimitReached, match="No progress"):
        with run_step(state):
            pytest.fail("stalled run continued")
    assert state["step_count"] == 6


def test_failed_step_cannot_claim_progress_or_refund_time(state):
    clock = Clock()
    with pytest.raises(RuntimeError, match="failure"):
        with run_step(state, search(), clock=clock) as step:
            clock.now += 4
            step.made_progress = True
            raise RuntimeError("failure")
    assert attempts(state) == 1
    assert state["budget"]["no_progress_steps"] == 1
    assert state["budget"]["active_seconds"] == 4


def test_late_web_response_is_rejected_and_charged(state):
    clock = Clock()
    with pytest.raises(LimitReached, match="Web search timeout"):
        with run_step(state, search(), clock=clock) as step:
            clock.now += 15
            step.made_progress = True
    assert attempts(state) == 1
    assert state["budget"]["active_seconds"] == 15
    assert state["budget"]["no_progress_steps"] == 1


def test_pause_does_not_consume_active_time_and_deadline_is_clamped(state):
    clock = Clock()
    with run_step(state, clock=clock) as step:
        clock.now += 118
        step.made_progress = True
    state["status"] = "waiting"
    clock.now += 3600
    resumed = json.loads(json.dumps(state))
    resumed["status"] = "running"
    with pytest.raises(LimitReached, match="Active time"):
        with run_step(resumed, search(), clock=clock) as step:
            assert step.timeout_seconds == 2
            clock.now += 2
    with pytest.raises(LimitReached, match="Active time"):
        with run_step(resumed, clock=clock):
            pytest.fail("exhausted run continued")
    assert resumed["budget"]["active_seconds"] == 120
    assert resumed["step_count"] == 2


def test_validation_time_can_exhaust_the_run_before_a_tool_starts(state):
    times = iter([0, 120, 120])
    with pytest.raises(LimitReached, match="during validation"):
        with run_step(state, search(), clock=lambda: next(times)):
            pytest.fail("expired request admitted")
    assert attempts(state) == 0
    assert state["budget"]["active_seconds"] == 120


@pytest.mark.parametrize("status", ["waiting", "failed", "insufficient", "completed"])
def test_inactive_runs_cannot_spend_their_budget(state, status):
    state["status"] = status
    with pytest.raises(LimitReached, match="not active"):
        with run_step(state, search()):
            pytest.fail("inactive run admitted")
    assert state["step_count"] == 0
    assert attempts(state) == 0
