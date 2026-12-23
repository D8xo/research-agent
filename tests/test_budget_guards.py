"""Budget admission rejects corrupted state before spending a step or dispatching."""

import json

import pytest

from research_agent import create_initial_state
from research_agent.contracts import validate_tool_action
from research_agent.graph import OfflineGraph
from research_agent.limits import (
    MAX_TOOL_ATTEMPTS, LimitReached, run_step, web_retry_stop,
)
from research_agent.offline import Planner

SEARCH = {"kind": "tool", "tool": "web_search", "arguments": {"query": "test"}}


def assert_denied(state):
    saved = json.dumps(state)
    with pytest.raises(LimitReached, match="^Invalid run budget[.]$"):
        with run_step(state, SEARCH):
            pytest.fail("A malformed budget admitted a tool.")
    assert json.dumps(state) == saved


@pytest.mark.parametrize(("field", "value"), [
    ("step_count", -1), ("step_count", True), ("step_count", 0.5),
    ("no_progress_steps", -3), ("no_progress_steps", False), ("no_progress_steps", "0"),
    ("active_seconds", -1), ("active_seconds", True), ("active_seconds", "0"),
    ("active_seconds", float("nan")), ("active_seconds", float("inf")),
    ("active_seconds", float("-inf")),
    ("attempts_by_request", []), ("attempts_by_request", {"": 1}),
    ("attempts_by_request", {"bad": 0}), ("attempts_by_request", {"bad": True}),
    ("attempts_by_request", {"bad": 1.5}), ("attempts_by_request", {"bad": "1"}),
    ("attempts_by_request", {"bad": float("nan")}),
    ("attempts_by_request", {"spent": MAX_TOOL_ATTEMPTS, "private-credit": -1}),
])
def test_bad_counter_cannot_increase_the_allowance(field, value):
    state = create_initial_state("Counter check")
    target = state if field == "step_count" else state["budget"]
    target[field] = value
    assert_denied(state)


def test_missing_budget_or_counter_is_not_reinitialized():
    state = create_initial_state("Incomplete state")
    del state["budget"]["no_progress_steps"]
    assert_denied(state)
    del state["budget"]
    assert_denied(state)


def test_malformed_graph_input_is_rejected_before_a_planner_sees_it():
    planner = Planner(("Decide",), lambda _: pytest.fail("Unexpected decision."))
    state = create_initial_state("Invalid state")
    del state["step_count"]
    with pytest.raises(ValueError, match="Invalid run budget"):
        OfflineGraph(planner=planner).invoke(state)


def test_planner_cannot_supply_a_budget_stop_message():
    def decide(_):
        raise LimitReached("private-marker")

    state = OfflineGraph(planner=Planner(("Decide",), decide)).invoke(create_initial_state("Test"))
    assert state["status"] == "failed" and not state["tool_history"]
    assert "private-marker" not in json.dumps(state)


def test_erasing_a_saved_attempt_cannot_fund_a_retry():
    state = create_initial_state("Timeout")
    with pytest.raises(TimeoutError):
        with run_step(state, SEARCH):
            raise TimeoutError
    state["tool_history"].append({"step": 1, "action": SEARCH, "outcome": "failed"})
    saved = json.loads(json.dumps(state))
    saved["budget"]["attempts_by_request"].clear()
    assert_denied(saved)
    with pytest.raises(LimitReached, match="Invalid run budget"):
        web_retry_stop(saved, validate_tool_action(SEARCH))


def test_planner_cannot_clear_an_exhausted_attempt_budget():
    def decide(copy):
        copy["budget"]["attempts_by_request"].clear()
        return SEARCH

    state = create_initial_state("No attempts left")
    state["budget"]["attempts_by_request"] = {"prior": MAX_TOOL_ATTEMPTS}
    result = OfflineGraph(planner=Planner(("Search",), decide)).invoke(state)
    assert result["status"] == "failed" and result["tool_history"] == []
    assert result["stop_reason"] == "Tool attempt limit reached."
    assert result["budget"]["attempts_by_request"] == {"prior": MAX_TOOL_ATTEMPTS}
