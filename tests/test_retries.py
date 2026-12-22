"""Retry the admitted web request directly and keep failed attempts auditable."""

import json
from copy import deepcopy
from dataclasses import replace
from functools import partial

import pytest

from research_agent import create_initial_state
from research_agent import graph as graph_module
from research_agent.graph import OfflineGraph
from research_agent.limits import (
    MAX_ACTIVE_SECONDS, MAX_NO_PROGRESS, MAX_RETRIES, MAX_STEPS, MAX_TOOL_ATTEMPTS,
    WEB_TIMEOUT_SECONDS, run_step,
)
from research_agent.offline import WORKSHOP_PLANNER, Planner

QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"
QUERY = "Birch Quay workshop electricity rates"


def lookup(query=QUERY):
    def decide(state):
        if state["completed_tasks"]:
            return {"kind": "finish"}
        return {"kind": "tool", "tool": "web_search", "arguments": {"query": query}}

    return OfflineGraph(planner=Planner(("Find the tariff.",), decide))


def timeouts(monkeypatch, count):
    original = graph_module.web_search
    calls = []

    def sometimes_slow(action, **options):
        calls.append((action, options["timeout_seconds"]))
        if len(calls) <= count:
            raise TimeoutError("private-marker")
        return original(action, **options)

    monkeypatch.setattr(graph_module, "web_search", sometimes_slow)
    return calls


def assert_stopped(state, message):
    assert state["status"] == "failed" and message in state["stop_reason"]
    assert state["final_answer"] is state["next_action"] is None
    assert state["citations"] == []
    assert "private-marker" not in json.dumps(state)


def test_timeout_then_success_preserves_evidence_and_verifies_after_json(monkeypatch):
    calls = timeouts(monkeypatch, 1)
    decisions = []

    def decide(state):
        decisions.append(state["step_count"])
        return WORKSHOP_PLANNER.decide(state)

    graph = OfflineGraph(planner=replace(WORKSHOP_PLANNER, decide=decide))
    initial = create_initial_state(QUESTION)
    result = graph.invoke(initial)
    assert result["status"] == "completed" and result["stop_reason"] is None
    assert result["step_count"] == 12 and decisions == [1, 3, 5, 8, 10, 12]
    assert [h["action"]["tool"] for h in result["tool_history"]] == [
        "vector_search", "get_document", "web_search", "web_search", "calculate", "calculate"
    ]
    failed, success = result["tool_history"][2:4]
    assert failed["action"] == success["action"]
    assert (failed["outcome"], success["outcome"]) == ("failed", "succeeded")
    assert result["errors"] == [
        {"step": 6, "message": "The web search timed out.", "retryable": True}
    ]
    assert set(result["evidence_steps"].values()) == {2, 4, 7}
    assert result["evidence_steps"]["web:tariff-2026"] == 7
    assert len(result["completed_tasks"]) == 5
    assert sorted(result["budget"]["attempts_by_request"].values()) == [1, 1, 1, 1, 2]
    assert result["budget"]["no_progress_steps"] == 0
    assert "3 USD" in result["final_answer"]
    assert graph.verify_answer(json.loads(json.dumps(result, allow_nan=False)))
    assert graph.invoke(result) == result
    assert len(calls) == 2 and calls[0] == calls[1]
    assert initial["tool_history"] == initial["errors"] == []
    assert "private-marker" not in json.dumps(result)
    # A new run on the compiled graph starts without any inherited attempts.
    other = graph.invoke(create_initial_state(QUESTION))
    assert other["errors"] == [] and other["step_count"] == 11
    assert other["run_id"] != result["run_id"] and graph.verify_answer(other)


def test_recovered_answer_requires_complete_consistent_retry_history(monkeypatch):
    timeouts(monkeypatch, 1)
    graph = OfflineGraph()
    valid = graph.invoke(create_initial_state(QUESTION))
    assert graph.verify_answer(valid)
    for change in (
        lambda state: state["errors"].clear(),
        lambda state: state["errors"][0].update(step=7),
        lambda state: state["errors"][0].update(retryable=False),
        lambda state: state["errors"][0].update(message="different failure"),
        lambda state: state["tool_history"].pop(2),
        lambda state: state["tool_history"][2].update(step=5),
        lambda state: state["tool_history"][2]["action"]["arguments"].update(limit=1),
        lambda state: state["tool_history"][3].update(outcome="failed"),
        lambda state: state["evidence_steps"].update({"web:tariff-2026": 6}),
        lambda state: state["budget"]["attempts_by_request"].clear(),
        lambda state: state.update(stop_reason="No answer"),
    ):
        changed = deepcopy(valid)
        change(changed)
        assert not graph.verify_answer(changed)


def test_second_retry_can_succeed_within_remaining_budgets(monkeypatch):
    calls = timeouts(monkeypatch, MAX_RETRIES)
    result = lookup("  " + QUERY + "  ").invoke(create_initial_state("Rates"))
    assert result["status"] == "completed" and result["stop_reason"] is None
    assert len(calls) == 3 and all(call == calls[0] for call in calls)
    assert [h["outcome"] for h in result["tool_history"]] == ["failed", "failed", "succeeded"]
    assert list(result["budget"]["attempts_by_request"].values()) == [3]
    assert [error["step"] for error in result["errors"]] == [2, 3]
    assert set(result["evidence_steps"].values()) == {4}
    assert result["step_count"] == 5 and len(result["completed_tasks"]) == 1


def test_slow_recording_hits_retry_limit_without_an_extra_decision():
    graph = lookup("Birch Quay workshop tariff archive")
    result = graph.invoke(create_initial_state("Archive"))
    assert_stopped(result, "Retry limit")
    assert result["step_count"] == 4
    assert result["completed_tasks"] == result["evidence"] == result["calculations"] == []
    assert len(result["tool_history"]) == len(result["errors"]) == 1 + MAX_RETRIES
    assert all(h["outcome"] == "failed" for h in result["tool_history"])
    assert [err["step"] for err in result["errors"]] == [2, 3, 4]
    assert list(result["budget"]["attempts_by_request"].values()) == [3]
    assert graph.invoke(result) == result


def test_stall_limit_can_stop_a_retry_earlier(monkeypatch):
    calls = timeouts(monkeypatch, 10)
    result = OfflineGraph().invoke(create_initial_state(QUESTION))
    assert_stopped(result, "No progress limit")
    assert result["budget"]["no_progress_steps"] == MAX_NO_PROGRESS
    assert len(calls) == 2 and result["step_count"] == 7
    assert len(result["completed_tasks"]) == 2 and len(result["evidence"]) == 2
    assert result["calculations"] == []
    assert [err["step"] for err in result["errors"]] == [6, 7]


@pytest.mark.parametrize(("prior_steps", "prior_calls", "reason"), [
    (MAX_STEPS - 3, 0, "Too few steps"),
    (0, MAX_TOOL_ATTEMPTS - 1, "Tool attempt limit"),
])
def test_capacity_checked_before_scheduling_retry(monkeypatch, prior_steps, prior_calls, reason):
    calls = timeouts(monkeypatch, 10)
    state = create_initial_state("Limited")
    state["step_count"] = prior_steps
    state["budget"]["attempts_by_request"] = {str(i): 1 for i in range(prior_calls)}
    result = lookup().invoke(state)
    assert_stopped(result, reason)
    assert len(calls) == len(result["errors"]) == 1
    assert result["step_count"] == prior_steps + 2
    assert sum(result["budget"]["attempts_by_request"].values()) == prior_calls + 1


@pytest.mark.parametrize(("remaining", "expected_calls"), [(29.99, 1), (30, 2)])
def test_failed_call_time_is_charged_before_reserving_another_window(
    monkeypatch, remaining, expected_calls
):
    now = 0.0
    windows = []

    def timeout(action, *, provider, timeout_seconds):
        nonlocal now
        windows.append(timeout_seconds)
        now += timeout_seconds
        raise TimeoutError("private-marker")

    monkeypatch.setattr(graph_module, "run_step", partial(run_step, clock=lambda: now))
    monkeypatch.setattr(graph_module, "web_search", timeout)
    state = create_initial_state("Limited time")
    state["budget"]["active_seconds"] = MAX_ACTIVE_SECONDS - remaining
    result = lookup().invoke(state)
    assert_stopped(result, "active time")
    assert windows == [WEB_TIMEOUT_SECONDS] * expected_calls
    assert result["budget"]["active_seconds"] == pytest.approx(
        MAX_ACTIVE_SECONDS - remaining + sum(windows)
    )


@pytest.mark.parametrize(("tool", "step"), [
    ("vector_search", 2), ("get_document", 4), ("calculate", 8),
])
def test_non_web_timeout_is_terminal(monkeypatch, tool, step):
    def timeout(*args, **kwargs):
        raise TimeoutError("private-marker")

    monkeypatch.setattr(graph_module, tool, timeout)
    result = OfflineGraph().invoke(create_initial_state(QUESTION))
    assert_stopped(result, "timed out")
    assert len(result["errors"]) == 1 and result["step_count"] == step
    assert len(result["tool_history"]) == step // 2
    assert result["tool_history"][-1]["outcome"] == "failed"


def test_missing_recording_after_timeout_stops_without_further_retry(monkeypatch):
    calls = timeouts(monkeypatch, 1)
    result = lookup("Unknown query").invoke(create_initial_state("Missing"))
    assert_stopped(result, "no recorded response")
    assert len(calls) == 2
    assert [err["retryable"] for err in result["errors"]] == [True, False]
    assert result["evidence_steps"] == {} and result["step_count"] == 3
