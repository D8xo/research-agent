"""Cited runs: a planner without a script chooses tools, then states claims."""

import json
from copy import deepcopy

import pytest

from research_agent import create_initial_state
from research_agent import graph as graph_module
from research_agent.contracts import InvalidToolCall, validate_action
from research_agent.graph import OfflineGraph
from research_agent.limits import MAX_STEPS, MAX_TOOL_ATTEMPTS, RETRY_LIMIT_REASON
from research_agent.offline import WORKSHOP_PLANNER, Planner
from research_agent.persistence import SqliteRuns

QUESTION = "What is the workshop electricity rate?"
RATES = "Birch Quay workshop electricity rates"
EMPTY = "Birch Quay workshop 2027 electricity rate"  # Recorded with no results.
SLOW = "Birch Quay workshop tariff archive"  # Recorded as slower than the timeout.
TARIFF = "web:tariff-2026"


def web(query=RATES, limit=1):
    return {"kind": "tool", "tool": "web_search", "arguments": {"query": query, "limit": limit}}


def calc(value):
    return {"kind": "tool", "tool": "calculate", "arguments": {
        "input": {"value": value, "unit": "m"}, "target": "cm",
    }}


def claim(text="The 2026 rate is 0.15 USD per kWh.", *citations):
    return {"text": text, "citations": list(citations)}


def answer(*claims, outcome="answer"):
    return {"kind": "finish", "outcome": outcome, "claims": list(claims) or [claim(
        "The 2026 rate is 0.15 USD per kWh.", TARIFF
    )]}


def abstain():
    return answer(claim("The collected records do not give a 2027 rate."), outcome="abstain")


def decisions_so_far(state):
    """Choose by saved history alone, so that a reopened run continues the script."""
    return sum(event["node"] == "decide" for event in state["trace"])


def planner(*script, **options):
    def decide(state):
        proposal = script[decisions_so_far(state)]
        if isinstance(proposal, BaseException):
            raise proposal
        return deepcopy(proposal)

    return Planner((), decide, answer_kind="cited", **options)


def run(*script, **options):
    graph = OfflineGraph(planner=planner(*script, **options))
    state = graph.invoke(create_initial_state(QUESTION))
    return graph, state


def outcomes(state):
    return [event["outcome"] for event in state["trace"]]


def assert_verified(graph, state):
    assert state["status"] == "completed" and state["stop_reason"] is None, state["stop_reason"]
    assert graph.verify_answer(json.loads(json.dumps(state, allow_nan=False)))


def assert_stopped(graph, state, reason, status="failed"):
    assert state["status"] == status and reason in state["stop_reason"]
    assert state["final_answer"] is state["next_action"] is None
    assert state["citations"] == [] and "outcome" not in state and "claims" not in state
    assert not graph.verify_answer(state)


def test_answer_renders_claims_with_their_sources_and_verifies():
    graph, state = run(web(), answer())
    assert_verified(graph, state)
    assert state["outcome"] == "answer" and state["claims"] == answer()["claims"]
    assert state["plan"] == [] and state["completed_tasks"] == ["web_search"]
    assert state["step_count"] == 3 and state["next_action"] is None
    assert [row["evidence_id"] for row in state["citations"]] == [TARIFF]
    assert state["citations"][0]["quote"] == state["evidence"][0]["text"]
    assert state["final_answer"] == (
        "The 2026 rate is 0.15 USD per kWh. [web:tariff-2026]\n\nSources\n"
        "[web:tariff-2026] Birch Quay Electric | 2026 workshop tariff "
        "(https://birch-quay.example/workshops/tariff-2026)"
    )
    assert outcomes(state) == ["selected", "succeeded", "completed"]
    assert graph.invoke(state) == state


def test_abstention_needs_no_tools_or_citations():
    graph, state = run(abstain())
    assert_verified(graph, state)
    assert state["outcome"] == "abstain" and state["citations"] == []
    assert state["step_count"] == 1 and state["tool_history"] == []
    assert state["final_answer"] == (
        "The collected evidence does not support an answer.\n"
        "The collected records do not give a 2027 rate."
    )


def test_every_tool_can_be_used_in_any_order_and_repeated():
    lookup = {"kind": "tool", "tool": "get_document", "arguments": {"document_id": "DOC-001"}}
    search = {"kind": "tool", "tool": "vector_search", "arguments": {"query": "inlet meter"}}
    graph, state = run(
        calc(2), search, lookup, web(), calc(3),
        answer(claim("Two lengths were converted.", TARIFF, "local:DOC-001:power")),
    )
    assert_verified(graph, state)
    assert state["completed_tasks"] == [
        "calculate", "vector_search", "get_document", "web_search", "calculate"
    ]
    assert len(state["calculations"]) == 2
    assert [row["evidence_id"] for row in state["citations"]] == [TARIFF, "local:DOC-001:power"]


INVALID = [
    None,
    "finish",
    {"kind": "finish"},  # The record-only finish carries no claims.
    {"kind": "tool", "tool": "shell", "arguments": {"query": "private-marker"}},
    {"kind": "tool", "tool": "web_search", "arguments": {"query": ""}},
    {"kind": "tool", "tool": "get_document", "arguments": {"document_id": "private-marker"}},
    {"kind": "tool", "tool": "calculate", "arguments": {
        "input": {"value": 1, "unit": "m"}, "target": "s",
    }},
    InvalidToolCall("private-marker"),
    answer(claim("Unsupported.")),  # An answer claim needs a citation.
    answer(claim("Unknown source.", "web:private-marker")),
    answer(claim("Not collected.", "web:billing-faq")),
    answer(claim("Twice.", TARIFF, TARIFF)),
    answer(claim("x" * 1001, TARIFF)),
    answer(claim("  ", TARIFF)),
    answer(claim("Two\nlines.", TARIFF)),
    answer(*[claim("Too many.", TARIFF)] * 11),
    {"kind": "finish", "outcome": "answer", "claims": []},
    answer(outcome="clarify"),
    {**answer(), "note": "private-marker"},
    {"kind": "finish", "outcome": "answer", "claims": ({"text": "x", "citations": [TARIFF]},)},
    answer({"text": "Extra field.", "citations": [TARIFF], "note": "private-marker"}),
    answer({"text": "Not a list.", "citations": TARIFF}),
]


@pytest.mark.parametrize("proposal", INVALID)
def test_a_refused_proposal_uses_a_step_and_decides_again(proposal):
    graph, state = run(web(), proposal, answer())
    assert_verified(graph, state)
    assert outcomes(state) == ["selected", "succeeded", "rejected", "completed"]
    assert state["trace"][2]["next_node"] == "decide"
    assert len(state["tool_history"]) == 1 and state["step_count"] == 4
    [error] = state["errors"]
    assert error["step"] == 3 and error["retryable"] is False and error["message"]
    assert "private-marker" not in json.dumps(state)


def test_the_next_decision_can_read_why_a_proposal_was_refused():
    seen = []

    def decide(state):
        seen.append(state["errors"][-1] if state["errors"] else None)
        return abstain() if state["errors"] else {"kind": "finish"}

    state = OfflineGraph(planner=Planner((), decide, answer_kind="cited")).invoke(
        create_initial_state(QUESTION)
    )
    assert state["status"] == "completed" and seen[0] is None
    assert seen[1]["step"] == 1 and "kind, outcome and claims" in seen[1]["message"]


def test_claim_limits_are_inclusive():
    ids = {f"E{number}" for number in range(10)}
    action = answer(*[claim("x" * 1000, *sorted(ids))] * 10)
    assert validate_action(action, evidence=ids) == action
    # Without evidence IDs the cited finish is not part of the contract.
    with pytest.raises(InvalidToolCall):
        validate_action(action)


def test_a_valid_finish_is_progress_after_two_useless_steps():
    graph, state = run(web(), web(), abstain())
    assert_verified(graph, state)


def test_three_refused_proposals_stop_the_run():
    graph, state = run(None, None, None)
    assert_stopped(graph, state, "No progress limit")
    assert state["step_count"] == 3
    assert [row["step"] for row in state["errors"]] == [1, 2, 3, 3]  # The last is the stop.


def test_a_planner_cannot_supply_a_budget_stop():
    from research_agent.limits import LimitReached

    graph, state = run(LimitReached("private-marker"), abstain())
    assert_verified(graph, state)
    assert "private-marker" not in json.dumps(state)


def test_an_empty_search_can_be_reworded():
    graph, state = run(web(EMPTY), web(), answer())
    assert_verified(graph, state)
    assert state["completed_tasks"] == ["web_search", "web_search"]
    assert [row["outcome"] for row in state["tool_history"]] == ["succeeded", "succeeded"]
    assert state["errors"] == []


def test_an_empty_local_search_does_not_end_the_run():
    search = {"kind": "tool", "tool": "vector_search", "arguments": {"query": "zyxwv"}}
    graph, state = run(search, abstain())
    assert_verified(graph, state)
    assert state["evidence"] == []


@pytest.mark.parametrize(("script", "attempts"), [
    ([web(EMPTY), web(EMPTY)], 2),  # decide, empty, repeat, empty
    ([web(), web(), None], 2),  # Repeat, nothing added, refusal.
    ([calc(1), calc(1), None], 2),
    ([web(EMPTY), None, None], 1),
])
def test_three_useless_steps_stop_the_run(script, attempts):
    graph, state = run(*script, abstain())
    assert_stopped(graph, state, "No progress limit")
    assert len(state["tool_history"]) == attempts
    assert state["budget"]["no_progress_steps"] >= 3


@pytest.mark.parametrize(("proposal", "message"), [
    (web("private-marker never recorded"), "no recorded response"),
    ({"kind": "tool", "tool": "calculate", "arguments": {
        "operation": "multiply", "input": {"value": 1e308, "unit": "1"},
        "other": {"value": 1e308, "unit": "1"},
    }}, "calculation failed"),
])
def test_a_failed_tool_call_is_recorded_and_decides_again(proposal, message):
    graph, state = run(proposal, web(), answer())
    assert_verified(graph, state)
    assert [row["outcome"] for row in state["tool_history"]] == ["failed", "succeeded"]
    assert outcomes(state)[1] == "error" and state["trace"][1]["next_node"] == "decide"
    [error] = state["errors"]
    assert error["step"] == 2 and message in error["message"] and not error["retryable"]
    assert state["completed_tasks"] == ["web_search"] and state["calculations"] == []


def test_a_web_timeout_still_retries_automatically(monkeypatch):
    fail_calls(monkeypatch, 1)
    graph, state = run(web(), answer())
    assert_verified(graph, state)
    assert outcomes(state) == ["selected", "retry", "succeeded", "completed"]
    assert [row["outcome"] for row in state["tool_history"]] == ["failed", "succeeded"]


def fail_calls(monkeypatch, *numbers):
    original = graph_module.web_search
    calls = []

    def sometimes_slow(action, **options):
        calls.append(action)
        if len(calls) in numbers:
            raise TimeoutError("private-marker")
        return original(action, **options)

    monkeypatch.setattr(graph_module, "web_search", sometimes_slow)


def test_an_exhausted_request_returns_to_decide_and_is_then_refused(monkeypatch):
    fail_calls(monkeypatch, 1, 3)
    graph, state = run(web(), web(), answer())
    assert_verified(graph, state)
    assert outcomes(state) == [
        "selected", "retry", "succeeded", "selected", "error", "completed"
    ]
    assert list(state["budget"]["attempts_by_request"].values()) == [3]
    assert len(state["errors"]) == 2


def test_a_request_without_retries_left_is_a_refused_proposal():
    # Distinct work between the repeats keeps the progress limit out of the way.
    graph, state = run(
        calc(1), calc(2), calc(1), calc(3), calc(1), calc(4), calc(1),
        answer(claim("Nothing was found."), outcome="abstain"),
    )
    assert_verified(graph, state)
    assert outcomes(state)[-2:] == ["rejected", "completed"]
    assert state["errors"][-1]["message"] == RETRY_LIMIT_REASON
    assert len(state["tool_history"]) == 6


def test_persistent_timeouts_still_end_at_the_progress_limit():
    graph, state = run(web(SLOW), abstain())
    assert_stopped(graph, state, "No progress limit")
    assert [row["outcome"] for row in state["tool_history"]] == ["failed"] * 3


def test_without_automatic_retry_a_timeout_returns_to_decide():
    graph, state = run(web(SLOW), web(), answer(), retry_web_timeouts=False)
    assert_verified(graph, state)
    assert [row["outcome"] for row in state["tool_history"]] == ["failed", "succeeded"]
    assert state["errors"] == [
        {"step": 2, "message": "The operation timed out.", "retryable": True}
    ]


def test_unverified_tool_results_stay_fatal(monkeypatch):
    original = graph_module.web_search

    def altered(action, **options):
        rows = original(action, **options)
        rows[0]["text"] = "private-marker"
        return rows

    monkeypatch.setattr(graph_module, "web_search", altered)
    graph, state = run(web(), abstain())
    assert_stopped(graph, state, "could not be verified", status="insufficient")
    assert "private-marker" not in json.dumps(state)


def test_the_attempt_limit_still_ends_the_run():
    graph, state = run(*[calc(number) for number in range(MAX_TOOL_ATTEMPTS + 1)])
    assert_stopped(graph, state, "Tool attempt limit")
    assert len(state["tool_history"]) == MAX_TOOL_ATTEMPTS


def test_the_step_limit_still_ends_the_run():
    script = []
    for number in range(8):
        script += [None, calc(number), None]
    graph, state = run(*script)
    assert_stopped(graph, state, "Step limit")
    assert state["step_count"] == MAX_STEPS


def test_clarification_waits_and_resumes_the_same_budget():
    graph, state = run({"kind": "clarify", "question": "Which year?"}, web(), answer())
    assert state["status"] == "waiting" and "outcome" not in state
    assert state["next_action"] == {"kind": "clarify", "question": "Which year?"}
    state = graph.clarify(state, "What is the 2026 workshop rate?")
    assert_verified(graph, state)
    assert state["step_count"] == 4


def mixed_script():
    return (
        None, web(EMPTY), web("never recorded"), web(), calc(1), web(SLOW, 2),
        answer(claim("The 2026 rate is 0.15 USD per kWh.", TARIFF)),
    )


@pytest.mark.parametrize("pause", range(1, 5))
def test_a_cited_run_resumes_after_a_pause_at_any_attempt(tmp_path, monkeypatch, pause):
    fail_calls(monkeypatch, 2)
    script = [*mixed_script()]
    del script[5]
    database = tmp_path / "runs.db"
    with SqliteRuns(database, planner=planner(*script)) as runs:
        run_id = runs.prepare(QUESTION)
        paused = runs.resume(run_id, pause_after=pause)
        assert paused["status"] == "running" and len(paused["tool_history"]) == pause
    with SqliteRuns(database, planner=planner(*script)) as runs:
        assert runs.load(run_id) == paused
        final = runs.resume(run_id)
        assert runs.load(run_id) == final
    assert_verified(OfflineGraph(planner=planner(*script)), final)
    assert final["trace"][:len(paused["trace"])] == paused["trace"]
    assert set(outcomes(final)) == {
        "rejected", "selected", "succeeded", "error", "retry", "completed"
    }
    assert len(final["tool_history"]) == 5


def test_a_cited_run_starts_clarifies_and_reloads_through_sqlite(tmp_path):
    script = ({"kind": "clarify", "question": "Which year?"}, web(), answer())
    database = tmp_path / "runs.db"
    with SqliteRuns(database, planner=planner(*script)) as runs:
        waiting = runs.start(QUESTION)
    with SqliteRuns(database, planner=planner(*script)) as runs:
        final = runs.clarify(waiting["run_id"], "What is the 2026 rate?")
        assert runs.load(waiting["run_id"]) == final
    assert final["status"] == "completed" and final["outcome"] == "answer"
    # The default planner can inspect the run but cannot answer for it.
    with SqliteRuns(database) as runs:
        assert runs.load(waiting["run_id"]) == final
    assert not OfflineGraph().verify_answer(final)


def test_verification_rejects_altered_cited_records(monkeypatch):
    fail_calls(monkeypatch, 2)
    script = [*mixed_script()]
    del script[5]
    graph, valid = run(*script)
    assert_verified(graph, valid)
    for change in (
        lambda state: state.pop("outcome"),
        lambda state: state.pop("claims"),
        lambda state: state.update(outcome="abstain"),
        lambda state: state["claims"][0].update(text="The rate is 9 USD per kWh."),
        lambda state: state["claims"][0].update(citations=["web:unknown"]),
        lambda state: state["claims"][0].update(citations=[]),
        lambda state: state["citations"].clear(),
        lambda state: state["errors"].pop(),
        lambda state: state["errors"].clear(),
        lambda state: state["errors"][0].update(retryable=True),
        lambda state: state["tool_history"][1].update(outcome="succeeded"),
        lambda state: state["evidence"][0].update(text="Altered."),
        lambda state: state["calculations"].clear(),
        lambda state: state["completed_tasks"].pop(),
        lambda state: state["plan"].append("web_search"),
        lambda state: state.update(final_answer="Altered."),
        lambda state: state["budget"]["attempts_by_request"].clear(),
    ):
        state = deepcopy(valid)
        change(state)
        assert not graph.verify_answer(state)


def test_scripted_planners_keep_their_strict_behaviour():
    with pytest.raises(ValueError):
        Planner(("Search",), lambda _: None, answer_kind="cited")
    # A scripted run still ends at its first refused proposal and keeps no outcome.
    for proposal in (None, answer(claim("x", TARIFF))):
        state = OfflineGraph(planner=Planner(("Search",), lambda _: proposal)).invoke(
            create_initial_state(QUESTION)
        )
        assert state["status"] == "failed" and state["step_count"] == 1
        assert "outcome" not in state and "claims" not in state
    state = OfflineGraph(planner=WORKSHOP_PLANNER).invoke(create_initial_state(
        "How much does it cost to run Equipment A for 8 hours in March 2026?"
    ))
    assert state["status"] == "completed" and "outcome" not in state


def test_first_clarification_still_waits_after_two_refused_proposals():
    def decide(state):
        if len(state["errors"]) < 2:
            return {"kind": "tool", "tool": "not_a_tool", "arguments": {}}
        return {"kind": "clarify", "question": "Which of the two options do you mean?"}

    agent = OfflineGraph(planner=Planner(tasks=(), decide=decide, answer_kind="cited"))
    state = agent.invoke(create_initial_state("demo question"))
    assert state["status"] == "waiting"
    assert state["next_action"]["kind"] == "clarify"
