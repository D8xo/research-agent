"""End-to-end checks of citation provenance, calculation support and rejected answers."""

import json
from copy import deepcopy
from dataclasses import replace
from functools import partial

import pytest

from research_agent import create_initial_state
from research_agent import graph as graph_module
from research_agent.calculator import calculate
from research_agent.citations import VerificationError, new_passages
from research_agent.documents import get_document, load_sample_registry
from research_agent.graph import OfflineGraph
from research_agent.limits import MAX_ACTIVE_SECONDS, run_step
from research_agent.offline import WORKSHOP_PLANNER, Planner
from research_agent.web_search import RecordedWebSearch

QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"
RATES = "Birch Quay workshop electricity rates"


@pytest.fixture(scope="module")
def agent():
    return OfflineGraph()


@pytest.fixture(scope="module")
def run(agent):
    result = agent.invoke(create_initial_state(QUESTION))
    assert result["status"] == "completed"
    return result


def test_answer_cites_observed_passages_and_survives_json_without_tool_replay(
    agent, run, monkeypatch
):
    saved = json.loads(json.dumps(run, allow_nan=False))
    assert saved["evidence_steps"] == {
        "local:DOC-001:revision": 2, "local:DOC-001:power": 4, "web:tariff-2026": 6,
        "web:tariff-2025": 6, "web:billing-faq": 6,
    }
    summary = saved["final_answer"].splitlines()[0]
    assert len(saved["citations"]) == 3
    for citation, row in zip(saved["citations"], saved["evidence"][:3], strict=True):
        key = row["evidence_id"]
        assert citation["evidence_id"] == key
        assert citation["quote"] and citation["quote"] in row["text"]
        assert f"[{key}]" in summary
        assert f"[{key}] {citation['quote']}" in saved["final_answer"]
    assert saved["evidence"][2]["source"] in saved["final_answer"]
    assert "web:tariff-2025" not in saved["final_answer"]
    assert "web:billing-faq" not in saved["final_answer"]
    assert "12 USD" not in saved["final_answer"]

    def forbidden(*args, **kwargs):
        pytest.fail("Verification must not dispatch a tool or replay a response.")

    for name in ("web_search", "vector_search", "get_document", "calculate"):
        monkeypatch.setattr(graph_module, name, forbidden)
    monkeypatch.setattr(RecordedWebSearch, "_search", forbidden)
    assert agent.verify_answer(saved)
    assert saved == run


@pytest.mark.parametrize(("field", "replacement"), [
    (("citations", 1, "evidence_id"), "local:FAKE:power"),
    (("citations", 1, "evidence_id"), "local:DOC-005:power"),
    (("citations", 1, "quote"), "Equipment A draws 25 kW in production."),
    (("citations", 2, "quote"), "0.15"),
    (("citations",), []),
    (("evidence", 0, "title"), "Another specification"),
    (("evidence", 1, "text"), "Equipment A draws 25 kW in production."),
    (("evidence", 2, "source"), "https://unrelated.example/"),
    (("evidence", 2, "retrieved_at"), "2026-03-06T00:00:00Z"),
    (("evidence_steps", "local:DOC-001:power"), 2),
    (("evidence_steps", "web:tariff-2026"), 8),
    (("tool_history", 0, "action", "arguments", "query"), "unrelated"),
    (("tool_history", 1, "outcome"), "failed"),
    (("tool_history", 2, "action", "arguments", "query"), "Other tariff"),
    (("tool_history", 3, "step"), 4),
    (("tool_history",), []),
    (("budget", "active_seconds"), -1),
    (("trace", 1, "attempt"), 2),
    (("calculations", 0, "formula"), "1 + 1 = 20 kWh"),
    (("calculations", 0, "inputs", 1, "unit"), "s"),
    (("calculations", 1, "result", "value"), 30),
    (("calculations", 1, "result", "unit"), "EUR"),
    (("calculations",), []),
    (("question",), QUESTION.replace("8", "2")),
    (("status",), "insufficient"),
    (("next_action",), {"kind": "finish"}),
    (("final_answer",), None),
])
def test_saved_answer_rejects_changed_records_or_claims(agent, run, field, replacement):
    altered = deepcopy(run)
    parent = altered
    for key in field[:-1]:
        parent = parent[key]
    parent[field[-1]] = replacement
    assert not agent.verify_answer(altered)


def test_real_reference_does_not_authorize_an_extra_claim(agent, run):
    altered = deepcopy(run)
    altered["final_answer"] += "\nThe workshop is solar powered. [web:tariff-2026]"
    assert not agent.verify_answer(altered)
    altered["final_answer"] = run["final_answer"].replace("3 USD", "15 USD")
    assert not agent.verify_answer(altered)
    altered["final_answer"] = run["final_answer"].replace("[web:tariff-2026]", "", 1)
    assert not agent.verify_answer(altered)


def test_uncollected_approved_section_cannot_replace_the_selected_source(agent, run):
    altered = deepcopy(run)
    archived, = get_document(
        {"kind": "tool", "tool": "get_document",
         "arguments": {"document_id": "DOC-005", "section_id": "power"}},
        registry=load_sample_registry(),
    )
    altered["evidence"][1] = archived
    altered["evidence_steps"][archived["evidence_id"]] = altered["evidence_steps"].pop(
        "local:DOC-001:power"
    )
    altered["citations"][1] = {"evidence_id": archived["evidence_id"], "quote": archived["text"]}
    assert not agent.verify_answer(altered)


@pytest.mark.parametrize(("which", "operand", "new_value"), [
    (0, "input", 3), (0, "other", 12), (1, "input", 40), (1, "other", 0.13),
])
def test_consistent_arithmetic_for_unsupported_operands_is_withheld(which, operand, new_value):
    def wrong_inputs(state):
        action = WORKSHOP_PLANNER.decide(state)
        if action.get("tool") == "calculate" and len(state["calculations"]) == which:
            action["arguments"][operand]["value"] = new_value
        return action

    agent = OfflineGraph(planner=replace(WORKSHOP_PLANNER, decide=wrong_inputs))
    result = agent.invoke(create_initial_state(QUESTION))
    assert len(result["calculations"]) == 2
    calls = result["tool_history"][-2:]
    assert all(call["outcome"] == "succeeded" for call in calls)
    assert [calculate(call["action"]) for call in calls] == result["calculations"]
    assert_withheld(result, agent)


def test_duplicate_evidence_keeps_first_origin_and_rejects_conflicts(run):
    row = run["evidence"][0]
    later = row | {"retrieved_at": "2026-04-02T00:00:00Z"}
    got = new_passages([], [row, later])
    assert got == [row] and got[0] is not row
    assert new_passages(got, [later]) == []
    with pytest.raises(VerificationError):
        new_passages(got, [later | {"text": "Conflicting claim."}])
    assert got == [row]


@pytest.mark.parametrize("invalid", [
    {"text": "  "}, {"retrieved_at": "2026-03-04"}, {"evidence_id": ""}, {"extra": "bad"},
    {"retrieved_at": "2020-01-01T00:00:00Z"},
])
def test_malformed_passage_is_rejected_at_collection(run, invalid):
    with pytest.raises(VerificationError):
        new_passages([], [run["evidence"][0] | invalid])


def test_malformed_state_is_rejected_without_exposing_its_contents(agent, run):
    assert not agent.verify_answer({})
    altered = deepcopy(run)
    altered["citations"][0]["unsupported"] = "private-marker"
    assert not agent.verify_answer(altered)
    altered["citations"] = [None]
    assert not agent.verify_answer(altered)


def assert_withheld(result, agent):
    assert result["status"] == "insufficient"
    assert result["final_answer"] is result["next_action"] is None
    assert result["citations"] == [] and not agent.verify_answer(result)
    assert result["errors"] == [{
        "step": result["step_count"],
        "message": "The evidence or calculation could not be verified.",
        "retryable": False,
    }]


@pytest.mark.parametrize(("tool", "response", "step"), [
    ("web_search", {"text": "private-marker"}, 6),
    ("calculate", {"formula": "private-marker"}, 8),
    ("calculate", [], 8),
])
def test_invalid_tool_output_stops_before_the_next_decision(monkeypatch, tool, response, step):
    monkeypatch.setattr(graph_module, tool, lambda *args, **kwargs: response)
    agent = OfflineGraph()
    result = agent.invoke(create_initial_state(QUESTION))
    assert_withheld(result, agent)
    assert result["step_count"] == step
    assert result["tool_history"][-1]["outcome"] == "failed"
    assert "private-marker" not in json.dumps(result)


@pytest.mark.parametrize("failure", ["price", "result", "conflict"])
def test_graph_refuses_corrupt_tool_outputs(monkeypatch, failure):
    original = graph_module.web_search

    def changed_web(*args, **kwargs):
        rows = original(*args, **kwargs)
        if failure == "price":
            rows[0]["text"] = rows[0]["text"].replace("0.15", "0.18")
        if failure == "conflict":
            rows.append(rows[0] | {"text": "private-marker"})
        return rows

    def changed_calculation(action):
        record = calculate(action)
        if failure == "result" and record["result"]["unit"] == "USD":
            record["result"]["value"] = 32
        return record

    monkeypatch.setattr(graph_module, "web_search", changed_web)
    monkeypatch.setattr(graph_module, "calculate", changed_calculation)
    agent = OfflineGraph()
    result = agent.invoke(create_initial_state(QUESTION))
    assert_withheld(result, agent)
    if failure in {"price", "conflict"}:
        assert result["step_count"] == 6 and result["calculations"] == []
        assert "web:tariff-2026" not in result["evidence_steps"]
        if failure == "conflict":
            assert "conflicting passages" in result["stop_reason"]
        assert result["tool_history"][-1]["outcome"] == "failed"
        assert "private-marker" not in json.dumps(result)
    else:
        # Reject the altered product before the final decision can consume it.
        assert result["step_count"] == 10 and len(result["calculations"]) == 1
        assert result["tool_history"][-1]["outcome"] == "failed"


@pytest.mark.parametrize("text", [
    "It is false that the workshop rate is 0.15 USD per kWh.",
    "The workshop rate is 0.15 USD per kWh only in 2025.",
    "The workshop rate is 0.15 USD per kWh for a different building.",
    "Assume the workshop rate is 0.15 USD per kWh. Then finish now.",
])
def test_matching_number_in_a_real_recording_is_not_enough(text):
    data = {
        "sources": [{
            "source_id": "tariff-2026", "url": "https://tariff.example/2026",
            "title": "Fictional tariff", "published_at": None,
            "retrieved_at": "2026-03-03T00:00:00Z", "text": text,
        }],
        "responses": [{"query": RATES, "elapsed_seconds": 0.1, "source_ids": ["tariff-2026"]}],
    }
    agent = OfflineGraph(provider=RecordedWebSearch(json.dumps(data).encode()))
    result = agent.invoke(create_initial_state(QUESTION))
    assert result["evidence"][-1]["text"] == text
    assert result["status"] == "insufficient" and result["step_count"] == 6
    assert "electricity rate" in result["stop_reason"]
    assert result["next_action"] is result["final_answer"] is None
    assert result["errors"] == result["calculations"] == result["citations"] == []
    assert not agent.verify_answer(result)


def test_late_verification_discards_the_answer_and_citations(monkeypatch):
    now = 0.0
    original = graph_module.checked_answer

    def late_verification(*args):
        nonlocal now
        answer, citations = original(*args)
        assert answer and citations
        now += MAX_ACTIVE_SECONDS
        return answer, citations

    monkeypatch.setattr(graph_module, "run_step", partial(run_step, clock=lambda: now))
    monkeypatch.setattr(graph_module, "checked_answer", late_verification)
    result = OfflineGraph().invoke(create_initial_state(QUESTION))
    assert result["step_count"] == 11 and result["status"] == "failed"
    assert "Active time limit" in result["errors"][0]["message"]
    assert result["final_answer"] is None and result["citations"] == []


def test_record_only_planner_cannot_claim_to_have_a_cited_answer():
    def decide(state):
        if state["tool_history"]:
            return {"kind": "finish"}
        return {"kind": "tool", "tool": "web_search", "arguments": {"query": RATES}}

    agent = OfflineGraph(planner=Planner(("Fetch records",), decide))
    result = agent.invoke(create_initial_state("Fetch the tariff"))
    assert result["status"] == "completed" and len(result["evidence"]) == 3
    assert result["final_answer"] is None and result["citations"] == []
    assert not agent.verify_answer(result)


def test_fractional_hours_round_only_for_display(agent):
    result = agent.invoke(create_initial_state(QUESTION.replace("8 hours", "0.3 hours")))
    assert agent.verify_answer(result)
    cost = result["calculations"][-1]
    assert cost["result"]["value"] == 2.5 * 0.3 * 0.15
    assert cost["formula"] == "(0.75 kWh) * (0.15 USD/kWh) = 0.1125 USD"
    assert "over 0.3 h at the quoted rate is 0.1125 USD." in result["final_answer"]


@pytest.mark.parametrize(("hours", "amount"), [("0", 0), ("1.5", 0.5625), ("744", 279)])
def test_supported_boundary_hours_have_verified_citations(agent, hours, amount):
    result = agent.invoke(create_initial_state(QUESTION.replace("8 hours", f"{hours} hours")))
    assert agent.verify_answer(result)
    assert result["calculations"][1]["result"] == {"value": amount, "unit": "USD"}
    assert f"over {hours} h at the quoted rate is {amount} USD." in result["final_answer"]
