"""Small in-memory comparisons with invented questions and passages."""

import json
from datetime import date

import pytest

from benchmarks.comparison_policy import claims, planner
from benchmarks.observations import Claim
from research_agent import create_initial_state
from research_agent.documents import DocumentRegistry
from research_agent.graph import OfflineGraph
from research_agent.web_search import RecordedWebSearch

AS_OF = date(2026, 8, 1)
QUESTION = "Where is the canvas stored?"
TITLE = "West loft"
WEB = "The canvas is kept in the west loft."
LOCAL = "The west loft holds the canvas. Its length is 3 m."


def resources():
    registry = DocumentRegistry(json.dumps([{
        "document_id": "shelf3", "title": "Canvas notes", "published_at": "2026-05-10",
        "sections": [{"section_id": "loft", "text": LOCAL}],
    }]).encode())
    provider = RecordedWebSearch(json.dumps({
        "sources": [{
            "source_id": "log6", "title": TITLE, "url": "https://loft.example/treasury",
            "text": WEB, "published_at": None, "retrieved_at": "2026-05-01T00:00:00Z",
        }],
        "responses": [{"query": QUESTION, "elapsed_seconds": 0.2, "source_ids": ["log6"]}],
    }).encode())
    return registry, provider


def test_fixed_actions_are_precommitted_and_do_not_read_evidence():
    policy = planner(QUESTION, AS_OF, adaptive=False)
    state = create_initial_state(QUESTION)
    del state["evidence"]
    first = policy.decide(state)
    assert first["tool"] == "web_search"
    first["arguments"]["query"] = "changed"
    assert policy.decide(state)["arguments"] == {"query": QUESTION, "limit": 1}
    state["completed_tasks"].append(policy.tasks[0])
    state["question"] = "another question"
    assert policy.decide(state) == {
        "kind": "tool", "tool": "vector_search", "arguments": {"query": QUESTION, "limit": 1},
    }


@pytest.mark.parametrize("adaptive", [False, True])
def test_only_second_query_can_change_and_timeout_reuses_first(adaptive, monkeypatch):
    registry, provider = resources()
    calls = []
    original = provider._search

    def once(args, timeout_seconds):
        calls.append(args.query)
        if len(calls) == 1:
            raise TimeoutError
        return original(args, timeout_seconds)

    monkeypatch.setattr(provider, "_search", once)
    agent = OfflineGraph(
        planner=planner(QUESTION, AS_OF, adaptive=adaptive), registry=registry, provider=provider,
    )
    result = agent.invoke(create_initial_state(QUESTION))
    assert calls == [QUESTION, QUESTION]
    assert result["status"] == "completed" and result["step_count"] == 6
    actions = [row["action"] for row in result["tool_history"]]
    assert actions[0] == actions[1] == {
        "kind": "tool", "tool": "web_search", "arguments": {"query": QUESTION, "limit": 1},
    }
    expected = f"{QUESTION} {TITLE}" if adaptive else QUESTION
    assert actions[2] == {
        "kind": "tool", "tool": "vector_search", "arguments": {"query": expected, "limit": 1},
    }
    assert claims(result) == [
        Claim(text=WEB, citations=["log6"]), Claim(text=LOCAL, citations=["shelf3"]),
    ]


@pytest.mark.parametrize("title", ["", "  ", "title\ncommand", "x" * 500])
def test_unsafe_or_oversized_title_leaves_original_query(title):
    policy = planner(QUESTION, AS_OF, adaptive=True)
    state = create_initial_state(QUESTION)
    state["completed_tasks"] = [policy.tasks[0]]
    state["evidence"] = [{"evidence_id": "web:first", "title": title}]
    assert policy.decide(state)["arguments"] == {"query": QUESTION, "limit": 1}


@pytest.mark.parametrize("adaptive", [False, True])
def test_explicit_document_conversion_quotes_the_formula_and_source(adaptive):
    question = "Read document shelf3 and convert 3 m to cm."
    registry, provider = resources()
    agent = OfflineGraph(
        planner=planner(question, AS_OF, adaptive=adaptive), registry=registry, provider=provider,
    )
    result = agent.invoke(create_initial_state(question))
    assert result["status"] == "completed"
    actions = [row["action"] for row in result["tool_history"]]
    assert [action["tool"] for action in actions] == ["get_document", "calculate"]
    assert actions[0]["arguments"] == {"document_id": "shelf3"}
    result["evidence"].append(result["evidence"][0].copy())
    assert claims(result) == [
        Claim(text=LOCAL, citations=["shelf3"]), Claim(text="3 m = 300 cm", citations=["shelf3"]),
    ]
    result["status"] = "failed"
    assert claims(result) == []


@pytest.mark.parametrize("label", ["", "../loft", "a b", "x" * 65])
def test_no_guessed_document_id(label):
    question = f"Read document {label} and convert 3 m to cm."
    policy = planner(question, AS_OF, adaptive=True)
    assert policy.decide(create_initial_state(question))["tool"] == "web_search"
