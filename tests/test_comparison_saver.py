"""Exercise the two SQLite boundaries using only synthetic, in-memory tool fixtures."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from benchmarks.comparison_saver import Paused, StudySaver
from benchmarks.rubric import Interruption
from research_agent import create_initial_state
from research_agent.documents import DocumentRegistry
from research_agent.graph import OfflineGraph
from research_agent.offline import Planner
from research_agent.web_search import RecordedWebSearch


def graph(saver):
    registry = DocumentRegistry(b"""[{
        "document_id": "sample", "title": "Sample", "published_at": "2025-01-01",
        "sections": [
            {"section_id": "a", "text": "The first flag is blue."},
            {"section_id": "b", "text": "The second flag is red."}
        ]
    }]""")
    provider = RecordedWebSearch(b"""{"sources": [], "responses": [
        {"query": "Unused", "elapsed_seconds": 0, "source_ids": []}
    ]}""")

    def decide(state):
        count = len(state["completed_tasks"])
        if count == 2:
            return {"kind": "finish"}
        return {
            "kind": "tool", "tool": "get_document",
            "arguments": {"document_id": "sample", "section_id": ("a", "b")[count]},
        }

    return OfflineGraph(
        planner=Planner(("First flag", "Second flag"), decide),
        registry=registry, provider=provider, _checkpointer=saver,
    )


@pytest.mark.parametrize("event", ["after_result_save", "after_checkpoint"])
@pytest.mark.parametrize("attempt", [1, 2])
def test_selected_interruption_survives_reopening_sqlite(event, attempt):
    initial = create_initial_state("Which colors?")
    config = {"configurable": {"thread_id": initial["run_id"]}}
    fault = Interruption(event=event, tool_attempt=attempt)
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        database = Path(folder) / "study.sqlite3"
        with closing(sqlite3.connect(database, check_same_thread=False)) as connection:
            observer = StudySaver(connection, fault)
            agent = graph(observer)
            with pytest.raises(Paused, match=event):
                agent.invoke(initial)
            assert observer.stopped
            state = agent._checkpoint(initial["run_id"])
            assert state["step_count"] == 2 * attempt
            observer.check_boundary(state)
            with pytest.raises(ValueError):
                observer.check_boundary({**state, "evidence": []})

        with closing(sqlite3.connect(database, check_same_thread=False)) as connection:
            reader = StudySaver(connection, None)
            saved = reader.get_tuple(config)
            raw = saved.checkpoint["channel_values"]
            if event == "after_result_save":
                assert len(raw["tool_history"]) == attempt - 1 and saved.pending_writes
            else:
                assert len(raw["tool_history"]) == attempt and not saved.pending_writes
            agent = graph(reader)
            assert agent._checkpoint(initial["run_id"]) == state
            result = agent._execute(state, mode="resume")
            assert result["status"] == "completed" and len(result["tool_history"]) == 2
            assert result["trace"][:state["step_count"]] == state["trace"]
            assert result["evidence"][:attempt] == state["evidence"]


@pytest.mark.parametrize("fault", [
    None,
    Interruption(event="transient_failure", tool_attempt=1),
    Interruption(event="after_result_save", tool_attempt=3),
    Interruption(event="after_checkpoint", tool_attempt=3),
])
def test_unreached_or_nonstorage_event_never_counts_as_a_stop(fault):
    with closing(sqlite3.connect(":memory:", check_same_thread=False)) as connection:
        observer = StudySaver(connection, fault)
        result = graph(observer).invoke(create_initial_state("Which colors?"))
        assert result["status"] == "completed"
        assert not observer.stopped
        with pytest.raises(ValueError, match="not observed"):
            observer.check_boundary(result)
