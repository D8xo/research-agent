"""Persistent checkpoints in temporary, workspace-local SQLite databases."""

import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent import state as state_module
from research_agent.graph import OfflineGraph
from research_agent.offline import Planner
from research_agent.persistence import SqliteRuns

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"
SHORTER = QUESTION.replace("8 hours", "4 hours")
_READER = """import json
import sys
from research_agent.persistence import SqliteRuns

with SqliteRuns(sys.argv[1]) as runs:
    states = [runs.load(run_id) for run_id in sys.argv[2:]]
print(json.dumps(states, allow_nan=False))
"""


@pytest.fixture
def database():
    with TemporaryDirectory(dir=ROOT / "tests") as directory:
        yield Path(directory) / "research runs.sqlite3"


def test_in_memory_graph_never_opens_sqlite(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("In-memory run attempted to open a database.")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    agent = OfflineGraph()
    assert agent.verify_answer(agent.invoke(state_module.create_initial_state(QUESTION)))


def test_two_open_connections_see_committed_runs_without_crossing_ids(database):
    with SqliteRuns(database) as first, SqliteRuns(database) as second:
        pending = first.start("Which hours?")
        finished = second.start(SHORTER)
        assert second.load(pending["run_id"]) == pending
        assert first.load(finished["run_id"]) == finished
        changed = second.clarify(pending["run_id"], QUESTION)
        assert first.load(pending["run_id"]) == changed
        assert first.load(finished["run_id"]) == finished


def test_reopening_does_not_reset_the_clarification_limit(database):
    with SqliteRuns(database) as runs:
        key = runs.start("How long?")["run_id"]
    with SqliteRuns(database) as runs:
        second = runs.clarify(key, "Unknown.")
        assert second["status"] == "waiting" and second["step_count"] == 2
    with SqliteRuns(database) as runs:
        stopped = runs.clarify(key, "Still uncertain.")
        assert stopped["status"] == "failed" and stopped["step_count"] == 3
        assert "No progress" in stopped["stop_reason"]
        assert stopped["tool_history"] == []
        assert runs.load(key) == stopped


def test_two_complete_runs_reload_in_a_fresh_python_process(database):
    with SqliteRuns(database) as runs:
        first = runs.start(QUESTION)
        second = runs.start(SHORTER)
    assert first["run_id"] != second["run_id"]
    assert first["calculations"][-1]["result"] == {"unit": "USD", "value": 3}
    assert second["calculations"][-1]["result"] == {"unit": "USD", "value": 1.5}

    # The reader gets only a path and two IDs, in reverse order. No saved states
    # or credentials are passed to the new interpreter.
    environment = {
        key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "TMP", "TEMP")
        if key in os.environ
    }
    reader = subprocess.run(
        [sys.executable, "-E", "-s", "-B", "-c", _READER, str(database),
         second["run_id"], first["run_id"]],
        executable=sys.executable, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, check=True, timeout=90,
    )
    loaded = json.loads(reader.stdout)
    assert loaded == [second, first]
    verifier = OfflineGraph()
    assert all(verifier.verify_answer(run) for run in loaded)


def test_checkpoints_include_intermediate_steps_and_separate_threads(database):
    with SqliteRuns(database) as runs:
        results = [runs.start(QUESTION), runs.start(SHORTER)]
    ids = {result["run_id"] for result in results}
    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert {row[0] for row in connection.execute("SELECT DISTINCT thread_id FROM writes")} == ids
        saver = SqliteSaver(connection)
        for run in results:
            key = run["run_id"]
            checkpoints = list(saver.list({"configurable": {"thread_id": key}}))
            snapshots = [entry.checkpoint["channel_values"] for entry in checkpoints]
            states = [snapshot for snapshot in snapshots if "run_id" in snapshot]
            assert {state["run_id"] for state in states} == {key}
            assert {state["question"] for state in states} == {run["question"]}
            assert {state["step_count"] for state in states} == set(range(12))
            assert states[0]["status"] == "completed"
            assert states[0]["final_answer"] == run["final_answer"]
            after_search = next(state for state in states if state["step_count"] == 6)
            assert after_search["status"] == "running"
            assert after_search["tool_history"] == run["tool_history"][:3]
            assert after_search["evidence"] == run["evidence"]
            assert after_search["calculations"] == []


def test_clarification_uses_latest_saved_state_and_preserves_other_run(database):
    with SqliteRuns(database) as runs:
        waiting = runs.start("How much?")
        complete = runs.start(SHORTER)
        original = deepcopy(waiting)
        waiting["question"] = "Edited by caller"
        waiting["budget"]["active_seconds"] = 120
    with SqliteRuns(database) as reopened:
        key = original["run_id"]
        assert reopened.load(key) == original
        resumed = reopened.clarify(key, QUESTION)
        assert resumed["run_id"] == key and resumed["step_count"] == 12
        assert resumed["budget"]["active_seconds"] >= original["budget"]["active_seconds"]
        assert resumed["status"] == "completed" and OfflineGraph().verify_answer(resumed)
        with pytest.raises(ValueError, match="pending"):
            reopened.clarify(key, SHORTER)
        assert reopened.load(complete["run_id"]) == complete
    with SqliteRuns(database) as reopened:
        assert reopened.load(key) == resumed
        assert reopened.load(complete["run_id"]) == complete


def test_loading_is_detached_and_cannot_execute_graph_nodes(database, monkeypatch):
    with SqliteRuns(database) as runs:
        run = runs.start(QUESTION)
        key = run["run_id"]

    def forbidden(*args, **kwargs):
        pytest.fail("A checkpoint read executed a graph node.")

    monkeypatch.setattr(OfflineGraph, "_decide", forbidden)
    monkeypatch.setattr(OfflineGraph, "invoke", forbidden)
    with SqliteRuns(database) as runs:
        saved = runs.load(key)
        saved["evidence"].clear()
        saved["budget"]["attempts_by_request"].clear()
        saved["tool_history"][0]["action"]["arguments"]["limit"] = 4
        saved["citations"][0]["quote"] = "altered"
        assert runs.load(key) == run


def test_same_question_starts_independent_runs_even_when_called_concurrently(database):
    with SqliteRuns(database) as runs:
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(runs.start, [QUESTION] * 3))
        assert len({result["run_id"] for result in results}) == 3
        assert all(result["step_count"] == 11 for result in results)
        assert all(runs.load(result["run_id"]) == result for result in results)


def test_only_one_response_can_advance_a_saved_clarification(database):
    with SqliteRuns(database) as runs:
        key = runs.start("Cost?")["run_id"]

        def answer(question):
            try:
                return runs.clarify(key, question)
            except ValueError as error:
                assert "pending" in str(error)
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(answer, [QUESTION, SHORTER]))
        winner, = [result for result in results if result]
        assert winner["status"] == "completed" and winner["step_count"] == 12
        assert runs.load(key) == winner


@pytest.mark.parametrize(("query", "expected", "calls"), [
    ("Birch Quay workshop tariff archive", "failed", 3),
    ("Birch Quay workshop 2027 electricity rate", "insufficient", 1),
])
def test_stopped_runs_retain_errors_and_limits_across_reopen(database, query, expected, calls):
    def search(_):
        return {"kind": "tool", "tool": "web_search", "arguments": {"query": query}}

    with SqliteRuns(database, planner=Planner(("Search",), search)) as runs:
        result = runs.start(query)
        assert result["status"] == expected and result["stop_reason"]
        assert len(result["tool_history"]) == calls
    with SqliteRuns(database) as runs:
        assert runs.load(result["run_id"]) == result
        with pytest.raises(ValueError):
            runs.clarify(result["run_id"], QUESTION)
        assert runs.load(result["run_id"]) == result


def test_wrong_planner_cannot_advance_a_waiting_run(database):
    with SqliteRuns(database) as runs:
        waiting = runs.start("What duration?")
    different = Planner(("Different task",), lambda _: pytest.fail("Unexpected decision"))
    with SqliteRuns(database, planner=different) as runs:
        with pytest.raises(ValueError, match="plan"):
            runs.clarify(waiting["run_id"], QUESTION)
        assert runs.load(waiting["run_id"]) == waiting


def test_invalid_and_unknown_ids_never_select_another_run(database):
    with SqliteRuns(database) as runs:
        original = runs.start(QUESTION)
        for invalid in (None, 123, "", "not-a-run", "../../lookup", original["run_id"] + " "):
            with pytest.raises(ValueError, match="run ID"):
                runs.load(invalid)
        unknown = str(uuid4())
        with pytest.raises(KeyError):
            runs.load(unknown)
        with pytest.raises(KeyError):
            runs.clarify(unknown, QUESTION)
        with pytest.raises(ValueError, match="text question"):
            runs.start(original)
        assert runs.load(original["run_id"]) == original


def test_generated_id_collision_refuses_overwrite(database, monkeypatch):
    with SqliteRuns(database) as runs:
        original = runs.start(QUESTION)
    with SqliteRuns(database) as runs:
        monkeypatch.setattr(state_module, "uuid4", lambda: UUID(original["run_id"]))
        with pytest.raises(ValueError, match="already in use"):
            runs.start(SHORTER)
        assert runs.load(original["run_id"]) == original


def test_invalid_or_crossed_checkpoint_fails_closed(database, monkeypatch):
    with SqliteRuns(database) as runs:
        first = runs.start(QUESTION)
        second = runs.start("Cost?")
        monkeypatch.setattr(OfflineGraph, "_checkpoint", lambda self, key: second)
        with pytest.raises(ValueError, match="does not match"):
            runs.load(first["run_id"])
        with pytest.raises(ValueError, match="does not match"):
            runs.clarify(first["run_id"], SHORTER)
        second["question"] = {"unexpected": "private-marker"}
        with pytest.raises(ValueError, match="Invalid saved") as caught:
            runs.load(second["run_id"])
        assert "private-marker" not in str(caught.value)


def test_context_closes_after_errors_and_can_reopen(database):
    runs = SqliteRuns(database)
    with pytest.raises(RuntimeError):
        runs.start(QUESTION)
    assert not database.exists()
    with pytest.raises(LookupError, match="stop here"):
        with runs:
            saved = runs.start(QUESTION)
            with pytest.raises(RuntimeError, match="already open"):
                with runs:
                    pytest.fail("Nested database use")
            raise LookupError("stop here")
    with pytest.raises(RuntimeError):
        runs.load(saved["run_id"])
    with runs:
        assert runs.load(saved["run_id"]) == saved


def test_unrelated_database_is_unchanged(database):
    with closing(sqlite3.connect(database)) as conn:
        conn.execute("CREATE TABLE other_data (item TEXT)")
        conn.execute("INSERT INTO other_data VALUES ('preserve me')")
        conn.commit()
    before = database.read_bytes()
    with pytest.raises(ValueError, match="research database"):
        with SqliteRuns(database):
            pytest.fail("Opened a foreign database")
    assert database.read_bytes() == before


@pytest.mark.parametrize("name", ["", ":memory:", "questions.txt"])
def test_persistence_requires_an_explicit_database_file(name):
    with pytest.raises(ValueError, match="local"):
        SqliteRuns(name)
