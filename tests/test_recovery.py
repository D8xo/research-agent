"""Exercise real SQLite result writes and checkpoints with only development data."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import uuid4

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent import graph as graph_module
from research_agent.graph import OfflineGraph
from research_agent.limits import MAX_ACTIVE_SECONDS, run_step
from research_agent.offline import Planner
from research_agent.persistence import SqliteRuns
from research_agent.web_search import RecordedWebSearch

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"
TOOLS = ("vector_search", "get_document", "web_search", "calculate")

# Give the second interpreter only a database path and IDs. Count real tool
# dispatches independently of anything that was saved in the run state.
_RESUME = """import json
import sys
from research_agent import graph
from research_agent.persistence import SqliteRuns

calls = []

def count(handler):
    def dispatch(request, **kwargs):
        calls.append(request.model_dump(mode="json", exclude_none=True))
        return handler(request, **kwargs)
    return dispatch

for name in ("vector_search", "get_document", "web_search", "calculate"):
    setattr(graph, name, count(getattr(graph, name)))

with SqliteRuns(sys.argv[1]) as runs:
    for key in sys.argv[2:]:
        calls.clear()
        result = runs.resume(key)
        print(json.dumps([key, result["status"], calls], allow_nan=False))
"""


class StopRun(RuntimeError):
    """Injected interruption at an observed storage boundary."""


@pytest.fixture
def database():
    with TemporaryDirectory(dir=ROOT / "tests") as directory:
        yield Path(directory) / "interrupted runs.sqlite3"


@pytest.fixture
def calls(monkeypatch):
    observed = []

    def count(handler):
        def dispatch(request, **kwargs):
            observed.append(request.model_dump(mode="json", exclude_none=True))
            return handler(request, **kwargs)

        return dispatch

    for name in TOOLS:
        monkeypatch.setattr(graph_module, name, count(getattr(graph_module, name)))
    return observed


@contextmanager
def interrupt(monkeypatch, attempt, boundary):
    """Stop after the selected one-based attempt's result or its next checkpoint."""
    assert boundary in {"result", "checkpoint"}
    put, put_writes = SqliteSaver.put, SqliteSaver.put_writes
    stored = Event()

    def selected(values):
        history = values.get("tool_history", [])
        return len(history) == attempt and history[-1]["step"] == values["step_count"]

    def save_writes(self, config, writes, task_id, task_path=""):
        put_writes(self, config, writes, task_id, task_path)
        if selected(dict(writes)):
            stored.set()

    def save_checkpoint(self, config, checkpoint, metadata, new_versions):
        if not selected(checkpoint["channel_values"]):
            return put(self, config, checkpoint, metadata, new_versions)
        if boundary == "result":
            # LangGraph schedules the two writes independently. Ensure the real
            # task output has committed and prevent the next checkpoint write.
            assert stored.wait(timeout=10), "The tool output was never committed."
        else:
            put(self, config, checkpoint, metadata, new_versions)
        raise StopRun(boundary)

    with monkeypatch.context() as patch:
        patch.setattr(SqliteSaver, "put_writes", save_writes)
        patch.setattr(SqliteSaver, "put", save_checkpoint)
        with pytest.raises(StopRun, match=boundary):
            yield


def assert_trace(state):
    trace = state["trace"]
    assert [event["step"] for event in trace] == list(range(1, state["step_count"] + 1))
    attempts = {row["step"]: n for n, row in enumerate(state["tool_history"], 1)}
    for event in trace:
        assert event["attempt"] == attempts.get(event["step"])


def assert_boundary(database, key, boundary, snapshot):
    """Check raw SQLite state separately from LangGraph's merged live view."""
    with closing(sqlite3.connect(database)) as conn:
        saved = SqliteSaver(conn).get_tuple({"configurable": {"thread_id": key}})
        values = saved.checkpoint["channel_values"]
        assert values["run_id"] == key
        assert_trace(snapshot)
        if boundary == "result":
            assert values["step_count"] == snapshot["step_count"] - 1
            assert values["tool_history"] == snapshot["tool_history"][:-1]
            assert values["trace"] == snapshot["trace"][:-1]
            pending = {field: value for _, field, value in saved.pending_writes}
            for field in ("evidence", "calculations", "tool_history", "budget", "errors", "trace"):
                assert pending[field] == snapshot[field]
        else:
            assert values["step_count"] == snapshot["step_count"]
            assert values["tool_history"] == snapshot["tool_history"]
            assert values["trace"] == snapshot["trace"]
            assert not saved.pending_writes


def fresh_process(database, keys):
    environment = {
        key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "TMP", "TEMP")
        if key in os.environ
    }
    child = subprocess.run(
        [sys.executable, "-E", "-s", "-B", "-c", _RESUME, str(database), *keys],
        executable=sys.executable, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, check=True, timeout=120,
    )
    return [json.loads(line) for line in child.stdout.splitlines()]


def test_fresh_process_reuses_every_durable_tool_result(database, calls, monkeypatch):
    interrupted = {}
    with SqliteRuns(database) as runs:
        reference = runs.start(QUESTION)
        expected = calls.copy()
        assert len(expected) == 5
        assert expected == [item["action"] for item in reference["tool_history"]]
        for attempt in range(1, 6):
            for boundary in ("result", "checkpoint"):
                calls.clear()
                key = runs.prepare(QUESTION)
                assert runs.load(key)["step_count"] == 0 and not calls
                with interrupt(monkeypatch, attempt, boundary):
                    runs.resume(key)
                saved = runs.load(key)
                assert saved["status"] == "running" and saved["step_count"] == 2 * attempt
                assert calls == expected[:attempt]
                assert_boundary(database, key, boundary, saved)
                interrupted[key] = saved, calls.copy()
    assert len(interrupted) == 10

    # Restart in reverse order so the reader cannot rely on insertion order.
    keys = list(reversed(interrupted))
    recovered = fresh_process(database, keys)
    assert [key for key, _, _ in recovered] == keys
    verifier = OfflineGraph()
    calls.clear()
    with SqliteRuns(database) as runs:
        for key, status, later_calls in recovered:
            before, earlier_calls = interrupted[key]
            assert earlier_calls + later_calls == expected
            final = runs.load(key)
            assert final["run_id"] == key and final["status"] == status == "completed"
            assert verifier.verify_answer(final)
            assert_trace(final)
            assert final["trace"][:before["step_count"]] == before["trace"]
            assert final["trace"][-1]["outcome"] == "completed"
            for field in (
                "step_count", "completed_tasks", "tool_history", "calculations",
                "evidence_steps", "citations", "final_answer", "errors",
            ):
                assert final[field] == reference[field]
            assert (
                final["budget"]["attempts_by_request"]
                == reference["budget"]["attempts_by_request"]
            )
            assert final["budget"]["active_seconds"] >= before["budget"]["active_seconds"]
            assert final["evidence"][:len(before["evidence"])] == before["evidence"]
            assert runs.resume(key) == final
        assert runs.load(reference["run_id"]) == reference
        assert not calls


def test_repeated_interruptions_in_one_run_preserve_steps_and_budget(database, calls, monkeypatch):
    with SqliteRuns(database) as runs:
        key = runs.prepare(QUESTION)
        first = runs.load(key)
        assert first["budget"]["active_seconds"] == 0 and first["tool_history"] == []
        assert first["trace"] == []
    for attempt in range(1, 6):
        boundary = "result" if attempt % 2 else "checkpoint"
        with SqliteRuns(database) as runs:
            with interrupt(monkeypatch, attempt, boundary):
                runs.resume(key)
        with SqliteRuns(database) as runs:
            saved = runs.load(key)
            assert len(calls) == len(saved["tool_history"]) == attempt
            assert sum(saved["budget"]["attempts_by_request"].values()) == attempt
            assert saved["step_count"] == 2 * attempt
            assert_trace(saved)
    with SqliteRuns(database) as runs:
        result = runs.resume(key)
        assert result["run_id"] == key and result["step_count"] == 11
        assert len(calls) == 5 and OfflineGraph().verify_answer(result)


@pytest.mark.parametrize("boundary", ["result", "checkpoint"])
def test_failed_search_is_counted_and_only_the_retry_runs_on_restart(
    database, monkeypatch, calls, boundary
):
    original = RecordedWebSearch._search

    def slow_once(self, args, timeout_seconds):
        if len(calls) == 3:
            raise TimeoutError("private-marker")
        return original(self, args, timeout_seconds)

    monkeypatch.setattr(RecordedWebSearch, "_search", slow_once)
    with SqliteRuns(database) as runs:
        key = runs.prepare(QUESTION)
        with interrupt(monkeypatch, 3, boundary):
            runs.resume(key)
        stopped = runs.load(key)
        assert stopped["tool_history"][-1]["outcome"] == "failed"
        assert stopped["next_action"]["tool"] == "web_search"
        assert stopped["budget"]["no_progress_steps"] == 2
        assert stopped["trace"][-1]["outcome"] == "retry"
        assert stopped["trace"][-1]["next_node"] == "web_search"
        assert_boundary(database, key, boundary, stopped)
    with SqliteRuns(database) as runs:
        result = runs.resume(key)
        assert result["status"] == "completed" and result["step_count"] == 12
        assert OfflineGraph().verify_answer(result)
        assert calls == [row["action"] for row in result["tool_history"]]
        assert len(calls) == 6 and calls[2] == calls[3]
        assert_trace(result)
        assert result["trace"][:6] == stopped["trace"]
        assert result["trace"][6]["node"] == "web_search"
        assert result["errors"] == stopped["errors"] and len(result["errors"]) == 1
        assert result["evidence_steps"]["web:tariff-2026"] == 7
        assert "private-marker" not in json.dumps(result)


@pytest.mark.parametrize("boundary", ["result", "checkpoint"])
@pytest.mark.parametrize(("query", "status", "outcome"), [
    ("Birch Quay workshop 2027 electricity rate", "insufficient", "succeeded"),
    ("Missing recording for a test", "failed", "failed"),
])
def test_stopped_tool_result_is_preserved_on_restart(
    database, monkeypatch, calls, boundary, query, status, outcome
):
    planner = Planner(("Look up a rate",), lambda _: {
        "kind": "tool", "tool": "web_search", "arguments": {"query": query, "limit": 1},
    })
    with SqliteRuns(database, planner=planner) as runs:
        key = runs.prepare(QUESTION)
        with interrupt(monkeypatch, 1, boundary):
            runs.resume(key)
        stopped = runs.load(key)
        assert stopped["status"] == status and stopped["stop_reason"]
        assert stopped["tool_history"][0]["outcome"] == outcome
        assert_boundary(database, key, boundary, stopped)
    with SqliteRuns(database, planner=planner) as runs:
        assert runs.resume(key) == stopped
        assert runs.load(key) == stopped and len(calls) == 1


@pytest.mark.parametrize(("question", "cutoff", "status"), [
    (QUESTION, 2, "completed"),
    (QUESTION, 11, "completed"),
    ("How much?", 1, "waiting"),
])
def test_resume_older_checkpoints_without_inventing_trace_events(
    database, monkeypatch, calls, question, cutoff, status
):
    put = SqliteSaver.put

    def save_legacy(self, config, checkpoint, metadata, new_versions):
        if checkpoint["channel_values"].get("step_count") != cutoff:
            return put(self, config, checkpoint, metadata, new_versions)
        # Simulate the last checkpoint from a graph without a trace channel.
        older = dict(checkpoint)
        for field in ("channel_values", "channel_versions"):
            older[field] = {k: v for k, v in checkpoint[field].items() if k != "trace"}
        put(self, config, older, metadata, new_versions)
        raise StopRun("legacy checkpoint")

    with SqliteRuns(database) as runs:
        key = runs.prepare(question)
        with monkeypatch.context() as patch:
            patch.setattr(SqliteSaver, "put", save_legacy)
            with pytest.raises(StopRun, match="legacy checkpoint"):
                runs.resume(key)
    with SqliteRuns(database) as runs:
        saved = runs.load(key)
        assert saved["status"] == "running" and saved["step_count"] == cutoff
        assert saved["trace"] == []
        resumed = runs.resume(key)
        assert resumed == runs.load(key) and resumed["status"] == status
        assert [row["step"] for row in resumed["trace"]] == list(
            range(cutoff + 1, resumed["step_count"] + 1)
        )
        assert calls == [row["action"] for row in resumed["tool_history"]]
        assert len(calls) == (5 if status == "completed" else 0)


def test_prepare_and_resume_do_not_select_another_run(database, calls):
    with SqliteRuns(database) as runs:
        first = runs.prepare(QUESTION)
        other = runs.prepare(QUESTION)
        initial = runs.load(first)
        assert first != other and initial["run_id"] == first
        assert initial["status"] == "running" and initial["next_action"] is None
        assert initial["step_count"] == 0 and initial["budget"]["active_seconds"] == 0
        assert initial["tool_history"] == calls == []
        with pytest.raises(ValueError, match="run ID"):
            runs.resume("not an ID")
        with pytest.raises(KeyError):
            runs.resume(str(uuid4()))
        with pytest.raises(ValueError, match="text question"):
            runs.prepare(123)
        assert calls == []
        assert runs.resume(other)["status"] == "completed"
        assert runs.load(first) == initial
    with SqliteRuns(database) as runs:
        assert runs.resume(first)["status"] == "completed"
    assert len(calls) == 10


def test_resume_checks_the_plan_before_executing_any_node(database, calls):
    with SqliteRuns(database) as runs:
        key = runs.prepare(QUESTION)
        prepared = runs.load(key)
    other = Planner(("Different task",), lambda _: pytest.fail("Unexpected decision"))
    with SqliteRuns(database, planner=other) as runs:
        with pytest.raises(ValueError, match="plan"):
            runs.resume(key)
        assert runs.load(key) == prepared and calls == []


def test_resume_before_a_tool_runs_keeps_the_admitted_decision(database, calls, monkeypatch):
    def stop_before_lookup(*args, **kwargs):
        raise StopRun("before dispatch")

    with SqliteRuns(database) as runs:
        key = runs.prepare(QUESTION)
        with monkeypatch.context() as patch:
            patch.setattr(graph_module, "get_document", stop_before_lookup)
            with pytest.raises(StopRun, match="before dispatch"):
                runs.resume(key)
        saved = runs.load(key)
        assert saved["step_count"] == 3 and len(saved["tool_history"]) == 1
        assert saved["next_action"]["tool"] == "get_document"
    with SqliteRuns(database) as runs:
        final = runs.resume(key)
        assert OfflineGraph().verify_answer(final)
        assert [item["action"] for item in final["tool_history"]] == calls
        assert len(calls) == 5 and final["step_count"] == 11


def test_active_budget_survives_the_saved_result_gap(database, monkeypatch, calls):
    now = 0.0
    original = graph_module.vector_search

    def costly_search(*args, **kwargs):
        nonlocal now
        now += MAX_ACTIVE_SECONDS - 1
        return original(*args, **kwargs)

    monkeypatch.setattr(graph_module, "run_step", partial(run_step, clock=lambda: now))
    monkeypatch.setattr(graph_module, "vector_search", costly_search)
    with SqliteRuns(database) as runs:
        key = runs.prepare(QUESTION)
        with interrupt(monkeypatch, 1, "result"):
            runs.resume(key)
    now += 3600
    original_lookup = graph_module.get_document

    def too_late(*args, **kwargs):
        nonlocal now
        now += 1
        return original_lookup(*args, **kwargs)

    monkeypatch.setattr(graph_module, "get_document", too_late)
    with SqliteRuns(database) as runs:
        assert runs.load(key)["budget"]["active_seconds"] == MAX_ACTIVE_SECONDS - 1
        stopped = runs.resume(key)
        assert stopped["status"] == "failed" and "Active time" in stopped["stop_reason"]
        assert stopped["budget"]["active_seconds"] == MAX_ACTIVE_SECONDS
        assert [event["duration_seconds"] for event in stopped["trace"]] == [
            0, MAX_ACTIVE_SECONDS - 1, 0, 1,
        ]
        assert len(stopped["evidence"]) == 1 and stopped["step_count"] == 4
        assert runs.resume(key) == stopped and len(calls) == 2


def test_waiting_run_requires_clarification_and_never_restarts(database, calls):
    with SqliteRuns(database) as runs:
        key = runs.prepare("How much?")
        waiting = runs.resume(key)
        assert waiting["status"] == "waiting" and waiting["step_count"] == 1
        assert waiting["trace"][0]["outcome"] == "waiting"
    with SqliteRuns(database) as runs:
        assert runs.resume(key) == waiting and not calls
        finished = runs.clarify(key, QUESTION)
        assert finished["run_id"] == key and finished["step_count"] == 12
        assert_trace(finished)
        assert finished["trace"][:1] == waiting["trace"]
        assert runs.resume(key) == finished and len(calls) == 5
