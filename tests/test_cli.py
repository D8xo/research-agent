"""Exercise CLI commands against a workspace-local database with the real offline graph."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research_agent import graph
from research_agent.cli import main
from research_agent.persistence import SqliteRuns

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"


@pytest.fixture
def database():
    with TemporaryDirectory(dir=ROOT / "tests") as directory:
        yield Path(directory) / "cli runs.sqlite3"


@pytest.fixture
def command(database, capsys):
    def invoke(*args):
        assert main(["--db", str(database), "--json", *args]) == 0
        return json.loads(capsys.readouterr().out)

    return invoke


def test_pause_trace_and_resume_reuse_saved_calls(database, command, monkeypatch):
    calls = []

    def count(handler):
        def dispatch(request, **kwargs):
            calls.append(request.tool)
            return handler(request, **kwargs)

        return dispatch

    for name in ("vector_search", "get_document", "web_search", "calculate"):
        monkeypatch.setattr(graph, name, count(getattr(graph, name)))

    paused = command("run", QUESTION, "--pause-after", "3")
    key = paused["run_id"]
    assert set(paused) == {
        "run_id", "status", "step_count", "tool_attempts", "final_answer",
        "stop_reason", "clarification",
    }
    assert paused["status"] == "running" and paused["final_answer"] is None
    assert paused["step_count"] == 6 and paused["tool_attempts"] == 3
    with SqliteRuns(database) as runs:
        saved = runs.load(key)
    assert command("trace", key) == {
        "run_id": key, "status": "running", "trace": saved["trace"],
    }
    assert len(saved["trace"]) == 6 and saved["trace"][-1]["node"] == "web_search"
    assert calls == ["vector_search", "get_document", "web_search"]

    result = command("resume", key)
    assert result["run_id"] == key and result["status"] == "completed"
    assert result["step_count"] == 11 and result["tool_attempts"] == 5
    assert command("resume", key) == result
    with SqliteRuns(database) as runs:
        final = runs.load(key)
    assert graph.OfflineGraph().verify_answer(final)
    assert result["final_answer"] == final["final_answer"] and "3 USD" in final["final_answer"]
    assert command("trace", key)["trace"] == final["trace"]
    assert final["trace"][:6] == saved["trace"]
    assert calls == ["vector_search", "get_document", "web_search", "calculate", "calculate"]


def test_text_mode_and_help_use_the_default_local_database(database, capsys, monkeypatch):
    monkeypatch.chdir(database.parent)
    default = database.parent / "research-runs.sqlite3"
    assert main(["--help"]) == 0
    assert "clarify" in capsys.readouterr().out and not default.exists()
    assert main(["run", QUESTION, "--pause-after", "1"]) == 0
    text = capsys.readouterr().out
    key = text.splitlines()[0].removeprefix("Run ")
    assert default.is_file() and f"resume {key}" in text
    assert main(["resume", key]) == 0
    assert "3 USD" in capsys.readouterr().out
    assert main(["trace", key]) == 0
    trace = capsys.readouterr().out
    assert "vector_search" in trace and "completed" in trace and "Time (ms)" in trace
    assert "Equipment A" not in trace and "3 USD" not in trace


def test_clarify_only_advances_the_selected_run(command):
    waiting = command("run", "private-marker")
    key = waiting["run_id"]
    assert waiting["status"] == "waiting" and waiting["tool_attempts"] == 0
    assert waiting["step_count"] == 1 and "hours" in waiting["clarification"]
    assert command("resume", key) == waiting
    trace = command("trace", key)
    assert "private-marker" not in json.dumps(trace)

    other = command("run", QUESTION)
    assert other["run_id"] != key and other["status"] == "completed"
    clarified = command("clarify", key, QUESTION.replace("8 hours", "4 hours"))
    assert clarified["run_id"] == key and clarified["status"] == "completed"
    assert clarified["step_count"] == 12 and clarified["tool_attempts"] == 5
    assert "1.5 USD" in clarified["final_answer"] and clarified["clarification"] is None
    assert command("trace", key)["trace"][:1] == trace["trace"]
    assert command("resume", other["run_id"]) == other
