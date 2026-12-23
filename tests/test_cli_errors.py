"""Offline CLI errors and keyboard interruption using private, temporary run files."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest

from research_agent.cli import main
from research_agent.limits import MAX_TOOL_ATTEMPTS
from research_agent.persistence import SqliteRuns

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"


@pytest.fixture
def database():
    with TemporaryDirectory(dir=ROOT / "tests") as directory:
        yield Path(directory) / "private-path.sqlite3"


def invoke(database, capsys, *args):
    code = main(["--db", str(database), "--json", *args])
    output = capsys.readouterr()
    assert not output.out and output.err.strip()
    assert "Traceback" not in output.err and "private-" not in output.err
    return code, output.err


@pytest.mark.parametrize("args", [
    ("private-command",),
    ("run", "  "),
    ("run", "private-question", "--pause-after", "0"),
    ("run", "private-question", "--pause-after", str(MAX_TOOL_ATTEMPTS + 1)),
    ("run", "private-question", "--pause-after", "private-value"),
    ("resume",),
])
def test_bad_arguments_are_rejected_before_creating_a_run(database, capsys, args):
    assert invoke(database, capsys, *args)[0] == 2
    assert not database.exists()


@pytest.mark.parametrize("command", ["resume", "trace", "clarify"])
def test_lookup_never_creates_a_missing_database(database, capsys, command):
    args = ["private-question"] if command == "clarify" else []
    assert invoke(database, capsys, command, str(uuid4()), *args)[0] == 2
    assert not database.exists()


def test_bad_ids_and_unexpected_clarification_leave_saved_run_alone(database, capsys):
    with SqliteRuns(database) as runs:
        completed = runs.start(QUESTION)
    assert completed["status"] == "completed"
    assert invoke(database, capsys, "trace", "private-id")[0] == 2
    assert invoke(database, capsys, "resume", str(uuid4()))[0] == 2
    assert invoke(database, capsys, "clarify", completed["run_id"], "private-answer")[0] == 2
    with SqliteRuns(database) as runs:
        assert runs.load(completed["run_id"]) == completed


def test_corrupt_database_is_preserved_and_error_is_sanitized(database, capsys):
    original = b"private-file-content" * 100
    database.write_bytes(original)
    assert invoke(database, capsys, "run", "private-question")[0] != 0
    assert database.read_bytes() == original


def test_trace_does_not_claim_an_unowned_sqlite_file(database, capsys):
    with closing(sqlite3.connect(database)) as conn:
        conn.execute("PRAGMA user_version = 9")
    original = database.read_bytes()
    assert original
    assert invoke(database, capsys, "trace", str(uuid4()))[0] == 2
    assert database.read_bytes() == original


@pytest.mark.parametrize(("error", "expected"), [(KeyboardInterrupt, 130), (RuntimeError, 1)])
def test_interruption_reports_the_durable_id_in_json_mode(
    database, capsys, monkeypatch, error, expected
):
    interrupted = []

    def stop(self, run_id, **kwargs):
        interrupted.append(run_id)
        raise error("private-exception")

    with monkeypatch.context() as patch:
        patch.setattr(SqliteRuns, "resume", stop)
        code, message = invoke(database, capsys, "run", QUESTION)
    assert code == expected and len(interrupted) == 1
    key = interrupted[0]
    assert key in message
    with SqliteRuns(database) as runs:
        assert runs.load(key)["step_count"] == 0
        assert runs.resume(key)["status"] == "completed"
