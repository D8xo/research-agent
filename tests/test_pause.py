"""Exercise controlled pauses against the real offline SQLite graph."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research_agent.graph import OfflineGraph
from research_agent.limits import MAX_TOOL_ATTEMPTS
from research_agent.offline import Planner
from research_agent.persistence import SqliteRuns

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"


@pytest.fixture
def database():
    with TemporaryDirectory(dir=ROOT / "tests") as directory:
        yield Path(directory) / "pause.sqlite3"


def test_pause_after_each_attempt_is_absolute_across_reopens(database):
    with SqliteRuns(database) as runs:
        key = runs.prepare(QUESTION)
    previous = []
    for number in range(1, 6):
        with SqliteRuns(database) as runs:
            paused = runs.resume(key, pause_after=number)
            assert paused["status"] == "running" and paused["step_count"] == 2 * number
            assert len(paused["tool_history"]) == number
            assert paused["trace"][:-2] == previous
            assert paused["trace"][-1]["attempt"] == number
            assert runs.load(key) == paused
            assert runs.resume(key, pause_after=number) == paused
            assert runs.resume(key, pause_after=1) == paused
            previous = paused["trace"]

    with SqliteRuns(database) as runs:
        final = runs.resume(key, pause_after=MAX_TOOL_ATTEMPTS)
        assert final["trace"][:-1] == previous
        assert final["step_count"] == 11 and OfflineGraph().verify_answer(final)
        assert runs.resume(key, pause_after=1) == final


def test_wrong_planner_cannot_resume_even_at_a_reached_threshold(database):
    with SqliteRuns(database) as runs:
        key = runs.prepare(QUESTION)
        saved = runs.resume(key, pause_after=1)
    other = Planner(("Other plan",), lambda _: pytest.fail("Unexpected decision"))
    with SqliteRuns(database, planner=other) as runs:
        with pytest.raises(ValueError, match="plan"):
            runs.resume(key, pause_after=1)
        assert runs.load(key) == saved


def test_waiting_stops_before_requested_attempt(database):
    with SqliteRuns(database) as runs:
        key = runs.prepare("How much?")
        waiting = runs.resume(key, pause_after=3)
        assert waiting["status"] == "waiting" and waiting["tool_history"] == []
        assert runs.resume(key, pause_after=3) == waiting


def test_pause_counts_recorded_timeouts_and_preserves_retry_limit(database):
    planner = Planner(("Search the archive",), lambda _: {
        "kind": "tool", "tool": "web_search",
        "arguments": {"query": "Birch Quay workshop tariff archive"},
    })
    with SqliteRuns(database, planner=planner) as runs:
        key = runs.prepare("Archived tariff")
        paused = runs.resume(key, pause_after=2)
        assert paused["status"] == "running" and len(paused["errors"]) == 2
        assert [row["outcome"] for row in paused["trace"]] == ["selected", "retry", "retry"]
    with SqliteRuns(database, planner=planner) as runs:
        stopped = runs.resume(key, pause_after=3)
        assert stopped["status"] == "failed" and "Retry limit" in stopped["stop_reason"]
        assert len(stopped["tool_history"]) == len(stopped["errors"]) == 3
        assert stopped["trace"][:-1] == paused["trace"]
        assert runs.resume(key) == stopped


def test_invalid_pause_never_advances_the_saved_run(database):
    with SqliteRuns(database) as runs:
        key = runs.prepare(QUESTION)
        prepared = runs.load(key)
        for invalid in (True, False, 1.0, "1", -1, 0, MAX_TOOL_ATTEMPTS + 1):
            with pytest.raises(ValueError):
                runs.resume(key, pause_after=invalid)
        assert runs.load(key) == prepared
