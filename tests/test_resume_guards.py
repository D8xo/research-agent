"""Reject inconsistent accounting before resuming an offline SQLite thread."""

from copy import deepcopy
from functools import partial
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from research_agent import graph as graph_module
from research_agent.graph import OfflineGraph
from research_agent.limits import run_step
from research_agent.persistence import SqliteRuns

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"


@pytest.fixture
def paused_run(monkeypatch):
    with TemporaryDirectory(dir=ROOT / "tests") as directory:
        database = Path(directory) / "budget.sqlite3"
        # Make the elapsed-time check independent of the host clock's resolution.
        with monkeypatch.context() as patch, SqliteRuns(database) as runs:
            patch.setattr(graph_module, "run_step", partial(run_step, clock=count().__next__))
            key = runs.prepare(QUESTION)
            paused = runs.resume(key, pause_after=2)
            assert paused["status"] == "running" and paused["step_count"] == 4
        with SqliteRuns(database, create=False) as runs:
            yield runs, runs.load(key)


def assert_rejected(runs, saved, changed, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("An inconsistent checkpoint reached graph execution.")

    key = saved["run_id"]
    with monkeypatch.context() as patch:
        patch.setattr(OfflineGraph, "_checkpoint", lambda self, run_id: deepcopy(changed))
        patch.setattr(OfflineGraph, "_execute", forbidden)
        for operation in (runs.load, runs.resume):
            with pytest.raises(ValueError):
                operation(key)
    assert runs.load(key) == saved


@pytest.mark.parametrize(("field", "value"), [
    ("active_seconds", -1.0),
    ("active_seconds", float("nan")),
    ("active_seconds", float("inf")),
    ("no_progress_steps", -1),
    ("no_progress_steps", True),
])
def test_invalid_saved_budget_cannot_continue(paused_run, monkeypatch, field, value):
    runs, saved = paused_run
    changed = deepcopy(saved)
    changed["budget"][field] = value
    assert_rejected(runs, saved, changed, monkeypatch)


def test_each_saved_attempt_must_still_be_charged_to_its_request(paused_run, monkeypatch):
    runs, saved = paused_run
    changed = deepcopy(saved)
    attempts = changed["budget"]["attempts_by_request"]
    first, second = attempts
    del attempts[first]
    assert_rejected(runs, saved, changed, monkeypatch)

    # Restoring the total under the wrong request would evade the per-request cap.
    attempts[second] += 1
    assert sum(attempts.values()) == len(saved["tool_history"])
    assert_rejected(runs, saved, changed, monkeypatch)

    finished = runs.resume(saved["run_id"])
    assert finished["trace"][:4] == saved["trace"]
    assert len(finished["tool_history"]) == 5 and OfflineGraph().verify_answer(finished)


def test_waiting_does_not_refund_stalled_steps(paused_run, monkeypatch):
    runs, _ = paused_run
    waiting = runs.start("How much?")
    assert waiting["budget"]["no_progress_steps"] == 1
    changed = deepcopy(waiting)
    changed["budget"]["no_progress_steps"] = 0
    assert_rejected(runs, waiting, changed, monkeypatch)


def test_saved_steps_and_time_cannot_fall_behind_the_trace(paused_run, monkeypatch):
    runs, saved = paused_run
    changed = deepcopy(saved)
    changed["step_count"] -= 1
    assert_rejected(runs, saved, changed, monkeypatch)

    changed = deepcopy(saved)
    charged = sum(event["duration_seconds"] for event in saved["trace"])
    assert charged == saved["budget"]["active_seconds"] > 1
    changed["budget"]["active_seconds"] = charged - 1
    assert_rejected(runs, saved, changed, monkeypatch)
