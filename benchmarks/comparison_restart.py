"""Restart a verified synthetic trial in a clean interpreter using its own SQLite file."""

import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from pydantic import TypeAdapter

from research_agent.limits import MAX_ACTIVE_SECONDS, validate_saved_budget
from research_agent.state import ResearchState

from .comparison_graph import ObservedGraph
from .comparison_inputs import fingerprint
from .comparison_saver import StudySaver
from .development import DevelopmentInput
from .observations import Attempt, Fault
from .rubric import Interruption

HOME = Path(__file__).resolve().parent
_STATE = TypeAdapter(ResearchState)


def _digest(state: ResearchState) -> str:
    return sha256(json.dumps(state, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _database(folder: str) -> Path:
    # Only the fresh workspace directory created for this run can supply the database.
    if not re.fullmatch(r"compare-[a-z0-9_]{8}", folder):
        raise ValueError("Invalid comparison directory.")
    path = HOME / folder / "run.sqlite3"
    if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Expected an unshared comparison database.")
    return path


def _worker() -> None:
    # No planner state, keys or completed results are supplied by the launch request.
    request = json.load(sys.stdin.buffer)
    path = _database(request["folder"])
    case = DevelopmentInput.model_validate(request["case"])
    schedule = Interruption.model_validate(request["schedule"])
    if fingerprint(case, schedule) != request["conditions"]:
        raise ValueError("The comparison conditions changed.")
    with closing(sqlite3.connect(
        path.as_uri() + "?mode=rw", uri=True, check_same_thread=False
    )) as connection:
        graph = ObservedGraph(case, adaptive=True, fault=None, saver=StudySaver(connection))
        before = graph._checkpoint(request["run_id"])
        if before is None or _digest(before) != request["state_hash"]:
            raise ValueError("The saved run changed.")
        validate_saved_budget(before, graph._registry.access)
        if (
            before["status"] != "running" or before["question"] != case.question
            or before["plan"] != list(graph._planner.tasks)
        ):
            raise ValueError("Expected an interrupted run with the same plan.")
        state = graph._execute(before, mode="resume")
        response = {
            "pid": os.getpid(), "run_id": before["run_id"], "step": before["step_count"],
            "seconds": before["budget"]["active_seconds"], "count": len(before["tool_history"]),
            "state": state, "peak": graph.peak,
            "attempts": [a.model_dump(mode="json") for a in graph.attempts],
        }
    print(json.dumps(response, allow_nan=False))


def restart(
    folder: str, case: DevelopmentInput, schedule: Interruption, conditions: str,
    saved: ResearchState,
) -> tuple[ResearchState, list[Attempt], int, Fault]:
    request = {
        "folder": folder, "run_id": saved["run_id"], "case": case.model_dump(mode="json"),
        "schedule": schedule.model_dump(), "conditions": conditions, "state_hash": _digest(saved),
    }
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(TEMP=str(HOME / folder), TMP=str(HOME / folder))
    result = subprocess.run(
        [sys.executable, "-E", "-s", "-B", "-m", "benchmarks.comparison_restart"],
        executable=sys.executable, cwd=HOME.parent, env=env, shell=False,
        input=json.dumps(request, allow_nan=False).encode(), capture_output=True,
        timeout=MAX_ACTIVE_SECONDS, check=True,
    )
    response = json.loads(result.stdout)
    state = _STATE.validate_python(response["state"], strict=True)
    prefix = saved["step_count"]
    if (
        state["run_id"] != saved["run_id"] or state["question"] != saved["question"]
        or state["trace"][:prefix] != saved["trace"]
        or state["tool_history"][:schedule.tool_attempt] != saved["tool_history"]
    ):
        raise ValueError("The restarted run lost its saved prefix.")
    observed = Fault(
        event=schedule.event, tool_attempt=schedule.tool_attempt,
        original_pid=os.getpid(), resumed_pid=response["pid"], resumed_run_id=response["run_id"],
        resumed_step=response["step"], resumed_attempts=response["count"],
        saved_seconds=saved["budget"]["active_seconds"], resumed_seconds=response["seconds"],
    )
    return state, [Attempt.model_validate(x) for x in response["attempts"]], response["peak"], observed


if __name__ == "__main__":
    _worker()
