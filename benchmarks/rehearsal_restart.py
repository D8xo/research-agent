"""Resume one stopped run in a fresh interpreter, from its own checkpoint database.

The request carries the case input and the run's identity. It never carries the
answer key, the planner's memory or a finished result.
"""

import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from pydantic import TypeAdapter

from research_agent.limits import MAX_ACTIVE_SECONDS, validate_saved_budget
from research_agent.local_model import Generate, ModelUnavailable, OllamaModel, model_planner
from research_agent.state import ResearchState

from .case_resources import case_resources
from .comparison_saver import StudySaver
from .development import DevelopmentInput
from .final_set import FinalInput
from .observations import Attempt, Fault
from .rehearsal_graph import ObservedGraph
from .rubric import Interruption

ROOT = Path(__file__).resolve().parents[1]
COMMAND = ("-m", "benchmarks.rehearsal_restart")
_STATE = TypeAdapter(ResearchState)
_UNAVAILABLE = 3


def _digest(state: ResearchState) -> str:
    return sha256(json.dumps(state, sort_keys=True, allow_nan=False).encode()).hexdigest()


def resume_saved(request: dict, generate: Generate) -> dict:
    """Run in the new process: check the saved run, then continue it."""
    model = FinalInput if request["case"]["split"] == "final" else DevelopmentInput
    case = model.model_validate_json(json.dumps(request["case"]), strict=True)
    tools = case_resources(case)
    path = Path(request["database"])
    with closing(sqlite3.connect(
        path.as_uri() + "?mode=rw", uri=True, check_same_thread=False
    )) as connection:
        graph = ObservedGraph(
            tools, model_planner(case.as_of, generate), saver=StudySaver(connection)
        )
        before = graph._checkpoint(request["run_id"])
        if before is None or _digest(before) != request["state_hash"]:
            raise ValueError("The saved run changed.")
        validate_saved_budget(before, tools.registry.access)
        if before["question"] != case.question:
            raise ValueError("Expected an interrupted run of this case.")
        # A run can reach a limit on the very call it stopped at. It has nothing left to do.
        state = before
        if before["status"] == "running":
            state = graph._execute(before, mode="resume")
    return {
        "pid": os.getpid(), "run_id": before["run_id"], "step": before["step_count"],
        "seconds": before["budget"]["active_seconds"], "count": len(before["tool_history"]),
        "state": state, "peak": graph.peak,
        "attempts": [attempt.model_dump(mode="json") for attempt in graph.attempts],
    }


def restart(
    database: Path, case: DevelopmentInput, schedule: Interruption, saved: ResearchState,
    *, command: Sequence[str] = COMMAND,
) -> tuple[ResearchState, list[Attempt], int, Fault]:
    """Launch the new process and check that it kept the saved work."""
    request = {
        "database": str(database), "run_id": saved["run_id"], "state_hash": _digest(saved),
        "case": case.model_dump(mode="json"),
    }
    # No inherited settings. The model server is reached on loopback without them.
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(TMPDIR=str(database.parent), TEMP=str(database.parent), TMP=str(database.parent))
    result = subprocess.run(
        [sys.executable, "-E", "-s", "-B", *command], cwd=ROOT, env=env, shell=False,
        input=json.dumps(request, allow_nan=False).encode(), capture_output=True,
        timeout=MAX_ACTIVE_SECONDS + 60,
    )
    if result.returncode == _UNAVAILABLE:
        raise ModelUnavailable("The model server was not available after the restart.")
    if result.returncode != 0:
        # The child prints only an exception's type name.
        lines = result.stderr.decode(errors="replace").strip().splitlines()
        cause = lines[-1][:80] if lines else "no message"
        raise RuntimeError(f"The restarted process exited {result.returncode}: {cause}")
    response = json.loads(result.stdout)
    state = _STATE.validate_python(response["state"], strict=True)
    prefix = saved["step_count"]
    if (
        state["run_id"] != saved["run_id"] or state["question"] != saved["question"]
        or state["trace"][:prefix] != saved["trace"]
        or state["tool_history"][:len(saved["tool_history"])] != saved["tool_history"]
    ):
        raise ValueError("The restarted run lost its saved work.")
    fault = Fault(
        event=schedule.event, tool_attempt=schedule.tool_attempt,
        original_pid=os.getpid(), resumed_pid=response["pid"],
        resumed_run_id=response["run_id"], resumed_step=response["step"],
        resumed_attempts=response["count"], saved_seconds=saved["budget"]["active_seconds"],
        resumed_seconds=response["seconds"],
    )
    attempts = [Attempt.model_validate(row) for row in response["attempts"]]
    return state, attempts, response["peak"], fault


def main(generate: Generate | None = None) -> int:
    request = json.load(sys.stdin.buffer)
    try:
        response = resume_saved(request, generate or OllamaModel())
    except ModelUnavailable:
        return _UNAVAILABLE
    except Exception as error:  # A traceback could print case content.
        print(type(error).__name__, file=sys.stderr)
        return 1
    print(json.dumps(response, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
