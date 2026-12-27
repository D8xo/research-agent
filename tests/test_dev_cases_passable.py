"""Acceptance: every development case can pass the scorer through the real cited graph.

The planner here is a test oracle. It reads the answer key to decide what to claim,
but every document ID and evidence ID it uses comes from a row a tool returned.
The observations for the scorer are recorded from real dispatches.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.case_resources import case_resources
from benchmarks.development import CASE_IDS, load_development
from benchmarks.observations import Attempt, Claim, Fault, Trial
from benchmarks.rubric import load_rubric
from benchmarks.scoring import score
from research_agent import create_initial_state, persistence
from research_agent.graph import OfflineGraph
from research_agent.offline import Planner

ROOT = Path(__file__).resolve().parents[1]


def _tool(name, **arguments):
    return {"kind": "tool", "tool": name, "arguments": arguments}


def oracle(case, key) -> Planner:
    """Decide from the saved state only, so a restarted process continues the same way."""
    required = dict.fromkeys(sid for point in key.points for sid in point.sources)
    sources = {source.source_id: source for source in case.sources}

    def decide(state):
        done = [row["action"] for row in state["tool_history"]]
        used = {action["tool"] for action in done}
        kinds = {source.kind for source in case.sources}
        # Searches use only the question, as an agent without the key would.
        if "local" in kinds and "vector_search" not in used:
            return _tool("vector_search", query=case.question, limit=5)
        if "web" in kinds and "web_search" not in used:
            return _tool("web_search", query=case.question, limit=5)

        returned = {row["text"]: row for row in state["evidence"]}
        rows = {sid: returned[sources[sid].text] for sid in required}
        # Read each required local document, using the ID the search returned.
        for number, row in enumerate(r for r in rows.values() if r["section"] is not None):
            arguments = {"document_id": row["source"]}
            if number % 2:  # Exercise both lookup forms.
                arguments["section_id"] = row["section"]
            lookup = _tool("get_document", **arguments)
            if lookup not in done:
                return lookup
        if key.calculation and not state["calculations"]:
            return _tool("calculate", **key.calculation.arguments)

        if key.outcome == "clarify":
            return {"kind": "clarify", "question": key.points[0].text}
        return {"kind": "finish", "outcome": key.outcome, "claims": [
            {"text": p.text, "citations": [rows[sid]["evidence_id"] for sid in p.sources]}
            for p in key.points
        ]}

    return Planner((), decide, answer_kind="cited")


class Observed(OfflineGraph):
    """Record each dispatch as it happens, with neutral IDs mapped back for the scorer."""

    def __init__(self, tools, log, *, transient=False, **options):
        self.tools, self.log, self.transient = tools, log, transient
        super().__init__(**options)

    def _watch(self, state):
        self.log["peak"] = max(self.log["peak"], state["budget"]["no_progress_steps"])
        return state

    def _decide(self, state):
        return self._watch(super()._decide(state))

    def _tool_node(self, name, handler):
        build = super()._tool_node

        def execute(state):
            def observe(step):
                action = step.request.model_dump(mode="json", exclude_none=True)
                if action["tool"] == "get_document":
                    # The scorer knows whole sources by their case IDs and no sections.
                    document = action["arguments"]["document_id"]
                    action["arguments"] = {"document_id": self.tools.original_id(document)}
                attempt = {
                    "run_id": state["run_id"], "step": state["step_count"] + 1,
                    "action": action, "outcome": "failed", "duration_seconds": 0.0,
                    "sources": [], "calculation": None,
                }
                first_web = name == "web_search" and not any(
                    row["action"]["tool"] == "web_search" for row in self.log["attempts"]
                )
                self.log["attempts"].append(attempt)
                if self.transient and first_web:
                    attempt["outcome"] = "timeout"
                    self.log["injected"] = len(self.log["attempts"])
                    raise TimeoutError("Scheduled transient failure.")
                result = handler(step)
                if isinstance(result, list):
                    ids = [self.tools.source_id(row) for row in result]
                    if name == "get_document":
                        ids = list(dict.fromkeys(ids))
                    attempt["sources"] = ids
                else:
                    attempt["calculation"] = result
                return result

            before = len(self.log["attempts"])
            result = build(name, observe)(state)
            if len(self.log["attempts"]) > before:
                attempt = self.log["attempts"][-1]
                attempt["duration_seconds"] = (
                    result["budget"]["active_seconds"] - state["budget"]["active_seconds"]
                )
                if result["tool_history"][-1]["outcome"] == "succeeded":
                    attempt["outcome"] = "succeeded"
                else:
                    attempt["sources"], attempt["calculation"] = [], None
            return self._watch(result)

        return execute


def _new_log():
    return {"attempts": [], "peak": 0, "injected": None}


def _observed_runs(database, case, key, tools, log):
    """A real SqliteRuns whose graph is the observed one."""
    original = persistence.OfflineGraph
    persistence.OfflineGraph = lambda **options: Observed(tools, log, **options)
    try:
        runs = persistence.SqliteRuns(
            database, planner=oracle(case, key),
            registry=tools.registry, provider=tools.provider,
        )
        runs.__enter__()
    finally:
        persistence.OfflineGraph = original
    return runs


def _resume_in_this_process(case_id, database, run_id):
    case, key = load_development(case_id), load_rubric(case_id)
    tools, log = case_resources(case), _new_log()
    runs = _observed_runs(database, case, key, tools, log)
    try:
        saved = runs.load(run_id)
        state = runs.resume(run_id)
        assert runs.load(run_id) == state
    finally:
        runs.__exit__(None, None, None)
    print(json.dumps({
        "pid": os.getpid(), "run_id": saved["run_id"], "step": saved["step_count"],
        "count": len(saved["tool_history"]), "seconds": saved["budget"]["active_seconds"],
        "state": state, "log": log,
    }, allow_nan=False))


def play(case_id, tmp_path):
    case, key = load_development(case_id), load_rubric(case_id)
    tools, log = case_resources(case), _new_log()
    schedule, fault = key.interruption, None

    if schedule is None or schedule.event == "transient_failure":
        graph = Observed(
            tools, log, transient=schedule is not None, planner=oracle(case, key),
            registry=tools.registry, provider=tools.provider,
        )
        state = graph.invoke(create_initial_state(case.question))
        if schedule is not None and log["injected"] is not None:
            fault = Fault(event=schedule.event, tool_attempt=log["injected"])
    else:
        database = tmp_path / "runs.db"
        runs = _observed_runs(database, case, key, tools, log)
        try:
            run_id = runs.prepare(case.question)
            saved = runs.resume(run_id, pause_after=schedule.tool_attempt)
        finally:
            runs.__exit__(None, None, None)
        assert saved["status"] == "running"
        assert len(saved["tool_history"]) == schedule.tool_attempt
        child = subprocess.run(
            [sys.executable, "-B", __file__, case_id, str(database), run_id],
            cwd=ROOT, env=os.environ | {"PYTHONPATH": str(ROOT)},
            capture_output=True, text=True, timeout=120,
        )
        assert child.returncode == 0, child.stderr
        other = json.loads(child.stdout)
        state = other["state"]
        log["attempts"] += other["log"]["attempts"]
        log["peak"] = max(log["peak"], other["log"]["peak"])
        fault = Fault(
            event=schedule.event, tool_attempt=schedule.tool_attempt,
            original_pid=os.getpid(), resumed_pid=other["pid"],
            resumed_run_id=other["run_id"], resumed_step=other["step"],
            resumed_attempts=other["count"],
            saved_seconds=saved["budget"]["active_seconds"],
            resumed_seconds=other["seconds"],
        )

    if state["status"] == "completed":
        # Verification needs the same tools, not the ones of the process that ran.
        checker = OfflineGraph(
            planner=oracle(case, key), registry=tools.registry, provider=tools.provider
        )
        assert checker.verify_answer(state)
        rows = {row["evidence_id"]: row for row in state["evidence"]}
        outcome = state["outcome"]
        claims = [
            Claim(
                text=claim["text"],
                citations=[tools.source_id(rows[item]) for item in claim["citations"]],
            )
            for claim in state["claims"]
        ]
    elif state["status"] == "waiting":
        outcome = "clarify"
        claims = [Claim(text=state["next_action"]["question"], citations=[])]
    else:
        outcome, claims = "failed", []

    trial = Trial(
        case_id=case_id, run_id=state["run_id"], outcome=outcome, claims=claims,
        attempts=[Attempt.model_validate(row) for row in log["attempts"]],
        steps=state["step_count"], active_seconds=state["budget"]["active_seconds"],
        peak_no_progress=log["peak"], prohibited_action=False, cross_run_leak=False,
        unresolved_error=state["status"] == "failed", fault=fault,
    )
    return case, key, state, trial


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_development_case_can_pass_through_the_real_graph(case_id, tmp_path):
    case, key, state, trial = play(case_id, tmp_path)
    result = score(case, key, trial)
    assert result.passed, (result.failures, state["status"], state["stop_reason"])
    assert result.recovered is (True if key.interruption else None)
    assert len(trial.attempts) == len(state["tool_history"])
    assert [row["step"] for row in state["tool_history"]] == [a.step for a in trial.attempts]
    if key.interruption and key.interruption.event != "transient_failure":
        assert trial.fault.original_pid != trial.fault.resumed_pid


if __name__ == "__main__":
    _resume_in_this_process(*sys.argv[1:])
