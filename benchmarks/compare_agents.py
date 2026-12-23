"""Compare three configurations on synthetic controls only, using the real graph."""

import argparse
import json
import sqlite3
import subprocess
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from research_agent.contracts import unit_registry
from research_agent.limits import validate_saved_budget
from research_agent.state import ResearchState, create_initial_state

from .comparison_controls import controls
from .comparison_graph import ObservedGraph
from .comparison_inputs import fingerprint, settings
from .comparison_policy import claims
from .comparison_restart import HOME, restart
from .comparison_saver import Paused, StudySaver
from .development import DevelopmentInput
from .observations import Attempt, Trial
from .paired import ARMS, Result, compare
from .rubric import Interruption, validate_rubric


def _matches(state: ResearchState, attempts: list[Attempt]) -> bool:
    """A dispatch replayed during resume must not disappear into a merged checkpoint."""
    history = state["tool_history"]
    return len(history) == len(attempts) and all(
        row["step"] == actual.step and row["action"] == actual.action
        and (row["outcome"] == "succeeded") == (actual.outcome == "succeeded")
        for row, actual in zip(history, attempts, strict=True)
    )


def run_trial(case: DevelopmentInput, arm: str, fault: Interruption | None) -> Result:
    """Send input data to tools and only the question and date to the policy."""
    if arm not in ARMS:
        raise ValueError("Unknown comparison configuration.")
    conditions = fingerprint(case, fault)
    state = create_initial_state(case.question)
    run_id = state["run_id"]
    attempts: list[Attempt] = []
    peak = 0
    observed = graph = None
    failed = False
    dispatch_complete = True
    unit_registry.cache_clear()
    start = perf_counter()
    try:
        with ExitStack() as temporary:
            saver = None
            if arm == "persistent":
                directory = TemporaryDirectory(prefix="compare-", dir=HOME)
                folder = Path(temporary.enter_context(directory))
                db = sqlite3.connect(folder / "run.sqlite3", check_same_thread=False)
                temporary.callback(db.close)
                saver = StudySaver(db, fault)
            graph = ObservedGraph(case, adaptive=arm != "fixed", fault=fault, saver=saver)
            attempts = graph.attempts
            try:
                state = graph.invoke(state)
                observed = graph.injection
            except Paused:
                if saver is None or fault is None:
                    raise ValueError("Unexpected interruption.")
                saved = graph._checkpoint(run_id)
                if saved is None:
                    raise ValueError("Missing interrupted state.")
                state = saved
                saver.check_boundary(saved)
                db.close()
                # If the worker dies, its unreturned calls cannot be counted reliably.
                dispatch_complete = False
                state, tail, peak, observed = restart(folder.name, case, fault, conditions, saved)
                attempts.extend(tail)
                dispatch_complete = True
            validate_saved_budget(state, graph._registry.access)
    except (OSError, RuntimeError, ValueError, sqlite3.Error, subprocess.SubprocessError):
        # Keep execution and restart failures in the denominator. Never try a new run.
        failed = True
        if graph is not None and graph.last is not None:
            state = graph.last
    source_ids = {s.source_id for s in case.sources}
    leaked = (
        state["run_id"] != run_id or state["question"] != case.question
        or any(a.run_id != run_id or not source_ids.issuperset(a.sources) for a in attempts)
    )
    failed = failed or leaked or not _matches(state, attempts) or state["status"] != "completed"
    answer = [] if failed else claims(state)
    latency = (perf_counter() - start) * 1000
    trial = Trial(
        case_id=case.case_id, run_id=run_id, outcome="failed" if failed else "answer",
        claims=answer, attempts=attempts, steps=state["step_count"],
        active_seconds=state["budget"]["active_seconds"],
        peak_no_progress=max(peak, graph.peak if graph is not None else 0),
        prohibited_action=any(
            error["message"] == "The proposed action or its arguments were invalid."
            for error in state["errors"]
        ),
        cross_run_leak=leaked, unresolved_error=failed, fault=observed,
        latency_ms=latency, cost_usd=0.0,
    )
    return Result(
        arm, conditions, trial, dispatch_complete=dispatch_complete,
        memory_lost=graph is not None and graph.memory_lost,
    )


def run() -> dict:
    cases = controls()
    results = []
    for i, (case, key) in enumerate(cases):
        validate_rubric(case, key)
        # Each configuration runs first twice. All six controls receive all three arms.
        offset = i % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            results.append(run_trial(case, arm, key.interruption))
    return {"scope": "synthetic-controls", "settings": settings(), **compare(cases, results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(run(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
