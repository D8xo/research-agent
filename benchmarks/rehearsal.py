"""Rehearse the three configurations on development cases with the local model.

    python -B -m benchmarks.rehearsal [--out FILE.jsonl] [dev-001 ...]

`fixed` is the single-pass configuration, `adaptive` chooses each step from the
results, and `persistent` is adaptive with a fresh checkpoint database per run.
Scheduled failures and stops are injected. Only development cases can be named.
The output file gets one line for the configuration, one per finished trial as it
completes and one for the summary.
"""

import argparse
import json
import platform
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from datetime import date
from hashlib import sha256
from importlib import metadata
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from research_agent import create_initial_state, limits, local_model
from research_agent.contracts import unit_registry
from research_agent.local_model import Generate, ModelUnavailable, OllamaModel
from research_agent.state import ResearchState

from .case_resources import case_resources
from .comparison_saver import Paused, StudySaver
from .development import CASE_IDS, DevelopmentInput, load_development
from .observations import Attempt, Trial
from .paired import ARMS, Result, compare
from .rehearsal_graph import ObservedGraph
from .rehearsal_restart import restart
from .rubric import Interruption, Rubric, load_rubric
from .run_model import reported
from .scoring import _audit, _recovered, score

ROOT = Path(__file__).resolve().parents[1]
TRIALS = 1
# Everything that can change a result. A change here needs a new rehearsal.
_CODE = ("research_agent/*.py", "research_agent/*.json", "benchmarks/*.py", "requirements*.txt")
_LIBRARIES = ("langgraph", "langgraph-checkpoint-sqlite", "pydantic", "pint", "scikit-learn")
NOTES = (
    "A process stop is simulated by an exception at the save boundary, then a new process.",
    "Runs lost at a stop end early, which lowers that configuration's latency figures.",
    "Only the adaptive adapter may ask for a calculation after seeing results.",
    "No billed API is used. Cost is not measured.",
    "Strict passes need exact reviewed wording. Final scores need the blinded wording review.",
)


def _sha(data: object) -> str:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode()).hexdigest()


def code_digest() -> str:
    files = sorted(path for pattern in _CODE for path in ROOT.glob(pattern))
    return _sha([
        [path.relative_to(ROOT).as_posix(), sha256(path.read_bytes()).hexdigest()]
        for path in files
    ])


def _low_power() -> str:
    """Low Power Mode slows the model enough to change which runs finish in time."""
    try:
        output = subprocess.run(
            ["/usr/bin/pmset", "-g"], capture_output=True, text=True, timeout=10, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    values = [line.split()[1] for line in output.splitlines() if "lowpowermode" in line]
    return {"0": "off", "1": "on"}.get(values[0] if values else "", "unknown")


def environment() -> dict:
    return {
        "python": platform.python_version(), "system": platform.platform(),
        "libraries": {name: metadata.version(name) for name in _LIBRARIES},
        "low_power_mode": _low_power(),
    }


def configuration(digest: str, server: str = "unrecorded") -> dict:
    """The settings to freeze before the final set is opened."""
    return {
        "ollama": server, "environment": environment(),
        "model": local_model.MODEL, "model_digest": digest,
        "model_settings": local_model.SETTINGS,
        "prompts_sha256": _sha([local_model.SYSTEM, local_model.PLAN_SYSTEM]),
        "code_sha256": code_digest(),
        "trials": TRIALS, "arm_order": "rotates by case position",
        "cache": "model reloaded before every run",
        "limits": {
            "steps": limits.MAX_STEPS, "tool_attempts": limits.MAX_TOOL_ATTEMPTS,
            "retries": limits.MAX_RETRIES, "no_progress": limits.MAX_NO_PROGRESS,
            "active_seconds": limits.MAX_ACTIVE_SECONDS,
            "web_timeout_seconds": limits.WEB_TIMEOUT_SECONDS,
        },
    }


def conditions(case: DevelopmentInput, schedule: Interruption | None, config: dict) -> str:
    """Bind a trial to its input, its schedule and the frozen settings."""
    return _sha({
        "input": case.model_dump(mode="json"),
        "schedule": schedule.model_dump(mode="json") if schedule else None,
        "configuration": config,
    })


def _matches(state: ResearchState, attempts: list[Attempt]) -> bool:
    """A call replayed during a resume must not vanish into the merged checkpoint."""
    history = state["tool_history"]
    return len(history) == len(attempts) and all(
        row["step"] == seen.step and row["action"]["tool"] == seen.action["tool"]
        and (row["outcome"] == "succeeded") == (seen.outcome == "succeeded")
        for row, seen in zip(history, attempts, strict=True)
    )


def run_trial(
    case: DevelopmentInput, schedule: Interruption | None, arm: str, generate: Generate,
    config: dict, *, resume: Callable = restart,
) -> tuple[Result, dict]:
    """One run. Only the case input reaches the agent. Every failure is kept."""
    if arm not in ARMS:
        raise ValueError("Unknown configuration.")
    tools = case_resources(case)
    make = local_model.single_pass_planner if arm == "fixed" else local_model.model_planner
    planner = make(case.as_of, generate)
    state = create_initial_state(case.question)
    run_id = state["run_id"]
    graph = fault = None
    attempts: list[Attempt] = []
    peak = 0
    broken = False
    dispatch_complete = True
    error_type = None
    unit_registry.cache_clear()
    started = perf_counter()
    try:
        with ExitStack() as temporary:
            saver = None
            if arm == "persistent":
                # Checkpoints hold model text, so they stay outside the project.
                folder = Path(temporary.enter_context(TemporaryDirectory(prefix="rehearsal-")))
                database = folder.resolve() / "run.sqlite3"
                connection = sqlite3.connect(database, check_same_thread=False)
                temporary.callback(connection.close)
                saver = StudySaver(connection, schedule)
            graph = ObservedGraph(tools, planner, schedule=schedule, saver=saver)
            attempts = graph.attempts
            try:
                state = graph.invoke(state)
                fault = graph.injection
            except Paused:
                saved = graph._checkpoint(run_id)
                saver.check_boundary(saved)
                state = saved
                connection.close()
                # If the new process dies, its calls cannot be counted.
                dispatch_complete = False
                state, tail, peak, fault = resume(database, case, schedule, saved)
                attempts.extend(tail)
                dispatch_complete = True
            limits.validate_saved_budget(state, tools.registry.access)
            if state["status"] == "completed" and not graph.verify_answer(state):
                raise ValueError("A completed run did not verify.")
    except ModelUnavailable:
        raise  # A missing server is not a result of this configuration.
    except Exception as error:  # One broken run must not discard the others.
        broken = True
        error_type = type(error).__name__
        if str(error).startswith("The restarted process"):
            error_type = str(error)
        if graph is not None and graph.last is not None:
            state = graph.last
    latency = (perf_counter() - started) * 1000

    known = {source.source_id for source in case.sources}
    leaked = state["run_id"] != run_id or state["question"] != case.question or any(
        attempt.run_id != run_id or not known.issuperset(attempt.sources) for attempt in attempts
    )
    broken = broken or leaked or (dispatch_complete and not _matches(state, attempts))
    outcome, claims = ("failed", []) if broken else reported(tools, state)
    trial = Trial(
        case_id=case.case_id, run_id=run_id, outcome=outcome, claims=claims, attempts=attempts,
        steps=state["step_count"], active_seconds=state["budget"]["active_seconds"],
        peak_no_progress=min(max(peak, graph.peak if graph else 0), limits.MAX_NO_PROGRESS),
        # A refused proposal is not a prohibited action, because nothing executed.
        prohibited_action=False, cross_run_leak=leaked,
        unresolved_error=outcome == "failed", fault=fault,
        latency_ms=latency, cost_usd=None,
    )
    result = Result(
        arm, conditions(case, schedule, config), trial, dispatch_complete=dispatch_complete,
        memory_lost=graph is not None and graph.memory_lost,
    )
    detail = {
        "refused_actions": sum(event["outcome"] == "rejected" for event in state["trace"]),
        "stop_reason": state["stop_reason"], "harness_error": error_type,
    }
    return result, detail


def measure(
    case: DevelopmentInput, key: Rubric, result: Result, detail: dict,
    reviews: Mapping | None = None,
) -> dict:
    """Facts that need no judgment of wording, next to the strict score."""
    trial = result.trial
    cited = {source for claim in trial.claims for source in claim.citations}
    required = {source for point in key.points for source in point.sources}
    strict = score(case, key, trial, reviews)
    right = trial.outcome == key.outcome
    return {
        "case_id": case.case_id, "category": key.category, "arm": result.arm,
        "finished": trial.outcome != "failed", "right_outcome": right,
        "right_outcome_and_sources": right and required <= cited,
        "calculator_correct": _audit(case, key, trial, set())[2] if key.calculation else None,
        # Surviving the scheduled event, whatever the wording of the answer.
        "survived_interruption": (
            trial.outcome != "failed" and not strict.duplicate_calls and _recovered(trial, key)
        ) if key.interruption else None,
        "duplicate_calls": strict.duplicate_calls,
        "tool_attempts": strict.tool_attempts,
        "latency_ms": trial.latency_ms,
        "scorer_failures": list(strict.failures),
        **detail,
    }


def totals(rows: Sequence[dict]) -> dict:
    latencies = sorted(row["latency_ms"] for row in rows)

    def count(name: str) -> str:
        values = [row[name] for row in rows if row[name] is not None]
        return f"{sum(values)}/{len(values)}" if values else "unavailable"

    return {
        **{name: count(name) for name in (
            "finished", "right_outcome", "right_outcome_and_sources", "calculator_correct",
            "survived_interruption",
        )},
        "strict_scorer_passes": f"{sum(not row['scorer_failures'] for row in rows)}/{len(rows)}",
        "refused_actions": sum(row["refused_actions"] for row in rows),
        "tool_attempts": sum(row["tool_attempts"] for row in rows),
        "duplicate_calls": sum(row["duplicate_calls"] for row in rows),
        "harness_errors": sum(row["harness_error"] is not None for row in rows),
        "median_seconds": round(median(latencies) / 1000, 1),
        "p95_seconds": round(latencies[ceil(0.95 * len(latencies)) - 1] / 1000, 1),
    }


def rehearse(
    ids: Sequence[str], generate: Generate, config: dict, *, reset: Callable = lambda: None,
    resume: Callable = restart, say: Callable[[str], None] = lambda _: None,
    record: Callable[[dict], None] = lambda _: None,
) -> dict:
    pairs = [(load_development(case_id), load_rubric(case_id)) for case_id in ids]
    results, rows, trials = [], [], []
    for number, (case, key) in enumerate(pairs):
        offset = number % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            reset()
            result, detail = run_trial(
                case, key.interruption, arm, generate, config, resume=resume
            )
            results.append(result)
            rows.append(measure(case, key, result, detail))
            trials.append({
                "arm": arm, "conditions": result.conditions,
                "dispatch_complete": result.dispatch_complete, "memory_lost": result.memory_lost,
                "trial": result.trial.model_dump(mode="json"),
            })
            record({"type": "trial", **trials[-1], "measurement": rows[-1]})
            say(
                f"{case.case_id} {arm}: {result.trial.outcome}, "
                f"{result.trial.latency_ms / 1000:.0f}s"
            )
    schedules = {case.case_id: key.interruption for case, key in pairs}
    paired = compare(
        pairs, results,
        fingerprint=lambda case, _: conditions(case, schedules[case.case_id], config),
    )
    return {
        "scope": "development-rehearsal", "date": date.today().isoformat(),
        "configuration": config, "configuration_sha256": _sha(config),
        "summary": {arm: totals([r for r in rows if r["arm"] == arm]) for arm in ARMS},
        "code_unchanged": code_digest() == config["code_sha256"], "notes": list(NOTES),
        "paired": paired, "measurements": rows, "trials": trials,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, help="Write results to a new JSON Lines file")
    parser.add_argument("cases", nargs="*", help="Development case IDs (default: all 20)")
    args = parser.parse_args(argv)
    ids = args.cases or list(CASE_IDS)
    if any(case_id not in CASE_IDS for case_id in ids) or len(set(ids)) != len(ids):
        print("Use distinct development case IDs from dev-001 to dev-020.", file=sys.stderr)
        return 2
    # Open the file before any run, so a bad path cannot lose finished work.
    try:
        handle = args.out.open("x", encoding="utf-8") if args.out else None
    except OSError:
        print("Choose a new file in an existing folder for --out.", file=sys.stderr)
        return 2
    with handle or nullcontext():
        def record(line: dict) -> None:
            if handle:
                handle.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()

        try:
            config = configuration(local_model.model_digest(), local_model.server_version())
            record({"type": "configuration", "configuration": config})
            report = rehearse(
                ids, OllamaModel(), config, reset=local_model.reset_model, record=record,
                say=lambda line: print(line, file=sys.stderr, flush=True),
            )
        except ModelUnavailable as error:
            print(f"Stopped: {error}", file=sys.stderr)
            return 1
        summary = {
            key: report[key] for key in (
                "scope", "date", "configuration_sha256", "code_unchanged", "summary", "notes",
            )
        }
        record({"type": "summary", **summary, "paired": report["paired"]})
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
