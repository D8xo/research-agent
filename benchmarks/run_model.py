"""Run the local model on development cases and report what it did.

Development only: cases are loaded by development ID and there is no final-split
option. Each case is one uninterrupted adaptive run. Scheduled failures and stops
belong to the rehearsal runner, so recovery is not exercised here.

    python -B -m benchmarks.run_model [--model NAME] [dev-001 ...]
"""

import json
import sys
from contextlib import suppress
from datetime import date
from statistics import median

from research_agent import create_initial_state
from research_agent.graph import OfflineGraph
from research_agent.local_model import (
    MODEL, SETTINGS, SYSTEM, Generate, ModelUnavailable, OllamaModel, model_digest, model_planner,
)
from research_agent.state import ResearchState

from .case_resources import CaseResources, case_resources
from .development import CASE_IDS, DevelopmentInput, load_development
from .observations import Attempt, Claim, Trial
from .rubric import Rubric, load_rubric
from .scoring import _audit, score


def reported(tools: CaseResources, state: ResearchState) -> tuple[str, list[Claim]]:
    """What the run told the user, with citations mapped to the case's source IDs."""
    if state["status"] == "completed":
        rows = {row["evidence_id"]: row for row in state["evidence"]}
        return state["outcome"], [
            Claim(
                text=claim["text"],
                citations=[tools.source_id(rows[key]) for key in claim["citations"]],
            )
            for claim in state["claims"]
        ]
    if state["status"] == "waiting":
        return "clarify", [Claim(text=state["next_action"]["question"], citations=[])]
    return "failed", []


def observe(case: DevelopmentInput, tools: CaseResources, state: ResearchState) -> Trial:
    """Turn a finished run into the scorer's record, with the case's own source IDs."""
    seconds = {event["step"]: event["duration_seconds"] for event in state["trace"]}
    timeouts = {error["step"] for error in state["errors"] if error["retryable"]}
    calculations = iter(state["calculations"])
    attempts = []
    for row in state["tool_history"]:
        action, step = row["action"], row["step"]
        succeeded = row["outcome"] == "succeeded"
        sources, calculation = [], None
        if action["tool"] == "get_document":
            # The scorer knows whole sources by their case IDs and no sections.
            original = tools.original_id(action["arguments"]["document_id"])
            action = {**action, "arguments": {"document_id": original}}
            sources = [original] if succeeded else []
        elif succeeded and action["tool"] == "calculate":
            calculation = next(calculations)
        elif succeeded:
            sources = list(dict.fromkeys(
                tools.source_id(item) for item in state["evidence"]
                if state["evidence_steps"][item["evidence_id"]] == step
            ))
        attempts.append(Attempt(
            run_id=state["run_id"], step=step, action=action,
            outcome="succeeded" if succeeded else "timeout" if step in timeouts else "failed",
            duration_seconds=seconds.get(step, 0.0), sources=sources, calculation=calculation,
        ))

    outcome, claims = reported(tools, state)
    return Trial(
        case_id=case.case_id, run_id=state["run_id"], outcome=outcome, claims=claims,
        attempts=attempts, steps=state["step_count"],
        active_seconds=state["budget"]["active_seconds"],
        peak_no_progress=min(state["budget"]["no_progress_steps"], 3),
        prohibited_action=False, cross_run_leak=False,
        unresolved_error=state["status"] == "failed",
    )


def run_case(case_id: str, generate: Generate) -> tuple[dict, Rubric]:
    case, key = load_development(case_id), load_rubric(case_id)
    tools = case_resources(case)
    graph = OfflineGraph(
        planner=model_planner(case.as_of, generate),
        registry=tools.registry, provider=tools.provider,
    )
    state = graph.invoke(create_initial_state(case.question))
    if state["status"] == "completed" and not graph.verify_answer(state):
        raise RuntimeError("A completed run did not verify.")
    trial = observe(case, tools, state)
    result = score(case, key, trial)
    cited = {source for claim in trial.claims for source in claim.citations}
    required = {source for point in key.points for source in point.sources}
    number_ok = _audit(case, key, trial, set())[2] if key.calculation else None
    return {
        "case_id": case_id, "category": key.category, "status": state["status"],
        "stop_reason": state["stop_reason"],
        "outcome": trial.outcome, "expected_outcome": key.outcome,
        "cited_required_sources": required <= cited,
        "extra_citations": sorted(cited - required),
        "calculator_correct": number_ok,
        "claims": [claim.model_dump() for claim in trial.claims],
        "expected_points": [point.text for point in key.points],
        "tools": [attempt.action["tool"] for attempt in trial.attempts],
        "refused": sum(event["outcome"] == "rejected" for event in state["trace"]),
        "refusals": [error["message"] for error in state["errors"]],
        "seconds": round(state["budget"]["active_seconds"], 1),
        "scorer_failures": list(result.failures),
    }, key


def summarize(rows: list[dict]) -> dict:
    seconds = [row["seconds"] for row in rows]
    calculations = [row for row in rows if row["calculator_correct"] is not None]
    return {
        "cases": len(rows),
        "finished": sum(row["outcome"] != "failed" for row in rows),
        "right_outcome": sum(row["outcome"] == row["expected_outcome"] for row in rows),
        "right_outcome_and_sources": sum(
            row["outcome"] == row["expected_outcome"] and row["cited_required_sources"]
            for row in rows
        ),
        "calculator_correct": sum(row["calculator_correct"] for row in calculations),
        "calculator_cases": len(calculations),
        "strict_scorer_passes": sum(not row["scorer_failures"] for row in rows),
        "refused_actions": sum(row["refused"] for row in rows),
        "median_seconds": median(seconds),
        "max_seconds": max(seconds),
    }


def main(argv: list[str] | None = None) -> int:
    given = sys.argv[1:] if argv is None else argv
    name = MODEL
    if len(given) > 1 and given[0] == "--model":
        name, given = given[1], given[2:]
    ids = given or list(CASE_IDS)
    if any(case_id not in CASE_IDS for case_id in ids):
        print("Use development case IDs from dev-001 to dev-020.", file=sys.stderr)
        return 2
    model = OllamaModel(name)
    try:
        digest = model_digest(name)
        print(json.dumps({"model": name, "digest": digest, "settings": SETTINGS}), flush=True)
        # Loading the model is not part of any run's time limit.
        with suppress(ValueError):  # Only the loading matters, not the reply.
            model([{"role": "system", "content": SYSTEM}], {"type": "object"}, 600)
        model.calls.clear()
        rows = []
        for case_id in ids:
            rows.append(run_case(case_id, model)[0])
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    except (ModelUnavailable, TimeoutError, ValueError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        return 1
    output = sum(call["output_tokens"] or 0 for call in model.calls)
    spent = sum(call["seconds"] for call in model.calls)
    print(json.dumps({
        "summary": summarize(rows), "date": date.today().isoformat(),
        "model_calls": len(model.calls), "output_tokens": output,
        "output_tokens_per_call_second": round(output / spent, 1) if spent else None,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
