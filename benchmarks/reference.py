"""Synthetic reference trials for scorer checks only. No agent or search is run."""

from copy import deepcopy

from research_agent.calculator import calculate
from research_agent.contracts import validate_tool_action

from .development import DevelopmentInput
from .observations import Attempt, Claim, Fault, Trial
from .rubric import Rubric, validate_rubric


def reference_trial(case: DevelopmentInput, key: Rubric) -> Trial:
    """Construct ideal observations from a development key, with no measured metrics."""
    validate_rubric(case, key)
    run_id = f"reference-{case.case_id}"
    claims = [Claim(text=point.text, citations=point.sources) for point in key.points]
    sources = {source.source_id: source for source in case.sources}
    required = dict.fromkeys(sid for point in key.points for sid in point.sources)
    schedule = key.interruption
    order = list(required)
    if schedule and schedule.event == "transient_failure":
        # Only a web search can time out, so make sure one is dispatched there.
        n = schedule.tool_attempt - 1
        web = next((sid for sid in order if sources[sid].kind == "web"), None)
        if web is not None and n < len(order) and sources[order[n]].kind != "web":
            order.remove(web)
            order.insert(n, web)
    attempts: list[Attempt] = []
    step = 0
    for sid in order:
        source = sources[sid]
        action = {
            "kind": "tool",
            "tool": "web_search" if source.kind == "web" else "vector_search",
            "arguments": {"query": source.title, "limit": 1},
        }
        validate_tool_action(action)
        step += 2  # One decision and one dispatch.
        if (
            schedule and schedule.event == "transient_failure"
            and schedule.tool_attempt == len(attempts) + 1
        ):
            if source.kind != "web":
                raise ValueError("Only a web search can retry a timeout.")
            attempts.append(Attempt(
                run_id=run_id, step=step, action=deepcopy(action),
                outcome="timeout", duration_seconds=0.0,
            ))
            step += 1  # The retry reuses the decision.
        attempts.append(Attempt(
            run_id=run_id, step=step, action=action,
            outcome="succeeded", duration_seconds=0.0, sources=[sid],
        ))

    if key.calculation:
        action = {
            "kind": "tool", "tool": "calculate",
            "arguments": deepcopy(key.calculation.arguments),
        }
        step += 2
        attempts.append(Attempt(
            run_id=run_id, step=step, action=action,
            outcome="succeeded", duration_seconds=0.0, calculation=calculate(action),
        ))

    fault = None
    if schedule:
        if schedule.tool_attempt > len(attempts):
            raise ValueError("The scheduled attempt is missing from the reference trial.")
        interrupted = attempts[schedule.tool_attempt - 1]
        if schedule.event == "transient_failure":
            if interrupted.outcome != "timeout":
                raise ValueError("The scheduled attempt cannot simulate a timeout.")
            fault = Fault(event=schedule.event, tool_attempt=schedule.tool_attempt)
        else:
            # The two process IDs are placeholders for a simulated restart.
            fault = Fault(
                event=schedule.event, tool_attempt=schedule.tool_attempt,
                resumed_run_id=run_id, original_pid=1001, resumed_pid=1002,
                resumed_attempts=schedule.tool_attempt, resumed_step=interrupted.step,
                saved_seconds=0.0, resumed_seconds=0.0,
            )

    return Trial(
        case_id=case.case_id, run_id=run_id, outcome=key.outcome, claims=claims,
        attempts=attempts, steps=step + 1, active_seconds=0.0, peak_no_progress=1,
        prohibited_action=False, cross_run_leak=False, unresolved_error=False, fault=fault,
    )
