"""Pair one observed trial per configuration and development case before scoring."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise

from research_agent.contracts import InvalidToolCall, WebSearch, validate_tool_action

from .comparison_inputs import fingerprint
from .development import DevelopmentInput
from .metrics import summarize
from .observations import Trial
from .rubric import Rubric
from .scoring import ClaimKey, Review, Score, score

ARMS = ("fixed", "adaptive", "persistent")


@dataclass(frozen=True)
class Result:
    arm: str
    conditions: str
    trial: Trial
    dispatch_complete: bool = True
    memory_lost: bool = False


def _retries(trial: Trial) -> int:
    """Count actual immediate web retries, including retries that time out again."""
    retries = 0
    for previous, current in pairwise(trial.attempts):
        if (
            previous.outcome != "timeout" or current.step != previous.step + 1
            or previous.run_id != trial.run_id or current.run_id != trial.run_id
        ):
            continue
        try:
            request = validate_tool_action(previous.action)
            if isinstance(request, WebSearch) and request == validate_tool_action(current.action):
                retries += 1
        except InvalidToolCall:
            # The shared scorer reports invalid actions as failures.
            continue
    return retries


def _paired(left: dict[str, Score], right: dict[str, Score]) -> dict:
    counts = {"both_pass": 0, "both_fail": 0, "left_only": 0, "right_only": 0}
    categories = {name: counts.copy() for name in sorted({s.category for s in left.values()})}
    for case_id, first in left.items():
        second = right[case_id]
        if first.passed == second.passed:
            outcome = "both_pass" if first.passed else "both_fail"
        else:
            outcome = "left_only" if first.passed else "right_only"
        counts[outcome] += 1
        categories[first.category][outcome] += 1
    return {"overall": counts, "by_category": categories}


def compare(
    cases: Sequence[tuple[DevelopmentInput, Rubric]], results: Sequence[Result],
    *, fingerprint: Callable = fingerprint,
    reviews: Mapping[str, Mapping[ClaimKey, Review]] | None = None,
) -> dict:
    """Reject incomplete or unmatched designs. Retain every failed run in a valid design."""
    inputs = {case.case_id: (case, key) for case, key in cases}
    if not inputs or len(inputs) != len(cases):
        raise ValueError("Expected distinct, nonempty development cases.")

    trials = {arm: {} for arm in ARMS}
    conditions = {case.case_id: fingerprint(case, key.interruption) for case, key in cases}
    run_ids = set()
    for result in results:
        if (
            not isinstance(result, Result) or result.arm not in ARMS
            or not isinstance(result.trial, Trial)
        ):
            raise ValueError("Expected a trial from a known configuration.")
        trial = result.trial
        case_id = trial.case_id
        if case_id not in inputs or case_id in trials[result.arm]:
            raise ValueError("Unexpected or duplicate trial for this configuration.")
        if (
            not isinstance(trial.run_id, str) or not trial.run_id.strip()
            or trial.run_id.strip() in run_ids
        ):
            raise ValueError("Every trial needs a fresh run ID.")
        if type(result.conditions) is not str or result.conditions != conditions[case_id]:
            raise ValueError("The trial conditions do not match this case and schedule.")
        if type(result.dispatch_complete) is not bool or type(result.memory_lost) is not bool:
            raise ValueError("Expected boolean dispatch and memory observations.")
        if (not result.dispatch_complete or result.memory_lost) and (
            trial.outcome != "failed" or not trial.unresolved_error
        ):
            raise ValueError("Incomplete dispatch or memory loss requires an unresolved failure.")
        run_ids.add(trial.run_id.strip())
        trials[result.arm][case_id] = result
    if any(group.keys() != inputs.keys() for group in trials.values()):
        raise ValueError("Every case needs exactly one trial from each configuration.")

    arms = {}
    scores = {}
    ids = sorted(inputs)
    for arm, group in trials.items():
        scored = {
            key: score(*inputs[key], group[key].trial, (reviews or {}).get(key)) for key in ids
        }
        scores[arm] = scored
        summary = summarize(list(scored.values()))
        summary["memory_losses"] = sum(row.memory_lost for row in group.values())
        summary["incomplete_dispatches"] = sum(not row.dispatch_complete for row in group.values())
        if summary["incomplete_dispatches"]:
            # An incomplete history gives no reliable total, even for observed failures.
            for field in ("tool_attempts", "duplicate_calls", "timeouts", "retries"):
                summary[field] = None
        else:
            summary["timeouts"] = sum(
                attempt.outcome == "timeout"
                for row in group.values() for attempt in row.trial.attempts
            )
            summary["retries"] = sum(_retries(row.trial) for row in group.values())
        arms[arm] = summary
    return {
        "arms": arms,
        "paired": {
            f"{left}_vs_{right}": _paired(scores[left], scores[right])
            for left, right in combinations(ARMS, 2)
        },
        "case_failures": {
            key: {arm: list(scores[arm][key].failures) for arm in ARMS} for key in ids
        },
    }
