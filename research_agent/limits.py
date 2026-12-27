"""Admission and accounting for sequential research steps, including failures."""

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from time import perf_counter

from .contracts import DocumentAccess, ToolRequest, WebSearch, validate_tool_action
from .state import ResearchError, ResearchState, RunBudget

MAX_STEPS = 30
MAX_TOOL_ATTEMPTS = 12
MAX_RETRIES = 2
MAX_NO_PROGRESS = 3
MAX_ACTIVE_SECONDS = 120.0
WEB_TIMEOUT_SECONDS = 15.0
RETRY_LIMIT_REASON = "Retry limit reached for this request."


class LimitReached(RuntimeError):
    """The proposed step or tool call cannot continue within its budget."""


@dataclass(slots=True)
class Step:
    request: ToolRequest | None
    timeout_seconds: float
    made_progress: bool = False


def request_fingerprint(request: ToolRequest) -> str:
    """Match normalized requests to the admission counters without storing raw queries."""
    return sha256(request.model_dump_json().encode("utf-8")).hexdigest()


def validate_budget(state: ResearchState) -> None:
    """Reject malformed counters before any decision, retry or tool admission."""
    budget = state.get("budget")
    if type(budget) is not dict or budget.keys() != {
        "active_seconds", "no_progress_steps", "attempts_by_request",
    }:
        raise LimitReached("Invalid run budget.")

    steps = state.get("step_count")
    stalled = budget["no_progress_steps"]
    seconds = budget["active_seconds"]
    attempts = budget["attempts_by_request"]
    if (
        type(steps) is not int or steps < 0
        or type(stalled) is not int or stalled < 0
        or type(seconds) not in (int, float) or seconds < 0
        or (type(seconds) is float and not isfinite(seconds))
        or type(attempts) is not dict or len(attempts) > MAX_TOOL_ATTEMPTS
        or any(
            type(key) is not str or not key.strip() or type(count) is not int or count < 1
            for key, count in attempts.items()
        )
    ):
        raise LimitReached("Invalid run budget.")

    # Seeded counters can include earlier work, but cannot erase recorded attempts.
    total = sum(attempts.values())
    history = state.get("tool_history")
    if type(history) is not list or not len(history) <= total <= MAX_TOOL_ATTEMPTS:
        raise LimitReached("Invalid run budget.")


def validate_saved_budget(state: ResearchState, documents: DocumentAccess) -> None:
    """Cross-check the counters against the history saved by this application."""
    validate_budget(state)
    steps = state["step_count"]
    trace = state["trace"]
    if steps > MAX_STEPS or len(trace) > steps:
        raise LimitReached("Invalid saved step count.")

    counts = Counter()
    dispatched = {}
    previous = 0
    for number, attempt in enumerate(state["tool_history"], 1):
        step = attempt["step"]
        if not previous < step <= steps:
            raise LimitReached("Invalid saved attempt order.")
        request = validate_tool_action(attempt["action"], documents=documents)
        counts[request_fingerprint(request)] += 1
        dispatched[step] = (number, request.tool)
        previous = step
    if (
        dict(counts) != state["budget"]["attempts_by_request"]
        or any(n > MAX_RETRIES + 1 for n in counts.values())
    ):
        raise LimitReached("Invalid saved attempt counts.")

    # A checkpoint from before tracing can have an unobserved prefix.
    elapsed = 0.0
    stalls = 0
    for step, event in enumerate(trace, steps - len(trace) + 1):
        duration = event["duration_seconds"]
        attempt = dispatched.get(step)
        if (
            event["step"] != step or not isfinite(duration) or duration < 0
            or event["attempt"] != (attempt[0] if attempt else None)
            or (attempt and event["node"] != attempt[1])
        ):
            raise LimitReached("Invalid saved step trace.")
        elapsed += duration
        # A wait, a failed call or a refused proposal can never count as forward progress.
        stalls = stalls + 1 if event["outcome"] in ("waiting", "retry", "rejected", "error") else 0
    if stalls > state["budget"]["no_progress_steps"]:
        raise LimitReached("Invalid saved progress counter.")
    if elapsed > state["budget"]["active_seconds"] + 1e-9:
        raise LimitReached("Invalid saved active time.")


def _attempt_limit(budget: RunBudget, key: str) -> str | None:
    attempts = budget["attempts_by_request"]
    if sum(attempts.values()) >= MAX_TOOL_ATTEMPTS:
        return "Tool attempt limit reached."
    if attempts.get(key, 0) >= 1 + MAX_RETRIES:
        return RETRY_LIMIT_REASON
    return None


def _reserve_attempt(budget: RunBudget, request: ToolRequest) -> None:
    key = request_fingerprint(request)
    if reason := _attempt_limit(budget, key):
        raise LimitReached(reason)
    attempts = budget["attempts_by_request"]
    attempts[key] = attempts.get(key, 0) + 1


def web_timeout_error(step: int) -> ResearchError:
    """Only this failure may be followed by an automatic retry."""
    return ResearchError(step=step, message="The web search timed out.", retryable=True)


def web_retry_stop(state: ResearchState, request: WebSearch) -> str | None:
    """Check remaining capacity after a timeout. Admission still runs on every retry."""
    validate_budget(state)
    budget = state["budget"]
    if reason := _attempt_limit(budget, request_fingerprint(request)):
        return reason
    if state["step_count"] >= MAX_STEPS - 1:
        return "Too few steps remain for another web search and a decision."
    if budget["no_progress_steps"] >= MAX_NO_PROGRESS:
        return "No progress limit reached."
    if budget["active_seconds"] > MAX_ACTIVE_SECONDS - WEB_TIMEOUT_SECONDS:
        return "Too little active time remains for another web search."
    return None


@contextmanager
def run_step(
    state: ResearchState,
    action: object | None = None,
    *,
    documents: DocumentAccess | None = None,
    clock: Callable[[], float] = perf_counter,
) -> Iterator[Step]:
    """Admit one step, optionally with one tool. Callers mark verified progress.

    Pass timeout_seconds to the tool. A late return is rejected on context exit,
    so publish a result only after leaving the context successfully. Time spent
    outside the context, such as waiting for clarification, is not charged.
    """
    validate_budget(state)
    budget = state["budget"]
    if state["status"] != "running":
        raise LimitReached("Run is not active.")
    if state["step_count"] >= MAX_STEPS:
        raise LimitReached("Step limit reached.")
    if budget["no_progress_steps"] >= MAX_NO_PROGRESS:
        raise LimitReached("No progress limit reached.")
    if budget["active_seconds"] >= MAX_ACTIVE_SECONDS:
        raise LimitReached("Active time limit reached.")
    remaining = MAX_ACTIVE_SECONDS - budget["active_seconds"]

    started = clock()
    run_deadline = started + remaining
    state["step_count"] += 1
    progress = False
    finished = None
    try:
        request = None
        deadline = run_deadline
        if action is not None:
            request = validate_tool_action(action, documents=documents)
        ready = clock()
        if ready >= run_deadline:
            raise LimitReached("Active time limit reached during validation.")
        if request is not None:
            _reserve_attempt(budget, request)
            if isinstance(request, WebSearch):
                deadline = min(run_deadline, ready + WEB_TIMEOUT_SECONDS)

        step = Step(request=request, timeout_seconds=deadline - ready)
        yield step
        finished = clock()
        if finished >= run_deadline:
            raise LimitReached("Active time limit reached.")
        if finished >= deadline:
            raise LimitReached("Web search timeout reached.")
        progress = step.made_progress
    finally:
        budget["active_seconds"] += (clock() if finished is None else finished) - started
        budget["no_progress_steps"] = 0 if progress else budget["no_progress_steps"] + 1
