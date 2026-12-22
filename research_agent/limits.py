"""Admission and accounting for sequential research steps, including failures."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

from .contracts import DocumentAccess, ToolRequest, WebSearch, validate_tool_action
from .state import ResearchState, RunBudget

MAX_STEPS = 30
MAX_TOOL_ATTEMPTS = 12
MAX_RETRIES = 2
MAX_NO_PROGRESS = 3
MAX_ACTIVE_SECONDS = 120.0
WEB_TIMEOUT_SECONDS = 15.0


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


def _reserve_attempt(budget: RunBudget, request: ToolRequest) -> None:
    attempts = budget["attempts_by_request"]
    if sum(attempts.values()) >= MAX_TOOL_ATTEMPTS:
        raise LimitReached("Tool attempt limit reached.")

    key = request_fingerprint(request)
    count = attempts.get(key, 0)
    if count >= 1 + MAX_RETRIES:
        raise LimitReached("Retry limit reached for this request.")
    attempts[key] = count + 1


@contextmanager
def run_step(
    state: ResearchState,
    action: object | None = None,
    *,
    documents: DocumentAccess | None = None,
    clock: Callable[[], float] = monotonic,
) -> Iterator[Step]:
    """Admit one step, optionally with one tool. Callers mark verified progress.

    Pass timeout_seconds to the tool. A late return is rejected on context exit,
    so publish a result only after leaving the context successfully. Time spent
    outside the context, such as waiting for clarification, is not charged.
    """
    budget = state["budget"]
    if state["status"] != "running":
        raise LimitReached("Run is not active.")
    if state["step_count"] >= MAX_STEPS:
        raise LimitReached("Step limit reached.")
    if budget["no_progress_steps"] >= MAX_NO_PROGRESS:
        raise LimitReached("No progress limit reached.")
    remaining = MAX_ACTIVE_SECONDS - budget["active_seconds"]
    if remaining <= 0:
        raise LimitReached("Active time limit reached.")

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
