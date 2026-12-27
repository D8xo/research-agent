"""Data shared between research steps. Keep stored values JSON-compatible."""

from typing import Literal, NotRequired, TypedDict
from uuid import uuid4


type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]


type ToolName = Literal["web_search", "vector_search", "get_document", "calculate"]
type TraceNode = Literal["decide"] | ToolName
type TraceOutcome = Literal[
    "selected", "succeeded", "retry", "waiting", "completed", "insufficient", "failed",
    "rejected", "error",  # Cited runs only: a refused proposal, a recoverable tool failure.
]
type Outcome = Literal["answer", "abstain"]


class TraceEvent(TypedDict):
    """Only fixed labels and measurements belong in a step trace."""

    step: int
    node: TraceNode
    next_node: TraceNode | None
    outcome: TraceOutcome
    attempt: int | None
    duration_seconds: float


class ToolAction(TypedDict):
    kind: Literal["tool"]
    tool: ToolName
    arguments: dict[str, JsonValue]


class ClarifyAction(TypedDict):
    kind: Literal["clarify"]
    question: str


class AnswerClaim(TypedDict):
    """One statement and the collected evidence IDs offered for it."""

    text: str
    citations: list[str]


class FinishAction(TypedDict):
    kind: Literal["finish"]
    # Present only in cited runs.
    outcome: NotRequired[Outcome]
    claims: NotRequired[list[AnswerClaim]]


type Action = ToolAction | ClarifyAction | FinishAction


class Evidence(TypedDict):
    evidence_id: str
    title: str
    source: str  # Local document ID or public URL.
    section: str | None
    text: str
    published_at: str | None
    retrieved_at: str


class Citation(TypedDict):
    evidence_id: str
    quote: str


class Quantity(TypedDict):
    value: float
    unit: str


class Calculation(TypedDict):
    inputs: list[Quantity]
    formula: str
    result: Quantity


class ToolAttempt(TypedDict):
    step: int
    action: ToolAction
    outcome: Literal["succeeded", "failed"]


class ResearchError(TypedDict):
    step: int
    message: str
    retryable: bool


class RunBudget(TypedDict):
    active_seconds: float
    no_progress_steps: int
    attempts_by_request: dict[str, int]


class ResearchState(TypedDict):
    run_id: str
    question: str
    plan: list[str]
    completed_tasks: list[str]
    next_action: Action | None
    evidence: list[Evidence]
    evidence_steps: dict[str, int]
    citations: list[Citation]
    calculations: list[Calculation]
    tool_history: list[ToolAttempt]
    trace: list[TraceEvent]
    errors: list[ResearchError]
    step_count: int
    budget: RunBudget
    status: Literal["running", "waiting", "completed", "insufficient", "failed"]
    stop_reason: str | None
    final_answer: str | None
    # Set when a cited run finishes. Older checkpoints do not have these keys.
    outcome: NotRequired[Outcome]
    claims: NotRequired[list[AnswerClaim]]


def create_initial_state(question: str) -> ResearchState:
    """Start a new run with its own ID and independent collections."""
    return {
        "run_id": str(uuid4()),
        "question": question,
        "plan": [],
        "completed_tasks": [],
        "next_action": None,
        "evidence": [],
        "evidence_steps": {},
        "citations": [],
        "calculations": [],
        "tool_history": [],
        "trace": [],
        "errors": [],
        "step_count": 0,
        "budget": {
            "active_seconds": 0.0,
            "no_progress_steps": 0,
            "attempts_by_request": {},
        },
        "status": "running",
        "stop_reason": None,
        "final_answer": None,
    }
