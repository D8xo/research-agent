"""Data shared between research steps. Keep stored values JSON-compatible."""

from typing import Literal, TypedDict
from uuid import uuid4


type JsonValue = str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]


class ToolAction(TypedDict):
    kind: Literal["tool"]
    tool: str
    arguments: dict[str, JsonValue]


class ClarifyAction(TypedDict):
    kind: Literal["clarify"]
    question: str


class FinishAction(TypedDict):
    kind: Literal["finish"]


type Action = ToolAction | ClarifyAction | FinishAction


class Evidence(TypedDict):
    evidence_id: str
    title: str
    source: str  # Local document ID or public URL.
    section: str | None
    text: str
    published_at: str | None
    retrieved_at: str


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


class ResearchState(TypedDict):
    run_id: str
    question: str
    plan: list[str]
    completed_tasks: list[str]
    next_action: Action | None
    evidence: list[Evidence]
    calculations: list[Calculation]
    tool_history: list[ToolAttempt]
    errors: list[ResearchError]
    step_count: int
    status: Literal["running", "waiting", "completed", "insufficient", "failed"]
    final_answer: str | None


def create_initial_state(question: str) -> ResearchState:
    """Start a new run with its own ID and independent collections."""
    return {
        "run_id": str(uuid4()),
        "question": question,
        "plan": [],
        "completed_tasks": [],
        "next_action": None,
        "evidence": [],
        "calculations": [],
        "tool_history": [],
        "errors": [],
        "step_count": 0,
        "status": "running",
        "final_answer": None,
    }
