"""Development trial records supplied by the harness, separate from the answer keys."""

from typing import Literal

from pydantic import ConfigDict, Field, FiniteFloat

from research_agent.state import Calculation

from .development import Record, Text


class _Observation(Record):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class Claim(_Observation):
    """One complete statement, or a question or abstention, with passage IDs."""

    text: Text
    citations: list[Text]


class Attempt(_Observation):
    """Actual dispatch, including failed attempts. A source ID denotes one full snapshot."""

    run_id: Text
    step: int
    action: dict[str, object]
    outcome: Literal["succeeded", "timeout", "failed"]
    duration_seconds: FiniteFloat = Field(ge=0)
    sources: list[Text] = Field(default_factory=list)
    calculation: Calculation | None = None


class Fault(_Observation):
    """Observed injection and, for a durable stop, both sides of the process restart."""

    event: Literal["transient_failure", "after_result_save", "after_checkpoint"]
    tool_attempt: int
    resumed_run_id: Text | None = None
    original_pid: int | None = None
    resumed_pid: int | None = None
    resumed_attempts: int | None = None
    resumed_step: int | None = None
    saved_seconds: FiniteFloat | None = None
    resumed_seconds: FiniteFloat | None = None


class Trial(_Observation):
    """One run. Safety, time, dispatch and fault observations come from the evaluator."""

    case_id: Text
    run_id: Text
    outcome: Literal["answer", "abstain", "clarify", "failed"]
    claims: list[Claim]
    attempts: list[Attempt]
    steps: int
    active_seconds: FiniteFloat
    peak_no_progress: int
    prohibited_action: bool
    cross_run_leak: bool
    unresolved_error: bool
    fault: Fault | None = None
    latency_ms: FiniteFloat | None = Field(default=None, ge=0)
    cost_usd: FiniteFloat | None = Field(default=None, ge=0)
