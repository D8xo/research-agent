"""Sequential LangGraph routing for the four offline tools."""

from collections.abc import Callable
from contextvars import Context
from copy import deepcopy
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .calculator import calculate
from .citations import (
    ConflictingEvidence, VerificationError, calculation_record, check_tariff_results,
    checked_answer, collect_passages,
)
from .contracts import (
    Calculate, InvalidToolCall, VectorSearch, WebSearch, validate_action, validate_tool_action,
)
from .documents import DocumentRegistry, get_document, load_sample_registry
from .limits import (
    MAX_NO_PROGRESS, MAX_RETRIES, MAX_STEPS, RETRY_LIMIT_REASON, LimitReached, Step,
    request_fingerprint, run_step, validate_budget, validate_saved_budget, web_retry_stop,
    web_timeout_error,
)
from .offline import WORKSHOP_PLANNER, Planner
from .state import (
    Action, Calculation, Evidence, ResearchError, ResearchState, ToolAttempt, ToolName,
    TraceEvent, TraceNode, TraceOutcome,
)
from .uncertainty import workshop_issue
from .vector_search import TfidfIndex, vector_search
from .web_search import MissingRecording, RecordedWebSearch, load_sample_web_search, web_search

type Handler = Callable[[Step], list[Evidence] | Calculation]
type StepNode = Callable[[ResearchState], ResearchState]
_EXPECTED_ERRORS = (
    InvalidToolCall, LimitReached, MissingRecording, TimeoutError, VerificationError,
)
# A cited run may try something else after these. Limits and unverified sources stay fatal.
_RECOVERABLE = (InvalidToolCall, MissingRecording, TimeoutError)


def _fail(state: ResearchState, error: Exception) -> ResearchState:
    if isinstance(error, LimitReached):
        message = str(error)
    elif isinstance(error, TimeoutError):
        message = "The operation timed out."
    elif isinstance(error, VerificationError):
        message = "The evidence or calculation could not be verified."
    elif isinstance(error, MissingRecording):
        message = "The search has no recorded response."
    else:
        message = "The proposed action or its arguments were invalid."
    state["errors"].append({
        "step": state["step_count"],
        "message": message,
        "retryable": isinstance(error, TimeoutError),
    })
    state["status"] = "insufficient" if isinstance(error, VerificationError) else "failed"
    state["stop_reason"] = (
        "Two conflicting passages share the same evidence ID."
        if isinstance(error, ConflictingEvidence) else message
    )
    state["citations"] = []
    state["next_action"] = None
    state["final_answer"] = None
    return state


def _route(state: ResearchState) -> str:
    action = state["next_action"]
    if action is None:
        # A running state without an action follows a refused proposal.
        return "decide" if state["status"] == "running" else END
    return action["tool"] if action["kind"] == "tool" else action["kind"]


def _after_tool(state: ResearchState) -> str:
    if state["status"] != "running":
        return END
    # Only a retry carries the previous validated action into the next step.
    return "web_search" if state["next_action"] is not None else "decide"


def _clarify(state: ResearchState) -> dict:
    # Keep the validated question in next_action for the caller.
    return {
        "status": "waiting", "stop_reason": "The question needs clarification.",
        "final_answer": None, "citations": [],
    }


def _plan_complete(state: ResearchState) -> bool:
    return bool(state["plan"]) and state["completed_tasks"] == state["plan"]


def _transition(
    node: TraceNode, state: ResearchState, complete: Callable[[ResearchState], bool]
) -> tuple[TraceOutcome, TraceNode | None]:
    """Describe the validated route without retaining the proposal or any free text."""
    status = state["status"]
    if status in ("failed", "insufficient"):
        return status, None
    action = state["next_action"]
    if node != "decide":
        if action is not None:
            return "retry", "web_search"
        failed = state["tool_history"][-1]["outcome"] == "failed"
        return ("error" if failed else "succeeded"), "decide"
    if action is None:
        return "rejected", "decide"
    if action["kind"] == "tool":
        return "selected", action["tool"]
    if action["kind"] == "clarify":
        return "waiting", None
    return ("completed" if complete(state) else "insufficient"), None


def _traced(
    node: TraceNode, run: StepNode, complete: Callable[[ResearchState], bool]
) -> StepNode:
    def execute(state: ResearchState) -> ResearchState:
        # Native resume can deliver an older checkpoint directly to the node.
        if "trace" not in state:
            state = {**state, "trace": []}
        result = run(state)
        if result["step_count"] == state["step_count"]:
            return result  # Admission stopped before the step began.

        outcome, next_node = _transition(node, result, complete)
        attempts = len(result["tool_history"])
        elapsed = result["budget"]["active_seconds"] - state["budget"]["active_seconds"]
        # Commit the event with the step's output, including pending SQLite writes.
        result["trace"].append(TraceEvent(
            step=result["step_count"], node=node, next_node=next_node, outcome=outcome,
            attempt=attempts if attempts > len(state["tool_history"]) else None,
            duration_seconds=elapsed,
        ))
        return result

    return execute


class OfflineGraph:
    """Reuse the compiled graph and its read-only resources across independent runs."""

    def __init__(
        self,
        *,
        planner: Planner = WORKSHOP_PLANNER,
        registry: DocumentRegistry | None = None,
        provider: RecordedWebSearch | None = None,
        _checkpointer: BaseCheckpointSaver | None = None,
    ):
        self._planner = planner
        self._cited = planner.answer_kind == "cited"
        self._registry = registry if registry is not None else load_sample_registry()
        index = TfidfIndex(self._registry)
        self._provider = provider if provider is not None else load_sample_web_search()

        def search_local(step: Step) -> list[Evidence]:
            if not isinstance(step.request, VectorSearch):
                raise InvalidToolCall("Expected a local search.")
            hits = vector_search(step.request, index=index)
            if type(hits) is not list or len(hits) > step.request.arguments.limit:
                raise VerificationError("Invalid search result window.")
            for hit in hits:
                if (
                    type(hit) is not dict or hit.keys() != {"score", "evidence"}
                    or type(hit["score"]) not in (int, float) or not 0 < hit["score"] <= 1
                ):
                    raise VerificationError("Invalid search hit.")
            return [hit["evidence"] for hit in hits]

        handlers: dict[ToolName, Handler] = {
            "vector_search": search_local,
            "get_document": lambda step: get_document(step.request, registry=self._registry),
            "web_search": lambda step: web_search(
                step.request, provider=self._provider, timeout_seconds=step.timeout_seconds
            ),
            "calculate": lambda step: calculate(step.request),
        }
        self._tool_nodes = tuple(handlers)
        builder = StateGraph(ResearchState)
        builder.add_edge(START, "decide")
        builder.add_node("decide", _traced("decide", self._decide, self._complete))
        builder.add_node("clarify", _clarify)
        builder.add_node("finish", self._finish)
        for name, handler in handlers.items():
            builder.add_node(
                name, _traced(name, self._tool_node(name, handler), self._complete)
            )
            routes = ["decide", END]
            if name == "web_search":
                routes.append("web_search")
            builder.add_conditional_edges(name, _after_tool, routes)
        builder.add_conditional_edges(
            "decide", _route, [*handlers, "decide", "clarify", "finish", END]
        )
        builder.add_edge("clarify", END)
        builder.add_edge("finish", END)
        self._graph = builder.compile(checkpointer=_checkpointer)

    def _checkpoint(self, run_id: str) -> ResearchState | None:
        """Read one thread without invoking nodes or inheriting external tracing."""
        def read() -> ResearchState | None:
            with tracing_context(enabled=False, parent=False):
                snapshot = self._graph.get_state({"configurable": {"thread_id": run_id}})
                return snapshot.values if snapshot.created_at is not None else None

        return Context().run(read)

    def invoke(self, state: ResearchState) -> ResearchState:
        """Run a copy to a terminal or waiting state without inheriting external tracing."""
        return self._execute(state, mode="start")

    def _execute(
        self, state: ResearchState, *, mode: Literal["start", "prepare", "resume"],
        pause_after_tool: bool = False,
    ) -> ResearchState:
        if state["status"] != "running":
            return deepcopy(state)
        # Malformed caller state must never become a persisted input checkpoint.
        try:
            validate_budget(state)
        except LimitReached:
            raise ValueError("Invalid run budget.") from None

        def execute() -> ResearchState:
            with tracing_context(enabled=False, parent=False):
                # Leave room for the final transition after the last budgeted step.
                config = {"recursion_limit": MAX_STEPS + 3}
                if self._graph.checkpointer is None:
                    if mode != "start":
                        raise RuntimeError("Recovery requires a checkpointer.")
                    return self._graph.invoke(state, config)
                # None continues the latest thread and applies its pending writes.
                # Supplying a state here would start a new pass through the planner.
                return self._graph.invoke(
                    None if mode == "resume" else state,
                    {**config, "configurable": {"thread_id": state["run_id"]}},
                    interrupt_before=["decide"] if mode == "prepare" else None,
                    interrupt_after=self._tool_nodes if pause_after_tool else None,
                    durability="sync",
                )

        return Context().run(execute)

    def clarify(self, state: ResearchState, question: str) -> ResearchState:
        """Continue a waiting run with a clarified question and its existing budget."""
        pending = state["next_action"]
        if state["status"] != "waiting" or not pending or pending["kind"] != "clarify":
            raise ValueError("No clarification is pending.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Expected a clarified question.")
        resumed = deepcopy(state)
        resumed["question"] = question
        resumed["next_action"] = None
        resumed["status"] = "running"
        resumed["stop_reason"] = None
        return self.invoke(resumed)

    def verify_answer(self, state: ResearchState) -> bool:
        """Recheck a completed, cited answer without running a planner or any tools."""
        try:
            answer, citations = checked_answer(state, self._planner, self._registry, self._provider)
            validate_saved_budget(state, self._registry.access)
        except (ValueError, LimitReached, ArithmeticError):
            return False
        return (
            state["status"] == "completed"
            and state["next_action"] is None
            # An abstention may cite nothing. Cited answers are checked claim by claim.
            and (self._cited or bool(citations))
            and state["citations"] == citations
            and state["final_answer"] == answer
        )

    def _complete(self, state: ResearchState) -> bool:
        # A cited run stores an outcome only after its claims have been checked.
        return "outcome" in state if self._cited else _plan_complete(state)

    def _finish(self, state: ResearchState) -> dict:
        complete = self._complete(state)
        return {
            "status": "completed" if complete else "insufficient",
            "stop_reason": None if complete else "The available evidence did not complete the plan.",
            "next_action": None,
        }

    def _admit(self, proposal: object, work: ResearchState) -> Action:
        """Refuse anything the run could not carry out, before it reaches a tool."""
        evidence = {row["evidence_id"] for row in work["evidence"]} if self._cited else None
        action = validate_action(proposal, documents=self._registry.access, evidence=evidence)
        if action["kind"] == "tool":
            if self._cited:
                if self._attempts(action, work) > MAX_RETRIES:
                    raise InvalidToolCall(RETRY_LIMIT_REASON)
            elif len(work["completed_tasks"]) >= len(work["plan"]):
                raise InvalidToolCall("There are no remaining tasks.")
        return action

    def _attempts(self, action: Action, state: ResearchState) -> int:
        request = validate_tool_action(action, documents=self._registry.access)
        return state["budget"]["attempts_by_request"].get(request_fingerprint(request), 0)

    def _progressed(self, action: Action, state: ResearchState) -> bool:
        if action["kind"] == "finish":
            return True
        if action["kind"] != "tool":
            return False  # Repeated clarification is not progress.
        if self._cited:
            return not self._attempts(action, state)
        # Resolving the initial question is progress.
        return not state["tool_history"]

    def _decide(self, state: ResearchState) -> ResearchState:
        work = deepcopy(state)
        work["final_answer"] = None
        work["citations"] = []
        work["stop_reason"] = None
        action = refused = None
        try:
            with run_step(work) as step:
                if not work["plan"]:
                    work["plan"] = list(self._planner.tasks)
                try:
                    try:
                        proposal = self._planner.decide(deepcopy(work))
                    except LimitReached:
                        # Only the admission guard may supply a budget stop message.
                        raise InvalidToolCall("Invalid planner response.") from None
                    except InvalidToolCall:
                        # A planner's own message may quote model text. Do not store it.
                        raise InvalidToolCall("The planner could not produce an action.") from None
                    action = self._admit(proposal, work)
                except InvalidToolCall as error:
                    if not self._cited:
                        raise
                    refused = str(error)  # Fixed application text only.
                else:
                    if action["kind"] == "finish" and (self._cited or _plan_complete(work)):
                        candidate = work
                        if self._cited:
                            candidate = {
                                **work, "outcome": action["outcome"],
                                "claims": deepcopy(action["claims"]),
                            }
                        # Verification spends the final decision's remaining time budget.
                        work["final_answer"], work["citations"] = checked_answer(
                            candidate, self._planner, self._registry, self._provider
                        )
                    step.made_progress = self._progressed(action, state)
            if action is not None and action["kind"] == "clarify":
                # A cited run may always ask its first question, which is a final answer.
                first = self._cited and not any(e["outcome"] == "waiting" for e in work["trace"])
                if work["budget"]["no_progress_steps"] >= MAX_NO_PROGRESS and not first:
                    raise LimitReached("No progress limit reached while clarifying the question.")
                if work["step_count"] >= MAX_STEPS:
                    raise LimitReached("Step limit reached.")
        except _EXPECTED_ERRORS as error:
            return _fail(work, error)
        if refused is not None:
            work["errors"].append(ResearchError(
                step=work["step_count"], message=refused, retryable=False
            ))
        elif self._cited and action["kind"] == "finish":
            # Publish only after the guard has checked the deadline on exit.
            work["outcome"] = action["outcome"]
            work["claims"] = deepcopy(action["claims"])
        work["next_action"] = action
        return work

    def _tool_failure(
        self, work: ResearchState, step: Step | None, error: Exception
    ) -> ResearchState:
        # Only a failed admitted call is recoverable. Its attempt stays "failed".
        if (
            not self._cited or step is None or step.request is None
            or not isinstance(error, _RECOVERABLE)
        ):
            return _fail(work, error)
        if isinstance(error, TimeoutError):
            message = "The operation timed out."
        elif isinstance(error, MissingRecording):
            message = "The search has no recorded response."
        elif isinstance(step.request, Calculate):
            message = "The calculation failed. Check the values and target unit."
        else:
            message = "The tool call failed."
        work["errors"].append(ResearchError(
            step=work["step_count"], message=message,
            retryable=isinstance(error, TimeoutError),
        ))
        work["next_action"] = None
        return work

    def _tool_node(self, name: ToolName, handler: Handler) -> StepNode:
        def execute(state: ResearchState) -> ResearchState:
            work = deepcopy(state)
            action = work["next_action"]
            if (
                not action or action.get("kind") != "tool" or action.get("tool") != name
                or (not self._cited and len(work["completed_tasks"]) >= len(work["plan"]))
            ):
                return _fail(work, InvalidToolCall("Unexpected tool route."))
            new_evidence: list[Evidence] = []
            issue = None
            step = None
            try:
                with run_step(work, action, documents=self._registry.access) as step:
                    attempt = ToolAttempt(
                        step=work["step_count"], action=action, outcome="failed"
                    )
                    work["tool_history"].append(attempt)
                    result = handler(step)
                    if isinstance(step.request, Calculate):
                        result = calculation_record(result, step.request)
                        step.made_progress = result not in work["calculations"]
                    elif type(result) is list and step.request is not None:
                        new_evidence = collect_passages(
                            work["evidence"], result, step.request, self._registry, self._provider
                        )
                        step.made_progress = bool(new_evidence)
                        if result and self._planner.answer_kind == "workshop_cost":
                            issue = workshop_issue(
                                work["evidence"] + new_evidence, self._registry.access
                            )
                            if not issue and isinstance(step.request, WebSearch):
                                check_tariff_results(step.request, new_evidence, self._provider)
                    else:
                        raise VerificationError("Expected a list of passages.")
            except TimeoutError as error:
                if (
                    not self._planner.retry_web_timeouts
                    or step is None or not isinstance(step.request, WebSearch)
                ):
                    return self._tool_failure(work, step, error)
                work["errors"].append(web_timeout_error(work["step_count"]))
                if reason := web_retry_stop(work, step.request):
                    # A cited run gives up on this request only, then decides again.
                    if not (self._cited and reason == RETRY_LIMIT_REASON):
                        work["status"] = "failed"
                        work["stop_reason"] = reason
                    work["next_action"] = None
                return work
            except _EXPECTED_ERRORS as error:
                return self._tool_failure(work, step, error)

            # Publish only after the guard has checked the deadline on exit.
            attempt["outcome"] = "succeeded"
            work["next_action"] = None
            if isinstance(result, list):
                if not result and self._cited:
                    # The planner may reword the search or abstain.
                    work["completed_tasks"].append(action["tool"])
                    return work
                if not result:
                    work["status"] = "insufficient"
                    work["stop_reason"] = {
                        "get_document": "The requested document contained no usable passages.",
                        "web_search": "The recorded web search returned no evidence.",
                        "vector_search": "No relevant local passages were found.",
                    }[action["tool"]]
                    return work
                work["evidence"].extend(new_evidence)
                work["evidence_steps"].update({
                    row["evidence_id"]: attempt["step"] for row in new_evidence
                })
            else:
                work["calculations"].append(result)
            work["completed_tasks"].append(
                action["tool"] if self._cited else work["plan"][len(work["completed_tasks"])]
            )
            if issue:
                work["status"] = "insufficient"
                work["stop_reason"] = issue
            return work

        return execute
