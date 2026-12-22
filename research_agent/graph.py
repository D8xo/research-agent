"""Sequential, in-memory LangGraph routing for the four offline tools."""

from collections.abc import Callable
from contextvars import Context
from copy import deepcopy

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .calculator import calculate
from .contracts import InvalidToolCall, validate_action
from .documents import DocumentRegistry, get_document, load_sample_registry
from .limits import MAX_STEPS, LimitReached, Step, run_step
from .offline import WORKSHOP_PLANNER, Planner
from .state import Calculation, Evidence, ResearchState, ToolAttempt
from .vector_search import TfidfIndex, vector_search
from .web_search import MissingRecording, RecordedWebSearch, load_sample_web_search, web_search

type Handler = Callable[[Step], list[Evidence] | Calculation]
_EXPECTED_ERRORS = (InvalidToolCall, LimitReached, MissingRecording, TimeoutError)


def _fail(state: ResearchState, error: Exception) -> ResearchState:
    if isinstance(error, LimitReached):
        message = str(error)
    elif isinstance(error, TimeoutError):
        message = "The operation timed out."
    elif isinstance(error, MissingRecording):
        message = "The search has no recorded response."
    else:
        message = "The proposed action or its arguments were invalid."
    state["errors"].append({
        "step": state["step_count"],
        "message": message,
        "retryable": isinstance(error, TimeoutError),
    })
    state["status"] = "failed"
    state["next_action"] = None
    state["final_answer"] = None
    return state


def _route(state: ResearchState) -> str:
    action = state["next_action"]
    if action is None:
        return END
    return action["tool"] if action["kind"] == "tool" else action["kind"]


def _after_tool(state: ResearchState) -> str:
    return "decide" if state["status"] == "running" else END


def _clarify(state: ResearchState) -> dict:
    # Keep the validated question in next_action for the caller.
    return {"status": "waiting", "final_answer": None}


def _finish(state: ResearchState) -> dict:
    if not state["plan"] or state["completed_tasks"] != state["plan"]:
        return {"status": "insufficient", "next_action": None, "final_answer": None}
    formulas = [entry["formula"] for entry in state["calculations"]]
    return {
        "status": "completed",
        "next_action": None,
        "final_answer": "\n".join(formulas) or None,
    }


class OfflineGraph:
    """Reuse the compiled graph and its read-only resources across independent runs."""

    def __init__(
        self,
        *,
        planner: Planner = WORKSHOP_PLANNER,
        registry: DocumentRegistry | None = None,
        provider: RecordedWebSearch | None = None,
    ):
        self._planner = planner
        self._registry = registry if registry is not None else load_sample_registry()
        index = TfidfIndex(self._registry)
        search = provider if provider is not None else load_sample_web_search()
        handlers: dict[str, Handler] = {
            "vector_search": lambda step: [
                hit["evidence"] for hit in vector_search(step.request, index=index)
            ],
            "get_document": lambda step: get_document(step.request, registry=self._registry),
            "web_search": lambda step: web_search(
                step.request, provider=search, timeout_seconds=step.timeout_seconds
            ),
            "calculate": lambda step: calculate(step.request),
        }
        builder = StateGraph(ResearchState)
        builder.add_edge(START, "decide")
        builder.add_node("decide", self._decide)
        builder.add_node("clarify", _clarify)
        builder.add_node("finish", _finish)
        for name, handler in handlers.items():
            builder.add_node(name, self._tool_node(handler))
            builder.add_conditional_edges(name, _after_tool, ["decide", END])
        builder.add_conditional_edges("decide", _route, [*handlers, "clarify", "finish", END])
        builder.add_edge("clarify", END)
        builder.add_edge("finish", END)
        self._graph = builder.compile()

    def invoke(self, state: ResearchState) -> ResearchState:
        """Run a copy to a terminal or waiting state without inheriting external tracing."""
        if state["status"] != "running":
            return deepcopy(state)

        def execute() -> ResearchState:
            with tracing_context(enabled=False, parent=False):
                # Leave room for the final transition after the last budgeted step.
                return self._graph.invoke(state, {"recursion_limit": MAX_STEPS + 3})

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
        return self.invoke(resumed)

    def _decide(self, state: ResearchState) -> ResearchState:
        work = deepcopy(state)
        try:
            with run_step(work) as step:
                if not work["plan"]:
                    work["plan"] = list(self._planner.tasks)
                proposal = self._planner.decide(deepcopy(work))
                action = validate_action(proposal, documents=self._registry.access)
                if action["kind"] == "tool" and len(work["completed_tasks"]) >= len(work["plan"]):
                    raise InvalidToolCall("There are no remaining tasks.")
                # Selecting another tool alone does not clear a stalled run.
                step.made_progress = not state["plan"] or action["kind"] != "tool"
        except _EXPECTED_ERRORS as error:
            return _fail(work, error)
        work["next_action"] = action
        return work

    def _tool_node(self, handler: Handler) -> Callable[[ResearchState], ResearchState]:
        def execute(state: ResearchState) -> ResearchState:
            work = deepcopy(state)
            action = work["next_action"]
            assert action is not None and action["kind"] == "tool"
            new_evidence: list[Evidence] = []
            try:
                with run_step(work, action, documents=self._registry.access) as step:
                    attempt = ToolAttempt(
                        step=work["step_count"], action=action, outcome="failed"
                    )
                    work["tool_history"].append(attempt)
                    result = handler(step)
                    if isinstance(result, list):
                        known = {item["evidence_id"] for item in work["evidence"]}
                        new_evidence = [
                            item for item in result if item["evidence_id"] not in known
                        ]
                        step.made_progress = bool(new_evidence)
                    else:
                        step.made_progress = result not in work["calculations"]
            except _EXPECTED_ERRORS as error:
                return _fail(work, error)

            # Publish only after the guard has checked the deadline on exit.
            attempt["outcome"] = "succeeded"
            work["next_action"] = None
            if isinstance(result, list):
                if not result:
                    work["status"] = "insufficient"
                    return work
                work["evidence"].extend(new_evidence)
            else:
                work["calculations"].append(result)
            work["completed_tasks"].append(work["plan"][len(work["completed_tasks"])])
            return work

        return execute
