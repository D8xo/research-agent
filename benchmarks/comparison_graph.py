"""Per-run dispatch observations on the application graph, outside the planner."""

from research_agent.graph import Handler, OfflineGraph, StepNode
from research_agent.limits import Step
from research_agent.state import ResearchState, ToolName

from .comparison_inputs import resources
from .comparison_policy import planner
from .comparison_saver import StudySaver
from .development import DevelopmentInput
from .observations import Attempt, Fault
from .rubric import Interruption


class ObservedGraph(OfflineGraph):
    """Observe admitted calls, including retries, independently of the saved history."""

    def __init__(
        self, case: DevelopmentInput, *, adaptive: bool, fault: Interruption | None,
        saver: StudySaver | None = None,
    ):
        registry, provider = resources(case)
        self.attempts: list[Attempt] = []
        self.peak = 0
        self.memory_lost = False
        self.injection: Fault | None = None
        self._schedule = fault
        self._durable = saver is not None
        self.last: ResearchState | None = None
        super().__init__(
            planner=planner(case.question, case.as_of, adaptive=adaptive),
            registry=registry, provider=provider, _checkpointer=saver,
        )

    def _record(self, state: ResearchState) -> ResearchState:
        self.last = state
        self.peak = max(self.peak, state["budget"]["no_progress_steps"])
        return state

    def _decide(self, state: ResearchState) -> ResearchState:
        return self._record(super()._decide(state))

    def _tool_node(self, name: ToolName, handler: Handler) -> StepNode:
        build_node = super()._tool_node
        schedule = self._schedule

        def dispatch(step: Step):
            number = len(self.attempts)
            if (
                schedule and schedule.event == "transient_failure"
                and schedule.tool_attempt == number and name == "web_search"
            ):
                self.injection = Fault(event=schedule.event, tool_attempt=number)
                raise TimeoutError("Scheduled transient failure.")
            return handler(step)

        def execute(state: ResearchState) -> ResearchState:
            def observe(step: Step):
                # The application has already validated and reserved this call.
                attempt = Attempt(
                    run_id=state["run_id"], step=state["step_count"] + 1,
                    action=step.request.model_dump(mode="json", exclude_none=True),
                    outcome="failed", duration_seconds=0.0,
                )
                self.attempts.append(attempt)
                try:
                    result = dispatch(step)
                except TimeoutError:
                    attempt.outcome = "timeout"
                    raise
                if isinstance(result, list):
                    attempt.sources = [
                        row["source"] if row["section"] is not None
                        else row["evidence_id"].removeprefix("web:")
                        for row in result
                    ]
                else:
                    attempt.calculation = result
                return result

            before = len(self.attempts)
            result = build_node(name, observe)(state)
            if len(self.attempts) > before:
                attempt = self.attempts[-1]
                attempt.duration_seconds = (
                    result["budget"]["active_seconds"] - state["budget"]["active_seconds"]
                )
                if result["tool_history"][-1]["outcome"] == "succeeded":
                    attempt.outcome = "succeeded"
                else:
                    attempt.sources = []
                    attempt.calculation = None
                if (
                    not self._durable and schedule and schedule.event != "transient_failure"
                    and len(self.attempts) == schedule.tool_attempt
                ):
                    # No committed writes exist. Stop at the equivalent tool boundary.
                    # The evaluator retains observations but cannot restore the agent.
                    self.memory_lost = True
                    result["status"] = "failed"
                    result["next_action"] = None
                    result["stop_reason"] = "Interrupted without durable state."
            return self._record(result)

        return execute
