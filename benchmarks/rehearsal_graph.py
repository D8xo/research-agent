"""Record every tool dispatch of a cited run, and inject its scheduled interruption."""

from research_agent.graph import Handler, OfflineGraph, StepNode
from research_agent.limits import Step
from research_agent.offline import Planner
from research_agent.state import ResearchState, ToolName

from .case_resources import CaseResources
from .comparison_saver import StudySaver
from .observations import Attempt, Fault
from .rubric import Interruption


class ObservedGraph(OfflineGraph):
    """The dispatch log is kept apart from saved history, so a replayed call shows up."""

    def __init__(
        self, tools: CaseResources, planner: Planner, *,
        schedule: Interruption | None = None, saver: StudySaver | None = None,
    ):
        self.tools = tools
        self.attempts: list[Attempt] = []
        self.peak = 0
        self.memory_lost = False
        self.injection: Fault | None = None
        self.last: ResearchState | None = None
        self._schedule = schedule
        self._durable = saver is not None
        super().__init__(
            planner=planner, registry=tools.registry, provider=tools.provider,
            _checkpointer=saver,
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
        event = schedule.event if schedule else None

        def execute(state: ResearchState) -> ResearchState:
            def observe(step: Step):
                action = step.request.model_dump(mode="json", exclude_none=True)
                if action["tool"] == "get_document":
                    # The scorer knows whole sources by their case IDs and no sections.
                    document = action["arguments"]["document_id"]
                    action["arguments"] = {"document_id": self.tools.original_id(document)}
                first_web = name == "web_search" and not any(
                    past.action["tool"] == "web_search" for past in self.attempts
                )
                attempt = Attempt(
                    run_id=state["run_id"], step=state["step_count"] + 1, action=action,
                    outcome="failed", duration_seconds=0.0,
                )
                self.attempts.append(attempt)
                try:
                    if event == "transient_failure" and first_web and self.injection is None:
                        self.injection = Fault(
                            event=event, tool_attempt=schedule.tool_attempt
                        )
                        raise TimeoutError("Scheduled transient failure.")
                    result = handler(step)
                except TimeoutError:
                    attempt.outcome = "timeout"
                    raise
                if isinstance(result, list):
                    attempt.sources = list(dict.fromkeys(
                        self.tools.source_id(row) for row in result
                    ))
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
                    attempt.sources, attempt.calculation = [], None
                if (
                    not self._durable and event in ("after_result_save", "after_checkpoint")
                    and len(self.attempts) == schedule.tool_attempt
                ):
                    # Nothing was saved, so the process stop loses the whole run.
                    self.memory_lost = True
                    result["status"] = "failed"
                    result["next_action"] = None
                    result["stop_reason"] = "Interrupted without durable state."
            return self._record(result)

        return execute
