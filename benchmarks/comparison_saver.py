"""A single-run SQLite saver for observing scheduled comparison interruptions."""

from sqlite3 import Connection
from threading import Event

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from research_agent.state import ResearchState

from .rubric import Interruption


class Paused(Exception):
    """The designated tool attempt reached its scheduled storage boundary."""


class StudySaver(SqliteSaver):
    """Inject at most one storage stop. Transient failures belong to the tool harness."""

    def __init__(self, connection: Connection, fault: Interruption | None = None):
        super().__init__(connection, serde=JsonPlusSerializer(allowed_msgpack_modules=None))
        self._event = fault.event if fault else None
        self._attempt = fault.tool_attempt if fault else None
        self._stored = Event()
        self._boundary: tuple[str, int] | None = None

    @property
    def stopped(self) -> bool:
        return self._boundary is not None

    def _selected(self, values: dict) -> bool:
        history = values.get("tool_history", [])
        return (
            self._event in ("after_result_save", "after_checkpoint")
            and len(history) == self._attempt
            and history[-1]["step"] == values["step_count"]
        )

    def put_writes(self, config, writes, task_id, task_path=""):
        super().put_writes(config, writes, task_id, task_path)
        if self._event == "after_result_save" and self._selected(dict(writes)):
            self._stored.set()

    def put(self, config, checkpoint, metadata, new_versions):
        values = checkpoint["channel_values"]
        if self.stopped or not self._selected(values):
            return super().put(config, checkpoint, metadata, new_versions)
        if self._event == "after_result_save":
            # These two writes can be scheduled independently. Block only the full
            # checkpoint until the real SQLite task result has been committed.
            if not self._stored.wait(timeout=10):
                raise TimeoutError("The scheduled tool result was not committed.")
        else:
            super().put(config, checkpoint, metadata, new_versions)
        self._boundary = (values["run_id"], values["step_count"])
        raise Paused(self._event)

    def check_boundary(self, state: ResearchState) -> None:
        """Compare the merged graph state with the underlying durable writes."""
        if self._boundary != (state["run_id"], state["step_count"]) or not self._selected(state):
            raise ValueError("The scheduled interruption was not observed for this run.")
        saved = self.get_tuple({"configurable": {"thread_id": state["run_id"]}})
        if saved is None:
            raise ValueError("Missing checkpoint at the interruption.")
        values = saved.checkpoint["channel_values"]
        if self._event == "after_result_save":
            if (
                values["run_id"] != state["run_id"]
                or values["step_count"] != state["step_count"] - 1
                or values["tool_history"] != state["tool_history"][:-1]
                or values["trace"] != state["trace"][:-1]
            ):
                raise ValueError("Expected the checkpoint preceding the saved result.")
            values = {field: value for _, field, value in saved.pending_writes}
        elif saved.pending_writes:
            raise ValueError("Unexpected pending writes after the checkpoint.")
        fields = ResearchState.__required_keys__
        if {key: values[key] for key in fields if key in values} != state:
            raise ValueError("Stored tool state differs from the observed interruption.")
