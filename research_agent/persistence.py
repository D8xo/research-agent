"""Opt-in SQLite checkpoints for separate offline research runs."""

import sqlite3
from pathlib import Path
from threading import Lock
from typing import Self
from uuid import UUID

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import TypeAdapter

from .documents import DocumentRegistry
from .graph import OfflineGraph
from .limits import MAX_TOOL_ATTEMPTS, LimitReached, validate_saved_budget
from .offline import WORKSHOP_PLANNER, Planner
from .state import ResearchState, create_initial_state
from .web_search import RecordedWebSearch

_STATE = TypeAdapter(ResearchState)
_APPLICATION_ID = int.from_bytes(b"RSAG", "big")


def _check_database(connection: sqlite3.Connection, *, create: bool) -> None:
    """Only let the saver create its tables in a dedicated research database."""
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        app_id = connection.execute("PRAGMA application_id").fetchone()[0]
        if app_id == _APPLICATION_ID:
            return
        if not create:
            raise ValueError("Expected an existing research database.")
        if app_id or connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
            raise ValueError("Expected an empty or existing research database.")
        connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")


def _check_id(run_id: str) -> None:
    try:
        if isinstance(run_id, str):
            parsed = UUID(run_id)
            if parsed.version == 4 and str(parsed) == run_id:
                return
    except ValueError:
        pass
    raise ValueError("Expected a research run ID.")


class SqliteRuns:
    """Open a trusted local database. Use create=False to require an existing run file."""

    def __init__(
        self,
        database: str | Path,
        *,
        create: bool = True,
        planner: Planner = WORKSHOP_PLANNER,
        registry: DocumentRegistry | None = None,
        provider: RecordedWebSearch | None = None,
    ):
        path = Path(database)
        if path.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
            raise ValueError("Specify a local .db, .sqlite or .sqlite3 file.")
        self._path = path.absolute()
        self._create = create
        self._planner = planner
        self._registry = registry
        self._provider = provider
        self._connection: sqlite3.Connection | None = None
        self._agent: OfflineGraph | None = None
        # Keep loading and advancing a run together for resume and clarification.
        self._lock = Lock()

    def __enter__(self) -> Self:
        with self._lock:
            if self._connection is not None:
                raise RuntimeError("This database is already open.")
            # LangGraph can issue checkpoint writes from a worker thread.
            # SQLite's rw mode prevents a lookup from racing into creating a new file.
            database = self._path if self._create else self._path.as_uri() + "?mode=rw"
            connection = sqlite3.connect(database, uri=not self._create, check_same_thread=False)
            try:
                _check_database(connection, create=self._create)
                saver = SqliteSaver(
                    connection, serde=JsonPlusSerializer(allowed_msgpack_modules=None)
                )
                self._agent = OfflineGraph(
                    planner=self._planner, registry=self._registry, provider=self._provider,
                    _checkpointer=saver,
                )
            except BaseException:
                connection.close()
                raise
            self._connection = connection
            return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
                self._agent = None

    def _graph(self) -> OfflineGraph:
        if self._agent is None:
            raise RuntimeError("Open SqliteRuns with a 'with' block.")
        return self._agent

    def _new(self, question: str) -> ResearchState:
        if not isinstance(question, str):
            raise ValueError("Expected a text question.")
        state = create_initial_state(question)
        if self._graph()._checkpoint(state["run_id"]) is not None:
            raise ValueError("The generated run ID is already in use.")
        return state

    def start(self, question: str) -> ResearchState:
        """Generate a fresh identity even if this question has been asked before."""
        with self._lock:
            return self._graph().invoke(self._new(question))

    def prepare(self, question: str) -> str:
        """Persist a new run and return its ID before the first decision or tool call."""
        with self._lock:
            state = self._new(question)
            state["plan"] = list(self._planner.tasks)
            self._graph()._execute(state, mode="prepare")
            return state["run_id"]

    def _load(self, run_id: str) -> ResearchState:
        _check_id(run_id)
        raw = self._graph()._checkpoint(run_id)
        if raw is None:
            raise KeyError("No saved run for this ID.")
        # Runs created before tracing have no event history to recover.
        if "trace" not in raw:
            raw = {**raw, "trace": []}
        try:
            state = _STATE.validate_python(raw, strict=True)
            validate_saved_budget(state, self._graph()._registry.access)
        except (ValueError, LimitReached, ArithmeticError):
            raise ValueError("Invalid saved research state.") from None
        if state != raw or state["run_id"] != run_id:
            raise ValueError("The saved state does not match this run.")
        return state

    def load(self, run_id: str) -> ResearchState:
        """Read a detached copy of the latest checkpoint, without executing the graph."""
        with self._lock:
            return self._load(run_id)

    def _check_plan(self, state: ResearchState) -> None:
        if state["plan"] != list(self._planner.tasks):
            raise ValueError("The saved plan does not match this planner.")

    def resume(self, run_id: str, *, pause_after: int | None = None) -> ResearchState:
        """Continue unfinished work up to an optional total number of tool attempts."""
        if pause_after is not None and (
            type(pause_after) is not int or not 1 <= pause_after <= MAX_TOOL_ATTEMPTS
        ):
            raise ValueError(f"pause_after must be an integer from 1 to {MAX_TOOL_ATTEMPTS}.")

        with self._lock:
            state = self._load(run_id)
            if state["status"] != "running":
                return state
            self._check_plan(state)
            if pause_after is not None and len(state["tool_history"]) >= pause_after:
                return state
            # Native pauses commit one tool at a time. Allow a final transition
            # even if the requested attempt is beyond the end of this plan.
            for _ in range(MAX_TOOL_ATTEMPTS + 1):
                state = self._graph()._execute(
                    state, mode="resume", pause_after_tool=pause_after is not None,
                )
                # A legacy thread may have only a finish or clarification transition left.
                state.setdefault("trace", [])
                if (
                    pause_after is None or state["status"] != "running"
                    or len(state["tool_history"]) >= pause_after
                ):
                    return state
            raise RuntimeError("The graph did not reach a tool pause or stop.")

    def clarify(self, run_id: str, question: str) -> ResearchState:
        """Answer a pending clarification using the stored budget and history."""
        with self._lock:
            state = self._load(run_id)
            self._check_plan(state)
            return self._graph().clarify(state, question)
