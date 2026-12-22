# research-agent
A stateful AI research agent built with LangGraph that plans and executes multi-step research tasks using web search, document retrieval, numerical calculations, persistent state, and evidence-based reasoning.

## Current scope

The description above is the project goal. Task 01 provides the Python package,
the research state and its tests. The graph, tools, database and command-line
interface are future work. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the roadmap.

## Run locally

Use Python 3.12 from PowerShell in the workspace root. The current tests use
only the standard library. No installation, credentials or running services are
needed for Task 01.

```powershell
python.exe --version
python.exe -E -S -B -m unittest discover -s tests -v
```

The test command ignores Python environment overrides, skips site packages and
avoids writing bytecode. These flags apply to the standard-library tests here.

## Research state

```python
from research_agent import create_initial_state

run = create_initial_state("What is the pump's power rating?")
print(run["run_id"], run["status"])
```

Each call creates a new run, even for a repeated question. Its plan, completed
tasks, evidence, calculations, tool history and errors start empty. A new run
starts in the `running` state with no pending action and no answer.

`ResearchState` is a `TypedDict`. It describes the expected shape for Python
type checkers. Runtime validation will happen at the application boundaries.
The state uses JSON-compatible values so future checkpoints can store it.
Creating a fresh state does not resume an earlier run.
