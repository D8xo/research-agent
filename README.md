# research-agent
A stateful AI research agent built with LangGraph that plans and executes multi-step research tasks using web search, document retrieval, numerical calculations, persistent state, and evidence-based reasoning.

## Current scope

The Python package provides an isolated state for each research run. The
development environment includes LangGraph, SQLite checkpoint support, Pydantic,
scikit-learn, Pint and pytest. The agent graph, tools, persistent runs and CLI
remain future work. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for progress.

## Set up on Windows

Use 64-bit Python 3.12 and PowerShell in the workspace root. For a fresh setup,
create a local environment and install the pinned wheels. The initial download
requires access to PyPI. If the environment is already installed, skip to the
checks below.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r .\requirements-dev.txt
```

In VS Code, run **Python: Select Interpreter** and select
`.venv\Scripts\python.exe`. The commands here use that interpreter directly,
so PowerShell activation is optional. Keep the entire `.venv` folder local.

`pyproject.toml` declares the direct dependency ranges. `requirements-dev.txt`
pins the runtime and test packages, including indirect dependencies, to the
wheels tested with CPython 3.12 on Windows x64. Other platforms or Python
versions need a separate set of wheel hashes.

## Run offline checks

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m pytest -q
```

These checks need no credentials, running services or downloaded AI models.
Pytest discovers cases under `tests` with third-party plugin auto-loading and
the cache disabled. It runs the state tests plus dependency compatibility checks.

To run only the original standard-library state tests, without site packages,
use the following command.

```powershell
python.exe -E -S -B -m unittest discover -s tests -p test_state.py -v
```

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
