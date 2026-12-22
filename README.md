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
the cache disabled. It checks state, dependency compatibility and benchmark
isolation with synthetic data. No real final cases are needed.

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

## Benchmark boundaries

The frozen v1 evaluation contains **60 independent offline workflows**, ten
per category. The curator used fictional source snapshots for reproducible
replay. The [public manifest](benchmarks/manifest.json) contains totals and
integrity digests. The [scoring protocol](benchmarks/protocol.md) defines
what counts as success.

### Development

Run this command to check the version, category totals, digest format and
the local scoring protocol without opening the private cases.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.freeze check-public
```

Use `benchmarks.development.load_development("dev-001")` for approved development
inputs. It reads only `dev-NNN.json` files under `benchmarks/development/` with
the `development` split and no answer fields. There are no development cases
yet. The curator must check the proposed development questions and sources for
overlap before they are used. Replace overlapping development cases. Never
edit v1 in response to development results.

Keep the local `.holdout/` folder, curator session and answer keys out of
development, search indexes, prompts and test fixtures. Tests construct
synthetic records in temporary folders. The real benchmark stays closed until
the final evaluation.

### Owner verification

The protected v1 archive is local to the Windows profile that sealed it. The
owner can verify the stored bytes against the public digest without printing
the contents.

```powershell
.\benchmarks\Protect-Holdout.ps1 -Verify
```

Windows protection depends on that profile. Other programs running as the
owner may also have access. Preserve the protected archive, a separate copy
of the manifest and the ability to recover that Windows profile. The public
manifest alone cannot restore the cases.

### Curator reference for a new freeze

These instructions apply to a fresh private copy, before a manifest exists.
They are not part of setup or routine testing. To inspect the schema without
case data, run the following command.

```powershell
.\.venv\Scripts\python.exe -B -c "import json; from benchmarks.freeze import Holdout; print(json.dumps(Holdout.model_json_schema(), indent=2))"
```

The v1 validator consumes one UTF-8 JSON object on standard input, up to
32 MiB. Use version `v1`, split `final` and ten cases per category. The keys
are `freshness`, `retrieval`, `synthesis`, `calculation`, `insufficient` and
`recovery`. Include a source family, template, question, dated snapshots,
reference and an interruption schedule or null. Use ISO dates (YYYY-MM-DD).

In the private environment, the following example passes the file bytes
directly to the validator, protects them and checks the readback.

```powershell
$privateFile = Read-Host "Full path to the curator's private JSON"
$tool = 'import sys; from benchmarks.freeze import main; sys.stdin = open(sys.argv.pop()); sys.exit(main())'
.\.venv\Scripts\python.exe -B -c $tool freeze $privateFile
if ($LASTEXITCODE -ne 0) { throw "Freeze failed" }
.\.venv\Scripts\python.exe -B -c $tool verify $privateFile
if ($LASTEXITCODE -ne 0) { throw "Verification failed" }

$bytes = [System.IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $privateFile).Path)
try {
    .\benchmarks\Protect-Holdout.ps1 -PrivateBytes $bytes
} finally {
    [Array]::Clear($bytes, 0, $bytes.Length)
}
.\benchmarks\Protect-Holdout.ps1 -Verify
```

The tools refuse to overwrite an existing manifest or protected archive.
Keep all originals private. Share only the aggregate manifest after review.
The digest checks file integrity. The curator separately reviews evidence,
answers and overlap.
