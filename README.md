# research-agent
A stateful AI research agent built with LangGraph that plans and executes multi-step research tasks using web search, document retrieval, numerical calculations, persistent state, and evidence-based reasoning.

## Current scope

The Python package keeps each run's state separate, validates requests for
four tools and tracks step, retry and time limits. All four tools work offline.
`web_search` replays fictional recorded responses, `vector_search` finds
relevant local sections, `get_document` retrieves approved documents or
sections by ID and `calculate` performs arithmetic and unit conversions.
A LangGraph workflow routes between them and verifies a cited workshop
cost estimate. The Python graph runs in memory by default. The offline CLI
saves each run in SQLite so you can resume interrupted work and inspect its
trace. An optional local model check exercises one recorded web search
through the same graph. Live web access and general model planning are
future work.

## Set up on macOS

Development now happens on macOS with Apple silicon. Use Python 3.12 in the
workspace root. The first install needs access to PyPI.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --require-hashes -r requirements-macos.txt
.venv/bin/python -m pip check
.venv/bin/python -B -m pytest -q
```

`requirements-macos.txt` has the same versions as the Windows pins, minus the
Windows-only `colorama`, with hashes for the macOS wheels. It was verified on
macOS 26.3.1 with CPython 3.12.1. Another Mac may select different wheels.

To try pausing and resuming, start the fictional demo and stop after three
tool calls. Copy the printed run ID into the next two commands.

```sh
question="How much does it cost to run Equipment A for 8 hours in March 2026?"
.venv/bin/python -B -m research_agent run "$question" --pause-after 3
.venv/bin/python -B -m research_agent resume RUN_ID
.venv/bin/python -B -m research_agent trace RUN_ID
```

The resumed run returns a cited estimate of 3 USD after 11 steps and five tool
attempts. Later sections show PowerShell commands from the original Windows
setup. On macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

The optional [local model check](#optional-local-model-compatibility-check),
the [retrieval comparison](#compare-local-retrieval-on-development-questions)
and the archive verification script still require Windows.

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
the cache disabled. It checks state, dependencies, tool requests, run limits,
web replay, local search, exact retrieval, calculations, graph routing,
citation support, uncertainty, retry limits, trace ordering and redaction,
SQLite recovery in a fresh process, model reply validation and benchmark
isolation with synthetic data.
The tests substitute model responses. No real final cases are needed.

To run only the original standard-library state tests, without site packages,
use the following command.

```powershell
python.exe -E -S -B -m unittest discover -s tests -p test_state.py -v
```

## Run the offline CLI in PowerShell

From the workspace root, start the fictional workshop demo and pause after
three tool calls. Keep the run ID and the SQLite file together. Use fictional
inputs here. PowerShell may retain command arguments in its history.

```powershell
$python = ".\.venv\Scripts\python.exe"
$db = "research-runs.sqlite3"
$question = "How much does it cost to run Equipment A for 8 hours in March 2026?"
$paused = & $python -B -m research_agent --db $db --json run $question --pause-after 3 | ConvertFrom-Json
$paused.run_id
$paused.status
$paused.tool_attempts
```

Expect a new ID, `running` and `3`. Resume the same run and inspect its
redacted trace in the same PowerShell session.

```powershell
& $python -B -m research_agent --db $db resume $paused.run_id
& $python -B -m research_agent --db $db trace $paused.run_id
```

The cited estimate is 3 USD. The trace shows 11 steps and five total tool
attempts. Only the two calculations remain after the pause.

- For an uninterrupted run, use `& $python -B -m research_agent run $question`.
  The default database is `research-runs.sqlite3`. Keep this file private.
- `run` accepts `--pause-after N` for 1 to 12 attempts. A run can stop
  sooner if it finishes, needs clarification or fails.
- In normal text mode, `run` prints the ID before the first decision.
  After Ctrl+C (exit code 130), use `resume` with that ID and the same
  database. A call interrupted before its result was saved may run again.
- For a `waiting` run, set `$id` to its printed ID and provide the complete
  question with `& $python -B -m research_agent --db $db clarify $id $question`.
- Put `--db` and `--json` before the command. JSON results contain
  `run_id`, `status`, `step_count`, `tool_attempts`, `final_answer`,
  `stop_reason` and `clarification`. JSON trace output contains only
  `run_id`, `status` and `trace`.
- A successful command exits with code 0, including a planned pause or a
  request for clarification. Check `status` to see whether research finished.
  A failed run or storage error returns 1. Invalid arguments, unknown IDs
  and incompatible databases return 2. Error messages go to stderr.
  For command help, run `& $python -B -m research_agent run --help`.

## Research state

```python
from research_agent import create_initial_state

run = create_initial_state("What is the pump's power rating?")
print(run["run_id"], run["status"])
```

Each call creates a new run, even for a repeated question. Its plan, completed
tasks, evidence, citation records, calculations, tool history and errors
start empty. A new run starts in the `running` state with no pending action
and no answer.

`ResearchState` is a `TypedDict`. It describes the expected shape for Python
type checkers. The application validates tool requests separately at runtime.
The state uses JSON-compatible values. Creating a fresh state always
starts a separate run.

## Run the offline graph

The built-in planner accepts the question format below. Replace `8` with
the number of standard production hours in March 2026, from 0 to 744.
Fractional hours work too. This example uses the fictional workshop data
and excludes the fixed monthly fee.

```python
from research_agent import create_initial_state
from research_agent.graph import OfflineGraph

agent = OfflineGraph()
question = "How much does it cost to run Equipment A for 8 hours in March 2026?"
result = agent.invoke(create_initial_state(question))
print(result["status"], result["step_count"], len(result["tool_history"]))
print(result["final_answer"])
assert agent.verify_answer(result)
```

Expected output

```text
completed 11 5
Estimated metered cost for Equipment A over 8 h at the quoted rate is 3 USD. [local:DOC-001:revision] [local:DOC-001:power] [web:tariff-2026]
(2.5 kW) * (8 h) = 20 kWh [local:DOC-001:power]
(20 kWh) * (0.15 USD/kWh) = 3 USD [local:DOC-001:power] [web:tariff-2026]

Sources
[local:DOC-001:revision] Revision 2 applies to Equipment A at Birch Quay Workshop from 1 February 2026.
[local:DOC-001:power] Equipment A draws 2.5 kW at the electrical supply during a standard production cycle.
[web:tariff-2026] From 1 January through 31 December 2026 the workshop rate is 0.15 USD per kWh.
https://birch-quay.example/workshops/tariff-2026
```

Six decisions and five tool calls consume eleven steps. Vector search finds
the specification revision. Its document ID selects the exact power section.
The tariff search reads up to five recorded results in one call. The demo
keeps the 2026 rate, the archived 2025 rate and the billing FAQ. Only the
current rate and the two relevant local passages support the estimate.
The calculator multiplies power by hours, then multiplies that energy by
the recorded rate.

### How citation checks work

The run keeps the full passages in `evidence`. Each ID in `evidence_steps`
points to the first successful tool step that returned the passage. Each
entry in `citations` pairs an ID with an exact supporting sentence. Repeated
observations of a local section keep the first retrieval time.

Before publishing, the graph checks the saved requests against their
admission counts and the passages against the approved documents and web
recordings. It reproduces the formulas, verifies the requested hours, power,
price and units, and checks both products. Verification shares the final
decision's deadline. It adds no tool calls. Conflicting records for one ID
or an unsupported answer leave the run `insufficient` with no answer or citations.

`agent.verify_answer(result)` rechecks the saved answer and citations against
the same sources, including after a JSON round trip. The check only supports
the fictional workshop question and its known sentence formats. A changed
claim, missing reference or unrelated passage fails verification. The check
cannot establish the truth of a source or interpret arbitrary prose.
Other planners default to returning records and verified formulas without
a cited narrative.

The workshop checks compare power ratings and tariff statements in the
supported formats. Different prices for the same period block the estimate.
A 2025 price, a fixed monthly fee or a notice published after March 2026
cannot supply the March rate. The checks apply to the retrieved passages.
They do not search every document for possible disagreements.

### Clarification and stopping

For an incomplete or unsupported question, the graph returns `waiting`
with a clarification question. Supply a complete revised question to
continue the same run, keeping its ID and remaining budget.

```python
waiting = agent.invoke(create_initial_state("How much will it cost?"))
print(waiting["next_action"]["question"])
continued = agent.clarify(waiting, question)
assert continued["run_id"] == waiting["run_id"]
assert continued["status"] == "completed"
assert continued["stop_reason"] is None
```

Read `status` and `stop_reason` together. Each new or completed run has a
null reason. A run that cannot finish returns no answer or citations.
Calling `invoke` on any stopped or waiting state leaves it unchanged.

| Status | What to expect |
|---|---|
| `waiting` | Read `next_action["question"]` and use `clarify` to supply a revised question. Three consecutive unresolved decisions reach the no-progress limit. |
| `insufficient` | The reason describes missing, conflicting or unverifiable evidence, an empty result or an unfinished plan. The workshop stops before calculating with an unsupported rate. |
| `failed` | The reason explains an invalid action, a tool failure or a budget limit. Check `errors` for the affected steps. |
| `completed` | The plan finished. A successful retry can leave earlier timeouts in `errors`. |

### Retrying a web search

When a web search raises `TimeoutError`, the graph can repeat the same
validated request up to twice. Each retry spends another step and attempt,
without asking the planner again or repeating successful lookups. A retry
needs a full 15-second search window and enough steps for the search and a
subsequent decision. The existing limits can stop retries sooner. For
example, in the workshop plan the decision to search and two consecutive
timeouts reach the three-step stall limit.

Each failed call remains in `tool_history` with a corresponding entry in
`errors`. The `retryable` flag describes a potentially temporary failure.
The graph only schedules automatic retries for web search timeouts. A
missing recording, invalid action, empty result, late return rejected by
the deadline guard or a timeout elsewhere stops without a retry. The
separate local model check allows just one search.

The example below uses the bundled slow recording. Replay raises the
timeout immediately without sleeping or contacting a website.

```python
from research_agent import create_initial_state
from research_agent.graph import OfflineGraph
from research_agent.offline import Planner

def archive_search(state):
    if state["completed_tasks"]:
        return {"kind": "finish"}
    return {
        "kind": "tool", "tool": "web_search",
        "arguments": {"query": "Birch Quay workshop tariff archive"},
    }

archive = OfflineGraph(planner=Planner(("Check the archive.",), archive_search))
stopped = archive.invoke(create_initial_state("Find the archived tariff."))
assert stopped["status"] == "failed" and len(stopped["tool_history"]) == 3
print(stopped["stop_reason"])  # Retry limit reached for this request.
```

The application can supply a different `research_agent.offline.Planner`
with task descriptions and a function that receives a copy of the state.
Each decision must request one allowed tool, ask for clarification or
finish. The graph validates the decision before routing it. Reuse the
compiled graph across runs and call `create_initial_state` for each new
question. External tracing is disabled during offline execution.

## Inspect the local step trace

Print just the trace for a run. The same field is available on states
returned by `SqliteRuns.load` and `SqliteRuns.resume`.

```powershell
@"
import json
from research_agent import create_initial_state
from research_agent.graph import OfflineGraph

question = "How much does it cost to run Equipment A for 8 hours in March 2026?"
result = OfflineGraph().invoke(create_initial_state(question))
for event in result["trace"]:
    print(json.dumps(event, allow_nan=False))
"@ | .\.venv\Scripts\python.exe -B -
```

The example prints 11 events in order, one per budgeted graph step.
Each event has six fields.

| Field | Meaning |
|---|---|
| `step` | One-based position in the run, including decisions. |
| `node` | `decide` or the name of the tool being processed. |
| `next_node` | The next planned decision or tool, or `null` on a stop or wait. |
| `outcome` | `selected`, `succeeded`, `retry`, `waiting`, `completed`, `insufficient` or `failed`. |
| `attempt` | One-based tool dispatch number across the run. Decisions and rejected requests have `null`. |
| `duration_seconds` | Active time charged for this step, including validation and failed work. |

A timeout followed by a retry has its own attempt number. The retry gets
the next number. A request rejected during validation can use a step
without a dispatch. A refusal before a step begins adds no event. Check
`status` for the final state of the run. Routing to wait or finish adds
no extra step. Pauses and checkpoint writes are outside the step timer.

Only fixed labels and numbers enter generated traces. Questions, plans,
arguments, documents, links, answers and exception messages stay out.
The **full state and SQLite files remain private**. Each saved step carries
its event, so resuming preserves the existing timings. Runs saved before
tracing began only show newly executed steps with their original numbering.

## Save and reopen runs in SQLite

`OfflineGraph()` keeps the existing in-memory behavior. To save work, use
`SqliteRuns` with a dedicated local database. The parent folder must exist.
Use a new file or a database this application created. No database server,
model or API key is required.

Run both commands in one PowerShell session from the workspace root. The
first Python process creates a completed run and a waiting run. The second
opens the same file and receives only their IDs.

```powershell
$runIds = @"
from research_agent.persistence import SqliteRuns

question = "How much does it cost to run Equipment A for 8 hours in March 2026?"
with SqliteRuns("research-runs.sqlite3") as runs:
    print(runs.start(question)["run_id"])
    print(runs.start("How much will it cost?")["run_id"])
"@ | .\.venv\Scripts\python.exe -B -
$runIds

@"
import sys
from research_agent.persistence import SqliteRuns

with SqliteRuns("research-runs.sqlite3") as runs:
    completed = runs.load(sys.argv[1])
    waiting = runs.load(sys.argv[2])
    print(completed["status"], waiting["status"])
    question = "How much does it cost to run Equipment A for 4 hours in March 2026?"
    clarified = runs.clarify(waiting["run_id"], question)
    print(clarified["calculations"][-1]["result"])
    assert runs.load(completed["run_id"]) == completed
"@ | .\.venv\Scripts\python.exe -B - @runIds
```

The second process prints `completed waiting`, then the four-hour
estimate of 1.5 USD. The first run keeps its eight-hour estimate of 3 USD.
Save the IDs if you want to look up either run later.

- `start(question)` creates a new run even for a repeated question. Its
  generated UUID is the LangGraph thread ID. The graph saves each step
  synchronously before moving on.
- `load(run_id)` returns a detached copy of the latest saved state.
  It checks the state shape and ID without running the planner or tools.
  A malformed ID raises `ValueError`. An unknown ID raises `KeyError`.
- `clarify(run_id, question)` reads the current waiting state and continues
  with the same ID, history and remaining budget. Reopen with the same
  planner and data. Use one writer per run. Each open handle serializes
  its operations and closes its connection when the `with` block ends.

Keep the database and any `-wal` and `-shm` files private. Checkpoints
include the questions, passages, answers and tool history in unencrypted
form. Open only trusted files. Run IDs separate the histories within the
database. Anyone with access to the file can read them.

### Recover interrupted runs

Use `prepare(question)` to save the plan and get a run ID before any
decisions or tool calls. Keep the printed ID. If Python exits early, repeat
only the second command with the same database, planner and data. In a new
PowerShell session, set `$runId` to the saved ID first.

```powershell
$runId = @"
from research_agent.persistence import SqliteRuns

question = "How much does it cost to run Equipment A for 8 hours in March 2026?"
with SqliteRuns("research-runs.sqlite3") as runs:
    print(runs.prepare(question))
"@ | .\.venv\Scripts\python.exe -B -
$runId

@"
import sys
from research_agent.persistence import SqliteRuns

with SqliteRuns("research-runs.sqlite3") as runs:
    state = runs.resume(sys.argv[1])
    print(state["status"], state["step_count"], len(state["tool_history"]))
    print(state["final_answer"] or state["stop_reason"])
"@ | .\.venv\Scripts\python.exe -B - $runId
```

The example prints `completed 11 5` and a cited estimate of 3 USD.
Calling `resume(run_id)` again returns the saved answer. It also leaves
failed, insufficient and waiting runs unchanged. Use `clarify` to answer a
pending question.

LangGraph saves tool results in SQLite and can reuse them even if the process
stops before the next full checkpoint. Saved attempts and active time still
count against the run's limits. Time spent offline does not. A saved timeout
can trigger the next allowed retry. If a process stops **before the result is
saved**, the unfinished call can run again.

## Optional local model compatibility check

The default workshop agent stays deterministic. This separate Windows x64
check runs [Qwen2.5 0.5B](https://ollama.com/library/qwen2.5:0.5b) on the
CPU using [llama.cpp](https://anaconda.org/conda-forge/llama.cpp) build 6191.
It uses fictional workshop data and needs no API key or running server.

**One-time setup** uses the pinned Python environment above. Skip this
step if the local assets are already present.

```powershell
.\.venv\Scripts\python.exe -B -m research_agent.model_setup
```

Setup downloads about 510 MB from the Ollama registry and conda-forge.
The weights, licenses, cached archives and extracted runtime use about
723 MB in `.venv\local-llm`. Keep that folder local. The setup checks file
sizes and SHA-256 digests and refuses to replace modified files. Recreating
the virtual environment also requires restoring the model assets.

**Run the real check offline** from the workspace root.

```powershell
.\.venv\Scripts\python.exe -B -m research_agent.model_check
```

The command verifies the local model and runtime before it starts.
A passing run prints `PASS | web:tariff-2026 | 0.15 USD/kWh`. It reports
active graph time separately from startup and file verification.

The model chooses from three recorded queries or a finish action using a
restricted JSON format. The graph validates the proposed search and sends
the recorded passage back to the model. The second reply must finish and
report the price per kWh from that passage. The rate stays separate from
the graph action. Invalid output, another search, a wrong rate or a timeout
fails the check. Each call is limited to 60 generated tokens and 50 seconds,
with no automatic retries.

This checks two structured decisions around one tool call. It does not
establish reliability on open-ended questions or verify citations. The
regular test suite needs neither the model files nor a network connection.

## Run the local model on practice cases

`research_agent/local_model.py` lets the open-weight model `qwen3.5:9b-q4_K_M` in
[Ollama](https://ollama.com) choose each action of a cited run. It talks only to
`127.0.0.1:11434`, and no API key or payment is involved. Download the model once
(6.6 GB), open the Ollama app, then run some or all of the 20 development cases.

```sh
ollama pull qwen3.5:9b-q4_K_M
.venv/bin/python -B -m benchmarks.run_model dev-004 dev-012
.venv/bin/python -B -m benchmarks.run_model
.venv/bin/python -B -m benchmarks.run_model --model qwen2.5-coder:7b
```

The last command compares another downloaded model. The model's hidden
reasoning is switched off.

Each case prints one JSON line with the answer, its cited sources, the expected
points, the time used and any refused actions, followed by a summary. The runner
cannot open the sealed set.

The model sees passages as `E1` and local documents as `D1`, and the adapter
restores the real IDs. Its replies must follow a JSON schema and are then checked
by the graph like any other proposal. The schema makes the model search both the
local documents and the web before anything else, lets each search succeed at
most twice and does not offer a document it has already read. Text fields have
length limits.
If an answer states a number that no passage, date or question contains, and
nothing has been calculated yet, the adapter asks for the calculation instead.
A reply that is late, cut off or unreadable counts as a refused proposal. A
missing server or model stops the command instead.

Every question has 120 active seconds, including model time. Low Power Mode makes
the model noticeably slower. `strict_scorer_passes` counts only answers that
match a reviewed wording exactly, so free text normally needs the wording review
in `benchmarks/protocol-v2.md`. Recovery cases run here without their scheduled
failure or stop.

## Rehearse the three configurations

This runs the development cases through all three configurations with the local
model, including the scheduled timeouts and process stops. On an Apple M2 it
takes about half an hour for all 20 cases. Keep the Mac on power with Low Power
Mode off.

```sh
.venv/bin/python -B -m benchmarks.rehearsal --out ~/rehearsal.jsonl
.venv/bin/python -B -m benchmarks.rehearsal dev-019
```

| Name | Configuration |
|---|---|
| `fixed` | Single-pass. It writes both search queries and decides whether to calculate before seeing any result, and never replans. |
| `adaptive` | Chooses each step from the results, in memory. |
| `persistent` | Adaptive with a fresh checkpoint database outside the project. A stopped run resumes in a new process. |

The model is reloaded before every run, so no run reuses another's cached
prompt. The `--out` file must be new. It gets the configuration first, then each
trial as soon as it finishes, then the summary. A stop is simulated at the save
boundary rather than by killing the process.

The summary counts finished runs, right outcomes, required citations, calculator
results, survived interruptions and time. `strict_scorer_passes` needs a
reviewed wording, so it is not a final score.

## Run the final evaluation

The sealed set is run once. Do this only after the code and the model are final.

1. Restart the Mac and check that at least 5 GB of disk is free, because the model
   makes macOS use swap space.
2. Plug in the Mac, keep the lid open, turn Low Power Mode off and turn automatic
   updates off for macOS and Ollama until the exam is graded.
3. Open Ollama, then record the settings and commit `benchmarks/frozen-v2.json`:

```sh
.venv/bin/python -B -m benchmarks.final_run freeze
```

4. Close any coding assistant and other heavy apps, then run these yourself from
   the project folder. Each asks for the passphrase.

```sh
.venv/bin/python -B -m benchmarks.final_run run
.venv/bin/python -B -m benchmarks.final_run grade
```

`run` makes 180 runs and takes about three hours. It keeps the Mac from idle
sleeping. If it stops, run the same command again: saved runs are never repeated,
and the report counts the restarts. It refuses to start if the settings differ
from the freeze or less than 1 GB of disk is free. It discards a run if the code,
Ollama, model or power mode changed while it ran, and stops after a fault of the
Mac or three broken runs in a row.

`grade` shows a blank Claude session the claims that match no reviewed wording,
pooled and shuffled, without saying which configuration wrote them. Each decision
is saved and never asked again. It uses your Claude plan and does not need
Ollama. It still works if the machine or code changed after the runs, and the
report says whether the code did.

Both write to `~/research-agent-final`. Everything in `private/` there contains
case content. Only `report.json`, beside it, holds totals alone, so only that
file may be brought back into the project.

## Tool requests and limits

Every proposed tool action has `kind="tool"`, a tool name and an arguments
object. `research_agent.contracts.validate_tool_action` returns an immutable
Pydantic request or raises `InvalidToolCall`. Unknown tools, extra fields and
incorrect types are rejected. Only the application selects the web provider,
local index, document permissions and execution limits.

| Tool | Accepted arguments |
|---|---|
| `web_search` | Printable `query` of 1 to 500 characters before trimming, plus optional integer `limit` from 1 to 5 (default 5). |
| `vector_search` | The same arguments, scoped to the application's local index. |
| `get_document` | Approved `document_id` and optional `section_id`. IDs are case-sensitive, start with a letter or digit and use up to 64 ASCII letters, digits, hyphens or underscores. |
| `calculate` | A quantity in `input`, an `operation` and, where applicable, `other` and `target`. Each quantity has a finite numeric `value` and a `unit`. |

A conversion is the default operation and requires a target unit. The other
operations are `add`, `subtract`, `multiply` and `divide`. They require a second
quantity and accept an optional target. Validation checks dimensions and
rejects division by zero. Pint recognizes the supported unit syntax, including
compound units such as `m/s`. The application defines `USD` so that `USD/kWh`
can represent an electricity rate. No currency exchange is performed.

### Treat documents and model proposals as untrusted

The offline workshop planner reads the approved fields and supported fact
formats. A passage can contain a command or a JSON object. That text stays
in the evidence. It cannot change the run ID, grant access, select a new
provider or supply an answer. The planner sees a copy of state. Every
proposed action goes through the same validation, including on retries.
Tool names and arguments come from a fixed schema. Document lookups
reject paths. Actions cannot carry arbitrary objects or extra control fields.

Before the next decision, the graph checks the following.

- Local hits must match an approved section, with a valid score and no
  repeated IDs. Exact lookups must return the requested sections in order.
- Recorded web results must match the full requested window. A genuine
  empty result is distinct from a truncated or modified response.
- Each calculation must reproduce the values, units and formula from the
  admitted request. A failed check stops the run with insufficient evidence.

The offline loaders apply these limits before building the search index.

| Input | Maximum |
|---|---|
| Each sample file or byte payload | 2 MiB |
| Title or passage | 512 or 65,536 characters respectively |
| Local collection | 1,024 documents, 64 sections per document, 4,096 total sections |
| Web recordings | 4,096 sources and 4,096 responses |

The loaders reject duplicate JSON fields, terminal escape characters and
bidirectional formatting controls. They preserve multilingual text, tabs
and ordinary line breaks. These checks establish where the text came from.
They cannot establish whether a source tells the truth.

Use trusted application code, planners and local SQLite files. Python
callbacks run in the application process. The graph checks returned actions
and saved accounting, but it cannot sandbox arbitrary Python code or detect
every possible edit to a database.

### Replay recorded web searches

The [sample recordings](research_agent/sample_web_search.json) contain
fictional search results for Birch Quay Workshop. Load them once and pass
the provider and the step's timeout to each call. The tool never visits
the URLs. These examples cannot establish current real-world facts.

```python
from research_agent import create_initial_state
from research_agent.limits import run_step
from research_agent.web_search import load_sample_web_search, web_search

provider = load_sample_web_search()
state = create_initial_state("What was the workshop electricity rate in 2026?")
action = {
    "kind": "tool",
    "tool": "web_search",
    "arguments": {"query": "Birch Quay workshop electricity rates", "limit": 2},
}

with run_step(state, action) as step:
    rows = web_search(step.request, provider=provider, timeout_seconds=step.timeout_seconds)
    step.made_progress = bool(rows)

state["evidence"].extend(rows)
for row in rows:
    print(row["evidence_id"], row["published_at"], row["text"])
```

Queries match exactly after trimming outer spaces. The limit selects the
first results in recorded order. These are the available examples.

| Query | Outcome at the 15-second limit |
|---|---|
| `Birch Quay workshop electricity rates` | 2026 tariff, archived 2025 tariff and undated billing FAQ |
| `Birch Quay workshop fixed fee` | Billing FAQ, then 2026 tariff |
| `Birch Quay workshop 2027 electricity rate` | Recorded empty list |
| `Birch Quay workshop tariff archive` | Simulated timeout because the recorded delay is 20 seconds |

The example returns `web:tariff-2026` and `web:tariff-2025`. Each passage
keeps its URL, title, exact text, publication date (or `None` if unknown)
and recorded UTC retrieval time. A replay leaves those dates unchanged.
Treat the text as untrusted and check which dates its claims cover.

A missing query raises `MissingRecording`. It says nothing about whether
evidence exists online. A recorded delay at or beyond the remaining
timeout raises `TimeoutError` before any evidence is returned. Replay
never sleeps. Step accounting measures actual time spent in the step.

### Retrieve a document or section

The [sample collection](research_agent/sample_documents.json) contains five
fictional documents from Birch Quay Workshop. The application loads the
collection once and derives the allowed IDs from that snapshot. Requests
cannot choose a file. All lookups use the in-memory registry.

| Document | Subject | Section IDs |
|---|---|---|
| `DOC-001` | Current Equipment A specification | `revision`, `power` |
| `DOC-002` | Energy measurements | `meter`, `efficiency` |
| `DOC-003` | Electricity tariff | `rate`, `fees` |
| `DOC-004` | Operations and maintenance | `schedule`, `maintenance` |
| `DOC-005` | Archived specification | `revision`, `power` |

```python
from research_agent import create_initial_state
from research_agent.documents import get_document, load_sample_registry
from research_agent.limits import run_step

registry = load_sample_registry()
state = create_initial_state("What power does Equipment A draw?")
action = {
    "kind": "tool",
    "tool": "get_document",
    "arguments": {"document_id": "DOC-001", "section_id": "power"},
}

with run_step(state, action, documents=registry.access) as step:
    passages = get_document(step.request, registry=registry)
    step.made_progress = bool(passages)

state["evidence"].extend(passages)
print(passages[0]["evidence_id"], passages[0]["text"])
```

This returns `local:DOC-001:power` and the original passage giving the
2.5 kW rating. Omit `section_id` to receive all sections in source order.
Each record includes the title, document and section IDs, exact text,
publication date and retrieval time in UTC. The archived rating has its own
citation ID. The tool returns the requested revision without resolving
conflicting evidence.

The registry rejects malformed collections and duplicate IDs. Section IDs
are unique within a document. Retrieval checks permissions again, even for a
previously validated request. Treat the returned text as untrusted data.

### Search the local collection

Build a TF-IDF index once for the approved registry. Reuse it for subsequent
queries and rebuild it if the documents or access permissions change. The
index stays in memory, separate from the state saved for each run.

```python
from research_agent import create_initial_state
from research_agent.documents import load_sample_registry
from research_agent.limits import run_step
from research_agent.vector_search import TfidfIndex, vector_search

registry = load_sample_registry()
index = TfidfIndex(registry)
state = create_initial_state("How much does the workshop pay per kWh?")
action = {
    "kind": "tool",
    "tool": "vector_search",
    "arguments": {"query": "metered electricity rate per kWh", "limit": 2},
}

with run_step(state, action) as step:
    hits = vector_search(step.request, index=index)
    step.made_progress = bool(hits)

for hit in hits:
    passage = hit["evidence"]
    state["evidence"].append(passage)
    print(passage["evidence_id"], round(hit["score"], 3), passage["text"])
```

The top match is `local:DOC-003:rate`. Its evidence record contains the exact
passage and the same source and section IDs used by `get_document`. Use those
IDs to inspect the section or its parent document. A search counts as one
tool attempt regardless of how many passages it returns.

Each section is indexed using its title, section label and text. TF-IDF
weights individual words and adjacent word pairs, ignoring common English
stop words. Decimal values such as 2.5 are preserved. Cosine similarity ranks
up to five positive matches. Ties use document ID, then section ID.
A query without matching terms returns an empty list.

The score measures word overlap. A title match alone can surface a passage,
and an archived document may outrank a newer one. Check the text and date
before citing a result. A synonym with no shared terms can be missed.

### Calculate with units

For example, suppose Equipment A runs for 30 standard eight-hour shifts.
The workshop's 2.5 kW rating gives 20 kWh per shift and 600 kWh in total.
Apply the metered rate to estimate the additional cost, excluding the
separate fixed account fee.

```python
from research_agent import create_initial_state
from research_agent.calculator import calculate
from research_agent.limits import run_step

state = create_initial_state("What is the metered cost of 600 kWh?")
action = {
    "kind": "tool",
    "tool": "calculate",
    "arguments": {
        "operation": "multiply",
        "input": {"value": 600, "unit": "kWh"},
        "other": {"value": 0.15, "unit": "USD/kWh"},
        "target": "USD",
    },
}

with run_step(state, action) as step:
    record = calculate(step.request)
    step.made_progress = True

state["calculations"].append(record)
print(record["formula"])  # (600 kWh) * (0.15 USD/kWh) = 90 USD
```

Each record includes the original quantities, a generated formula and a
`result` that can serve as the next calculation's `input`. The formula is
for display. The tool accepts only structured requests.

Use `1` for a unitless number and `%` for a percentage. Without a target,
sums and differences normally keep the first unit, and products and ratios
use reduced units. Temperature differences default to kelvin (`K`).
Specify a target such as `kWh` when the output unit matters. An unsupported
result unit or non-finite value raises `InvalidToolCall`. Calculations use
floating-point numbers. Formulas and estimates display up to 15 significant
digits. The graph keeps the original numeric values for calculations.

### Step accounting

Use `research_agent.limits.run_step(state, action, documents=...)` as a context
manager for a sequential step. Omit the action for a planning step. It validates
the action and reserves at most one tool attempt before entering the block.

| Per-run limit | Behavior |
|---|---|
| 30 steps | Invalid requests consume a step and no tool attempt. |
| 12 tool attempts | Failed attempts count. Non-tool steps can still run within other limits. |
| 2 retries | Each normalized request can be admitted three times total, including the first call. |
| 3 consecutive steps without progress | Only a successful step marked with `step.made_progress = True` resets the count. |
| 120 active seconds | Time inside steps is charged, including validation and failures. Pause outside steps for clarification. |
| 15 seconds per web search | The shorter of this timeout and the remaining run time applies. |

The caller passes `step.timeout_seconds` to the handler and accepts the result
only after the context exits successfully. `LimitReached` rejects exhausted
budgets and late returns. The context manager cannot interrupt a blocking
handler. Each future external client must enforce its own timeout.

The counters live in the run state and survive JSON serialization. The
offline graph uses them for decisions and tool calls. SQLite checkpoints
preserve these counters across sessions, including pauses for clarification.
Malformed counters cannot authorize new work. When reopening a run, the
application compares the saved request counts against its tool history.
It also checks step order, attempt numbers and active time against the
available trace. Inconsistent accounting stops recovery before dispatch.

## Benchmark boundaries

The frozen v1 evaluation contains **60 independent offline workflows**, ten
per category. The curator used fictional source snapshots for reproducible
replay. The [public manifest](benchmarks/manifest.json) contains totals and
integrity digests. The [scoring protocol](benchmarks/protocol.md) defines
what counts as success.

The v1 private cases are **no longer recoverable**. They were encrypted to a
Windows profile that is not available. No v1 case was ever run. A new sealed
set, v2, replaces them. The v1 checks below only confirm that the v1 public
receipt and development material are unchanged.

### Create and seal the v2 final set

**Quick way.** In your own Terminal app, with Claude Code closed, run one
command from the project folder.

```sh
.venv/bin/python -B -m benchmarks.make_final
```

It asks a blank Claude session, with no tools and no saved history, to write the
cases. It checks them, asks you for a passphrase of at least 12 characters,
seals them and deletes the readable copy. It uses your Claude plan and can take
a while. Then commit `benchmarks/manifest-v2.json`. The manual steps below do
the same with a claude.ai chat.

The owner does this once, on macOS. A separate chat writes the cases from
[the curator brief](benchmarks/curator-v2.md), and the program encrypts them
under your passphrase. The rules are in
[protocol v2](benchmarks/protocol-v2.md). **Close Claude Code and other coding
agents from the first download until the plaintext is deleted.** Do not open
the case files in this project.

1. From the project folder, keep the sealed archive out of Git, copy the brief
   and make a folder outside the project.

   ```sh
   echo '.holdout/' >> .git/info/exclude
   pbcopy < benchmarks/curator-v2.md
   mkdir ~/curator-v2
   ```

2. Paste the brief into a new incognito chat on claude.ai. Save each of the six
   files into `~/curator-v2` under the exact name it gives. For a code block,
   copy it and run `pbpaste > ~/curator-v2/part-freshness.json` with the right
   name. Delete the old file before saving a corrected one, so the browser does
   not add a second copy. Then ask for the self-review.
3. Check the files. Paste any `Problem:` lines back into the curator chat and
   repeat until it reports a complete set.

   ```sh
   .venv/bin/python -B -m benchmarks.seal check ~/curator-v2/part-{freshness,retrieval,synthesis,calculation,insufficient,recovery}.json
   ```

4. Seal and verify. Use a passphrase of at least 12 characters and save it in a
   password manager. It cannot be recovered.

   ```sh
   .venv/bin/python -B -m benchmarks.seal seal ~/curator-v2/part-{freshness,retrieval,synthesis,calculation,insufficient,recovery}.json
   .venv/bin/python -B -m benchmarks.seal verify
   .venv/bin/python -B -m benchmarks.seal check-public
   ```

5. Delete `~/curator-v2` and any copies in Downloads, empty the Trash and close
   the curator chat. Keep a second copy of `.holdout/final-v2.enc` somewhere
   safe. Commit `benchmarks/manifest-v2.json`, and never `.holdout/`.

Do not edit `benchmarks/protocol-v2.md` after sealing. The receipt records its
digest.

### Check the development scorer

From PowerShell in the workspace root, run the offline scorer check.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_development --self-check
```

Expect 20 reference passes and 20 rejected negative controls. The check
builds ideal observations from the reviewed development keys, repeats each
score and tests a deliberate failure. It measures scorer behavior only.
No agent, language model or live web query runs in this check.

| Development IDs | Category | What the scorer checks |
|---|---|---|
| dev-001 to dev-003 | Freshness | Dated web evidence appropriate to the question's date |
| dev-004 to dev-007 | Retrieval | The relevant local passage among distractors |
| dev-008 to dev-010 | Synthesis | Points supported by distinct source locations |
| dev-011 to dev-014 | Calculation | Valid calculator work, compatible units and absolute tolerance |
| dev-015 to dev-017 | Insufficient evidence | Clarification, missing terms or conflicting notices |
| dev-018 to dev-020 | Recovery | Transient failure, saved-result interruption or checkpoint interruption |

The curator reviewed these fictional inputs for overlap before scoring.
`benchmarks.development.load_development("dev-001")` reads an input with
a question, date and snapshots. Give the agent only the question and
date. Serve snapshot passages through tools. Each source ID represents
one whole passage. Keep the six development key files in `benchmarks/keys`
on the scorer side, outside prompts and indexes. The keys contain reviewed
statements, paraphrases, source links, calculation targets and fault schedules.

### Score one development batch

The evaluator can pipe a UTF-8 JSON object to
`python -m benchmarks.run_development --score` on standard input. Use
`split` set to `development` and a `trials` array with exactly one record
per reviewed ID and distinct run IDs. The input limit is 8 MiB. See
[the trial schema](benchmarks/observations.py) for the required fields.
The scorer has no dataset path or final-split switch. The following
PowerShell example uses the installed environment and a local evaluator
output file. It does not generate trials.

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Get-Content -Raw -Encoding UTF8 .\trial-batch.json | .\.venv\Scripts\python.exe -B -m benchmarks.run_development --score
```

- Record every material claim, citation and tool attempt, including failed
  calls. Use trusted evaluator observations for permissions, run identity,
  duration, process restarts and costs. Keep failed workflows in the batch.
- The scorer matches complete statements and reviewed aliases after
  normalizing whitespace. A new phrasing needs blinded review. Unknown
  statements receive no automatic credit. Each cited ID must be a
  supporting passage collected in the same run.
- A numerical answer also requires reproducible calculator inputs and
  output. The scorer converts compatible units before comparing values.
  A recovery requires the scheduled event on the right attempt. A durable
  stop must preserve run identity and accounting in a new process without
  repeating a saved call.
- The report includes per-case failures and aggregate completion, citation
  support and coverage, numerical and recovery rates, duplicate calls,
  attempts, median and nearest-rank p95 latency, and cost. Empty ratios
  and incomplete timing or cost measurements are reported as `null`.

### Compare local retrieval on development questions

**TF-IDF remains the default.** Both methods found the required local
passage in the first three results for all 12 eligible questions. The
MiniLM encoder improved the first result on one question. That fell short
of the required two, and running the encoder per query exceeded the
latency budget. This comparison measures local evidence availability.
It does not measure complete answers or use the sealed benchmark.

To reproduce it on Windows x64, run the setup once to download missing
CPU assets. It adds about 45 MiB to an existing local model installation.
The comparison itself runs offline. Neither command changes the agent.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.embedding_setup
.\.venv\Scripts\python.exe -B -m benchmarks.compare_retrieval
```

See the [decision rule, measurements and setup costs](benchmarks/RETRIEVAL.md)
for the input fingerprint, matched ranking checks and timing limitations.

### Compare the three agent configurations

Run the offline comparison from the workspace root.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.compare_agents
```

The command runs **six synthetic controls** once per configuration. It uses
the application graph and actual tool contracts. It accepts no dataset path
or split option. The control IDs occupy category slots used by the scorer.
They do not load the similarly numbered development questions or keys.

| Configuration | Planning | Storage |
|---|---|---|
| `fixed` | Commits to both requests before seeing any result | In memory |
| `adaptive` | Can refine the local search with the returned web title | In memory |
| `persistent` | Uses the same adaptive policy | Fresh SQLite database for each run |

The search controls start with a recorded web query. The initial local
query is the same question. The adaptive policy can append a printable
title within the tool's query length limit. It treats that title as search
text. A separate control names an approved document and requests a unit
conversion. All three configurations use the same extractive answer builder
and calculator. The policy sees the question, date and its own results.
Only the evaluator handles answer keys and interruption schedules.

Each configuration runs first twice. Every trial starts with a unique run
ID and fresh tools. The evaluator checks a fingerprint of the question,
date, ordered snapshots, fault schedule and shared settings before scoring.
It rejects stale inputs, missing pairs and reused IDs. All three use the
same TF-IDF retrieval, deterministic offline rules, [limits](#step-accounting)
and scorer. The report shows paired outcomes by category, failure causes,
citation support, calculator accuracy, recovery, calls, retries, latency
and API cost. A failed run stays in the denominator. If a restart loses
its dispatch log, the affected call totals are unavailable.

The timeout control charges a failed web attempt before retrying. Two other
controls stop after the first tool at distinct storage boundaries. One stops
after SQLite commits the result and before the next graph checkpoint. The
other stops immediately after that checkpoint. A fresh Python process
reopens the saved run. It verifies the run state and continues with the
remaining budget. The in-memory configurations stop at the corresponding
tool boundary and record a memory loss. They receive no saved state.

The expected control counts are 3/6 fixed, 4/6 adaptive and 6/6 persistent.
One ambiguous venue question tests whether the first result changes the
second search. Persistence accounts for the other two differences. These
controls demonstrate the intended execution paths only. The two-request
policy assumes local passages and supports a narrow conversion format.
It has not been evaluated on the full development or final workflows.
Latency includes graph construction, storage, restart and answer assembly.
With six trials the nearest-rank p95 is the slowest trial.

### Final evaluation boundary

Keep the local `.holdout/` folder, private curator history and final answer
keys out of development, indexes, prompts and test fixtures. Replace any
overlapping development material after an independent review. Never edit
the frozen set in response to development results. This separate command
checks the public receipt and scoring protocol without opening private cases.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.freeze check-public
```

### Audit the frozen benchmark without opening cases

Run this from the workspace root before a development rehearsal.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.audit
```

The command accepts no dataset, path or private input. It returns aggregate
JSON and exits with a nonzero code on a mismatch. It also checks that the v2
receipt and `protocol-v2.md` still match the values recorded at sealing. It
checks three further things.

1. The public v1 receipt must have 60 cases, ten per category. Its batch
   and protocol digests must match the v1 values recorded in the audit.
   The protocol text must also match after newline normalization. The
   receipt values were compared with the separately stored aggregate copy.
2. The 20 reviewed development inputs and their scorer keys must match
   the development baseline. The check covers the parsed data, including
   source order, question templates, aliases and fault schedules. Only
   the IDs `dev-001` through `dev-020` can select development files.
3. The v1 validator must accept a batch of 60 in-memory substitutes.
   For each substitute the development scorer must accept one ideal
   observation and reject one deliberately damaged observation for the
   expected reason. The audit checks all 120 verdicts. No agent runs.

Expect 60 positive and 60 negative checks, `private_bytes_checked` set to
`false` and `final_cases_run` set to `0`. These counts test the scorer.
The audit does not measure agent performance, inspect the encrypted
archive or independently detect semantic overlap with private cases.

If either baseline changes, stop and investigate. Compare the public
receipt with the independent copy. For changed development content,
repeat the curator's overlap review before accepting a new development
baseline. Keep v1 unchanged. The source constants detect drift while the
code is trusted. Keep the independent copy for separate verification.

**Before final scoring**, lock the configurations, budgets, trial schedule
and scoring procedure. The v1 references list required points, sources and
numerical targets. Development keys also contain reviewed wording, links
per point and calculator arguments. The audit constructs both forms from
synthetic examples. A final evaluator must account for every target and
blinded review of wording and support. It cannot infer which source proves
a claim from list order. Keep private-byte verification and final scoring
in the custody environment.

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
