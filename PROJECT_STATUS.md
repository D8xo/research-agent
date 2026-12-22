# Stateful AI Research Agent

## Current checkpoint

- **Task 01** implemented and tested on 2026-12-22. Owner review is pending.
- **Authorization** covers Task 01 only. The owner confirmed the workspace was ready and approved the overall architecture and roadmap.
- **Stopping point** is the tested Python state foundation. No later task has started.
- **Next proposed task** is 02, Python environment and dependencies. Wait for explicit authorization by number. Owner acceptance of Task 01 is unconfirmed.
- **Blockers** none for Task 01.

## Task 01 record

The goal is to represent a new research run in plain Python before introducing the graph or external dependencies.

| File | Work |
|---|---|
| `research_agent/__init__.py` | Created the public imports for `ResearchState` and `create_initial_state`. |
| `research_agent/state.py` | Defined the state, actions, evidence, quantities, calculations, attempts and errors. Added a new-run factory. |
| `tests/test_state.py` | Added five standard-library tests. |
| `pyproject.toml` | Added package metadata and a Python 3.12 minimum. |
| `README.md` | Preserved the existing introduction and appended current scope, local checks and a usage example. |
| `PROJECT_STATUS.md` | Created this task record and updated the roadmap. |

Each fresh run gets a UUID string and its own collections. A repeated question starts a distinct run. A run starts at step zero in `running` status with no action or answer. The typed dictionaries describe data shapes. They do not validate untrusted inputs at runtime.

### Verification

Run from the workspace root in PowerShell.

```powershell
python.exe -E -S -B --version
python.exe -E -S -B -m unittest discover -s tests -v
```

- Python 3.12.10. All five tests passed. They cover initial values, distinct IDs, independent collections and JSON round trips for fresh and populated state.
- Confirmed the package imported from this workspace. Resolved state type hints matched the initialized fields. Parsed project metadata with `tomllib` and checked the project name and Python minimum.
- Confirmed that the existing README content was preserved byte for byte.
- No dependencies installed or external services used. The tests establish in-memory isolation and JSON serialization only. Graph execution, durable storage, recovery, model compatibility and research quality remain untested.

## Roadmap

Only Task 01 has been implemented. Each remaining row requires its own authorization. Lettered tasks preserve the original numbering. The verification column describes future work except for Task 01.

| Task | Goal and scope | Depends on | Acceptance and verification |
|---|---|---|---|
| 01 | Python package and typed run state | None | Import locally and pass initialization, isolation and serialization tests. |
| 02 | Set up the Python environment and dependencies | 01 | Verify interpreter, compatible imports and test discovery. |
| 02A | Protect the final benchmark before research development | 02 | Independently freeze 60 cases, scoring rules and evidence. Verify the development runner cannot access them. |
| 03 | Validate tool requests and execution limits | 02A | Test valid requests, invalid arguments, unknown tools and exhausted budgets. |
| 04 | Build a sample collection and retrieve by ID | 03 | Test approved documents, sections and rejected IDs. |
| 05 | Index local passages with TF-IDF and cosine similarity | 04 | Check rankings, source metadata and empty results. |
| 06 | Calculate with units | 03 | Check conversions, arithmetic, invalid values and incompatible units. |
| 07 | Replay recorded web search responses | 03 | Verify source dates, empty results and simulated timeouts offline. |
| 08 | Route a deterministic offline graph | 04-07 | Exercise all four tool paths, clarification and termination. |
| 08A | Check one approved LLM against the graph | 08 | Verify a real structured decision and tool result round trip, invalid output rejection and unchanged offline tests. |
| 09 | Collect evidence and verify citations | 08 | Reject fabricated references, unsupported claims and incorrect calculations. |
| 10 | Handle uncertainty, retries and stopping | 09 | Check ambiguity, conflicts, missing evidence and bounded failures. |
| 11 | Save isolated runs in SQLite | 10 | Reload two runs in a fresh process and verify separation. |
| 12 | Recover interrupted tool work | 11 | Interrupt around result and checkpoint writes, then verify saved calls are reused. |
| 13 | Trace steps and redact sensitive data | 12 | Check trace completeness, ordering, timings and redaction. |
| 14 | Demonstrate the offline CLI | 13 | Run, interrupt, resume and inspect traces in PowerShell. |
| 15 | Harden tool and document handling | 14 | Test malicious documents, disallowed actions and budget bypass attempts. |
| 16 | Build scoring and 20 development workflows | 15 | Check reference passes, failures, repeatability and split isolation. |
| 16A | Compare TF-IDF with semantic embeddings | 16 | Measure paired retrieval quality and overhead on development cases. Document the choice before final evaluation. |
| 17 | Compare fixed-plan, adaptive and persistent adaptive agents | 16 | Verify identical data, budgets, model settings, tool access and scoring. |
| 18 | Audit the sealed split and evaluation protocol | 17, 02A | Verify the frozen manifest and separation without exposing final cases. Test the evaluator on substitutes. |
| 19 | Rehearse the offline benchmark on development data only | 18 | Reconcile all three configurations and report development results separately. |
| 20 | Integrate the approved LLM fully | 19, 08A | Check real decisions, error handling and offline parity on development cases. |
| 21 | Add an approved live search provider | 20 | Check attribution, freshness and failure handling under authorized conditions. |
| 22 | Run the locked final evaluation | 21, 16A | Run the predeclared comparisons across all 60 cases and reconcile every outcome. |
| 23 | Document and review the finished system | 22 | Repeat the setup walkthrough and regression checks. |

## Evaluation safeguards and decisions

### 02A, 18, 19 and 22. Keep final cases independent

Before observing research workflow results, have the owner or an independent curator seal the final questions, source snapshots, reference answers, tolerances, rubrics and interruption schedules. Use ten cases each for freshness, local retrieval, synthesis, calculations, insufficient or conflicting evidence, and failure recovery. Keep a versioned manifest with counts and integrity checks. No final data has been created during Task 01.

Separate development and final cases by source family and question template. Check exact and near duplicates across splits without exposing final examples. Resolve overlap by changing development material. Keep final inputs and labels out of development indexes, prompts, fixtures, logs and test discovery. Only the scorer may see reference answers. Do not change the final set or rubric in response to development results.

Task 19 uses the 20 development cases only. Before Task 22, lock the configurations, prompts, retrieval choice, budgets, trial counts and scoring. Run the final comparisons under matched conditions with fresh run IDs and the same frozen source responses. Report live freshness checks separately. Keep all failures and timeouts. Once results have informed a change, use a new independent set for any subsequent claim of held-out performance.

Score each workflow against the frozen answer, evidence, citation, calculation, safety, budget and recovery requirements that apply. Correct abstention or clarification can pass. Report completion, failure causes, citation support and coverage, calculation accuracy, recovery, duplicate calls, tool counts, median and p95 latency, and measured cost. Proposed targets remain 85% workflow success, 95% citation support and coverage, 100% deterministic calculation and controlled recovery checks, and zero prohibited executions, cross-run leaks or repeated saved calls in controlled recovery.

### 08A. Check model compatibility early

Use synthetic development inputs and an explicitly approved model and cost limit. Pass one tool decision through the same validation and routing path as the offline adapter, return a recorded tool result and check the next decision. Test malformed output separately. Record incompatibilities before Task 20. Keep the deterministic path as the default and verify it runs without credentials. A simulated response alone cannot establish model compatibility.

### 16A. Decide whether semantic retrieval earns its cost

Keep TF-IDF as the initial implementation. Before comparison, define the minimum useful quality gain and acceptable resource costs. Hold the development corpus, chunks, queries, relevance labels and result count fixed. Compare recall at k, answer support, latency, indexing time, memory, disk, model requirements and cost. Record whether the measured gain justifies the operational work. Retain TF-IDF if the evidence is inconclusive.
