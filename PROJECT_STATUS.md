# Stateful AI Research Agent

## Current checkpoint

- **Task 18** implemented and verified on 2026-12-23. Owner review is pending.
- **Progress** is 21 of 26 tasks implemented, with 5 remaining. The count includes 02A, 08A and 16A.
- **Stopping point** is the public v1 integrity check, development separation review and substitute-only evaluator tests. No sealed case was opened or scored.
- **Next proposed task** is 19, rehearsing all three configurations on the 20 development workflows only. Wait for the owner's "next" before starting it.
- **Blockers** none for Task 18. The narrow policy from Task 17 still needs to be assessed against the broader development formats. The private final evaluation is a separate gate.

## Task 18 record

| File | Work |
|---|---|
| `benchmarks/audit.py`, `benchmarks/audit_controls.py` | Added an aggregate-only v1 check with pinned receipt digests and a separate development fingerprint. Validated 60 synthetic examples against the v1 schema and scored positive and negative observations for each. |
| `benchmarks/freeze.py` | Bounded public file reads and rejected links, shared files and file replacement before reading. Preserved the generic public verifier, v1 schema and newline handling. |
| `benchmarks/development.py`, `benchmarks/rubric.py` | Restricted both loaders to the same 20 reviewed IDs and shared file checks. |
| `benchmarks/scoring.py` | Rejected impossible recovery counters, including negative saved time near zero, while allowing finite summation roundoff. |
| `tests/test_audit.py`, `tests/test_audit_controls.py`, `tests/test_receipt.py` | Exercised receipt and protocol substitution, changed development inputs and labels, wrong failure reasons, permissions, budgets and repeated saved calls. |
| `tests/test_audit_isolation.py`, `tests/test_audit_recovery.py`, `tests/test_development_isolation.py` | Checked scorer-only markers against planner, tool, report and restart payloads. Tested recovery timing and rejection of unapproved IDs before file access. |
| `README.md`, `PROJECT_STATUS.md` | Documented audit commands, evidence, limits and the stopping point. |

### Verification

From the workspace root in PowerShell, run the following checks.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.freeze check-public
.\.venv\Scripts\python.exe -B -m benchmarks.audit
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_audit.py tests/test_audit_controls.py tests/test_audit_isolation.py tests/test_audit_recovery.py tests/test_development_isolation.py tests/test_receipt.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The public receipt matched the separate aggregate copy from custody. The v1 counts were ten per category, 60 total. The normalized protocol digest matched the receipt. Neither the receipt nor the protocol was changed.
- The audit read exactly 28 benchmark data files, comprising the public receipt, protocol, 20 reviewed development inputs and six key files. All 26 development files matched the prior workspace snapshot. A new fingerprint covers the parsed inputs and scoring keys. Any change requires a new review.
- The original scorer accepted 60 ideal substitute observations and rejected 60 damaged ones for the intended reasons. The latter included 20 citation failures and ten each for omitted points, missing calculations, wrong dispositions and missed interruptions. All 120 verdicts remained in the denominator.
- All 184 focused checks across two runs passed, including 68 new checks. All 922 full-suite tests passed. The test guard recorded no attempted access to the protected directory, real public manifest, network or local model assets.

### Audit limits

The separate copy checked here was the aggregate receipt only. Private archive recovery and a new comparison against private content were outside this audit. The Task 16 curator review remains the evidence for cross-split overlap. These checks detect drift from the reviewed baselines, assuming trusted code. They cannot certify the absence of semantic overlap.

The synthetic examples carry explicit point-to-source mappings and calculation arguments for the development scorer. The v1 format lists required points, sources and potentially multiple numerical targets separately. Before Task 22, preserve all targets and arrange blinded review of support and equivalent wording. Keep configuration locking, private-byte verification and actual final scoring separate from this audit. No development rehearsal, model inference or live search ran for this task.

## Task 17 record

| File | Work |
|---|---|
| `benchmarks/compare_agents.py`, `benchmarks/paired.py` | Executed one matched trial per configuration and control. Recomputed conditions, checked unique identities, retained failures and paired results by category using the existing scorer. |
| `benchmarks/comparison_controls.py`, `benchmarks/comparison_inputs.py` | Created six in-memory synthetic controls, fresh local and recorded web resources and a fingerprint for inputs, fault schedules and shared settings. |
| `benchmarks/comparison_policy.py`, `benchmarks/comparison_graph.py` | Precommitted the fixed requests, refined the adaptive local query using the recorded web title and observed real graph dispatches including failed attempts. |
| `benchmarks/comparison_saver.py`, `benchmarks/comparison_restart.py` | Checked both SQLite boundaries and reopened each interrupted run in a separate Python process. Verified saved state, identity, counters and tool history. |
| `tests/test_comparison_inputs.py`, `tests/test_comparison_policy.py`, `tests/test_comparison_runner.py`, `tests/test_comparison_saver.py`, `tests/test_paired.py` | Exercised plan differences, scoring, retries, failure retention, stale conditions, missing observations, fresh processes and both interruption boundaries. |
| `README.md`, `PROJECT_STATUS.md` | Documented the control results, timing boundaries, limitations and review checkpoint. |

### Synthetic comparison

The evaluator used the same ordered snapshots, questions, dates, TF-IDF search, four tool contracts, step and time limits, deterministic model settings, interruption schedule and scoring for all configurations. It rotated which configuration ran first. The planner never received keys or fault schedules. The persistent configuration uses the adaptive policy unchanged.

| Configuration | Passed | Supported citations | Recovery | Attempts | Median latency | p95 latency |
|---|---:|---:|---:|---:|---:|---:|
| Fixed plan | 3/6 | 7/8 | 1/3 | 11 | 37.74 ms | 564.42 ms |
| Adaptive | 4/6 | 8/8 | 1/3 | 11 | 27.84 ms | 443.88 ms |
| Persistent adaptive | 6/6 | 12/12 | 3/3 | 13 | 454.05 ms | 24,091.73 ms |

One deliberately ambiguous venue lookup separated the fixed and adaptive policies. The fixed local query found the old venue. The web title directed both adaptive queries to the current instructions. All three converted the measurement correctly, retried the scheduled timeout once and made zero duplicate calls. API charges were $0.

Both in-memory configurations lost their state at two scheduled stops. Only SQLite could preserve completed work. The persistent trials resumed from the saved result and from the checkpoint with the original run ID, one completed attempt, step 2 and unchanged active seconds. Each fresh process ran only the remaining local search. A missing worker report makes dispatch totals unavailable and leaves the failure in the denominator.

These figures are from one measured synthetic comparison. Six trials make the p95 the maximum. Wall time includes resource and graph construction, SQLite setup and cleanup, interpreter startup for restarts and answer assembly. Scoring is excluded. The latency difference includes the extra work needed to finish interrupted runs. The controls require local data and exercise two planned calls, including a specific document and unit conversion format. They do not estimate general research accuracy.

### Verification

From the workspace root in PowerShell, run the following offline checks.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.compare_agents
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_comparison_inputs.py tests/test_comparison_policy.py tests/test_comparison_runner.py tests/test_comparison_saver.py tests/test_paired.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The 56 focused checks passed. All 854 full-suite tests passed. The test guard reported zero attempted access to the network, protected benchmark or real model assets.
- The standalone comparison and automated integration checks agreed on all three completion counts, all tool attempt totals and zero duplicate calls. All 18 trials used distinct run IDs. Both interruption checks used distinct process IDs across each restart.
- The comparison accepted no dataset selection. No actual development workflows, sealed inputs, final keys, manifest, live tools or model weights were needed for this comparison. The standard agent, scoring protocol and default retriever are unchanged.

## Task 16A record

| File | Work |
|---|---|
| `benchmarks/RETRIEVAL.md` | Defined thresholds before ranking and recorded the paired development results, input fingerprint and measurement limits. |
| `research_agent/model_setup.py`, `benchmarks/embedding_setup.py` | Shared the pinned Windows CPU runtime and added opt-in, checksum-verified MiniLM setup independent of Qwen weights. |
| `benchmarks/minilm.py`, `benchmarks/retrievers.py` | Ran the local embedding executable with offline, timeout and validation controls. Matched production search text, positive cosine scoring, evidence construction, ordering and result limits. |
| `benchmarks/retrieval_cases.py`, `benchmarks/retrieval_metrics.py`, `benchmarks/compare_retrieval.py` | Built date-filtered local snapshots, separated labels from retrieval, checked stable rankings and reported quality, resource use and the decision in JSON. |
| `tests/test_embedding_setup.py`, `tests/test_minilm.py`, `tests/test_retrievers.py`, `tests/test_retrieval_cases.py`, `tests/test_retrieval_metrics.py`, `tests/test_compare_retrieval.py` | Added 83 offline checks covering assets, subprocess safety, paired inputs, scoring, resource limits, unstable results and unsupported dataset options. |
| `README.md`, `PROJECT_STATUS.md` | Recorded reproduction commands, results, limitations and review checkpoint. |

**Decision** is to keep TF-IDF. The 12 eligible questions used the same 4 to 20 date-eligible passages per pair. At rank 1, TF-IDF supported 10/12 and MiniLM 11/12. A gain of one question or 8.3 percentage points fell below the required two questions and ten points. Both supported 12/12 at rank 3. These figures cover required local evidence only. Five questions need web evidence as well.

The final timed run measured p95 query latency of 8.18 ms for TF-IDF and 2,754.46 ms for MiniLM including process startup. The latter exceeded the 500 ms limit. The numeric indexes peaked at 14,432 and 30,720 bytes. MiniLM's largest encoder process working set was 74,399,744 bytes. The pinned model, license and embedding executable added 47,195,005 bytes under `.venv\local-llm`. Setup fetched only model assets from the Ollama registry and its storage service and reused the local CPU archive. Neither retriever incurred API charges.

### Verification

Run from the workspace root in PowerShell. The local assets are already installed. See [the comparison record](benchmarks/RETRIEVAL.md) for setup on another machine, timing variation and the complete resource table.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.compare_retrieval
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_model_setup.py tests/test_embedding_setup.py tests/test_minilm.py tests/test_retrievers.py tests/test_retrieval_cases.py tests/test_retrieval_metrics.py tests/test_compare_retrieval.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- All 91 focused tests and 798 full-suite tests passed. The test guard saw no attempts to access the network, real model assets or protected evaluation files.
- The real offline CPU comparison ran twice. After matching evidence creation in both timers, every ranked ID, the input fingerprint and the decision matched the first run. An independent check reconstructed date eligibility and required ranks from the development snapshots and keys.
- Repeating setup with networking blocked verified the installed files without downloads. Standard agent behavior and configuration remain unchanged.
- No final inputs, sealed keys, manifest, live search, language generation, resident encoder or end-to-end workflow comparison were used.

## Task 16 record

| File | Work |
|---|---|
| `benchmarks/development/dev-001.json` through `dev-020.json` | Added 20 fictional, dated workflows. Agent inputs exclude answer keys and fault schedules. |
| `benchmarks/keys/` | Added separate development rubrics in `freshness.json`, `retrieval.json`, `synthesis.json`, `calculation.json`, `insufficient.json` and `recovery.json`. |
| `benchmarks/observations.py`, `benchmarks/rubric.py` | Defined evaluator observations, fixed input IDs and strict key loading with source, date, calculation and category checks. |
| `benchmarks/reference.py`, `benchmarks/scoring.py` | Built synthetic reference responses and checked dispositions, claims, collected sources, numerical work, permissions, budgets and fault recovery. |
| `benchmarks/metrics.py`, `benchmarks/run_development.py` | Added deterministic self-checks and a development-only JSON batch scorer with failure counts and aggregate metrics. |
| `tests/test_metrics.py`, `tests/test_rubric.py`, `tests/test_scoring.py`, `tests/test_scoring_recovery.py`, `tests/test_development_runner.py` | Added 108 checks for the development scorer, including malformed inputs, known failures, repeatability, restricted file access and label separation. |
| `README.md`, `PROJECT_STATUS.md` | Documented scorer usage, interpretation, limits, verification and review checkpoint. |

The development set has three freshness, four retrieval, three synthesis, four calculation, three insufficient-evidence and three recovery workflows. The original independent curator checked proposals against retained private context without opening the sealed files. Six development IDs were flagged initially. All six were replaced, one was revised again and the final review reported no conflicts. No final inputs, keys, protocol or manifest were changed.

The scorer accepts reviewed statements and explicit paraphrases. It normalizes whitespace and preserves case, including unit symbols. Other phrasings need blinded review. Each source ID identifies a complete snapshot passage. The evaluator must supply all claims and truthful observations about actual calls, safety, process restarts and costs. Missing measurements and empty ratios remain unavailable. The scorer checks supplied observations and cannot establish that an unobserved action took place.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.run_development --self-check
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_rubric.py tests/test_metrics.py tests/test_scoring.py tests/test_scoring_recovery.py tests/test_development_runner.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- All 108 focused tests and 715 full-suite tests passed. The guard recorded zero attempted access to the network, protected benchmark or local model assets.
- Two separate PowerShell self-checks produced identical reports. All 20 synthetic reference responses passed and all 20 deliberately broken controls failed. These are scorer checks only.
- A separate synthetic JSON batch with one unresolved execution error retained all 20 workflows and reported 19 passes and one execution failure. Missing latency and cost remained unavailable. Reversing input order did not change the report.
- Integration checks allowed reads of exactly the 20 reviewed inputs and six development key files for both scoring paths. Invalid splits, missing workflows, reused run IDs and arbitrary path options were rejected. Reports omitted answer text and key material.
- No configuration comparison, full agent evaluation, real model, live search, installation or protected-data evaluation was run. Task 16A has not started.

## Task 15 record

| File | Work |
|---|---|
| `research_agent/_samples.py`, `research_agent/documents.py`, `research_agent/web_search.py` | Bounded input bytes, text and collection sizes. Rejected unsafe control characters while keeping ordinary passage text intact. |
| `research_agent/contracts.py` | Checked action structure before conversions or control decisions. Revalidated typed requests and current document permissions. |
| `research_agent/graph.py`, `research_agent/citations.py` | Checked tool routes, local sources, recorded result windows and arithmetic before publishing any result to the next decision. |
| `research_agent/limits.py`, `research_agent/persistence.py` | Checked budget counters before admission and reconciled saved attempts, step order and elapsed time before continuation. |
| `tests/test_action_guards.py`, `tests/test_budget_guards.py`, `tests/test_resume_guards.py` | Tested disallowed requests, invalid counters, edited history, lost charges and restored runs. |
| `tests/test_sample_guards.py`, `tests/test_untrusted_evidence.py`, `tests/test_tool_results.py` | Tested sample bounds, embedded instructions, attempted state changes, forged passages and altered calculations. |
| `tests/test_citations.py`, `tests/test_graph.py` | Covered invalid saved answers, earlier rejection of changed arithmetic and the distinction between a genuine missing rate and an altered response. |
| `README.md`, `PROJECT_STATUS.md` | Documented the checks, offline input limits, test results and stopping point. |

The application controls the four tools and approved sources. An instruction in a passage is evidence text. A copied proposal must still satisfy the tool contract. The graph compares the entire recorded web response and requested document sections with the approved data. Calculations are checked before reuse and again during final verification. Invalid output stops the run without passing the disputed result to another planner turn.

SQLite recovery rejects inconsistent counters before dispatch. Legacy runs can lack earlier trace events. Only the recorded part of the trace can be checked. Python callbacks and the database file must still be trusted. These checks do not sandbox arbitrary code, guarantee that a source is accurate or prevent every coordinated change to local data.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_action_guards.py tests/test_budget_guards.py tests/test_resume_guards.py tests/test_sample_guards.py tests/test_tool_results.py tests/test_untrusted_evidence.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- All 82 tests in the six new modules and all 607 tests in the full offline suite passed. Two more saved-answer checks were added to the existing citation tests. The guard recorded zero attempts to access the network, protected benchmark or real model assets.
- Tests rejected unknown tools, hidden fields, invalid paths, forged permissions and altered results. An altered final cost now stops at step 10 before the last decision. A false energy result never became an input to the cost calculation.
- An independent SQLite check used three synthetic passages with embedded instructions. After a pause and resume, the eight-hour workshop run returned a verified 3 USD with 11 steps and five tool calls. The marker appeared only in the evidence.
- A second synthetic thread in the same file stored the correct number of attempts against the wrong request. Reopening rejected that thread before another dispatch. The first run was unchanged. SQLite integrity passed and the temporary database was removed.
- No installation, live search, model inference or held-out evaluation was performed. Task 16 has not started.

## Task 14 record

| File | Work |
|---|---|
| `research_agent/__main__.py`, `research_agent/cli.py` | Added `python -m research_agent` commands for `run`, `resume`, `clarify` and `trace`, with text and JSON output. |
| `research_agent/graph.py`, `research_agent/persistence.py` | Added native LangGraph pauses after saved tool attempts. Existing-run commands require a database owned by the application. |
| `tests/test_cli.py`, `tests/test_cli_errors.py` | Checked dispatch counts, citations, output formats, clarification, isolation, error handling and interrupted launches. |
| `tests/test_pause.py` | Exercised all five workshop pause points, repeated thresholds, plan validation, retries and early stops. |
| `README.md`, `PROJECT_STATUS.md` | Added PowerShell usage, storage and recovery guidance, results and the review checkpoint. |

Text mode prints the saved ID before the first decision. JSON mode keeps stdout available for a single result and reports the saved ID on stderr if execution is interrupted. The CLI defaults to `research-runs.sqlite3`. Keep the database private. Trace output contains only the run ID, status and redacted events.

`run --pause-after N` uses a total of 1 to 12 tool attempts, including retries. It can finish or wait sooner. A deliberate pause leaves the run in `running` status. Reopen the same database and resume the same ID. Work interrupted before its result was saved can run again.

### Verification

Run from the workspace root in PowerShell. The [CLI walkthrough](README.md#run-the-offline-cli-in-powershell) demonstrates a pause after three attempts.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_cli.py tests/test_cli_errors.py tests/test_pause.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- All 22 focused tests and all 523 tests in the full offline suite passed. The test guard recorded no attempted access to the network, protected benchmark or real model files.
- Separate Python processes ran the PowerShell example against a temporary database. The eight-hour run paused after six steps and three attempts. Resume completed the two calculations for 3 USD. Trace showed 11 steps and five tool attempts in total.
- Injected a Python keyboard interrupt during document retrieval on a four-hour run. The CLI reported the saved ID and exit code 130. A separate process saw three saved steps and resumed to 1.5 USD with five stored tool attempts. This exercised the Python interrupt handler without a physical Ctrl+C keystroke.
- A third run waited for clarification. Providing the complete two-hour question returned 0.75 USD in 12 steps. All three answers verified with three citations each. Repeated resumes left the saved results unchanged. SQLite integrity passed and the temporary database was removed.
- No installation, real model inference, live search or held-out evaluation was performed. Task 15 has not started.

## Task 13 record

| File | Work |
|---|---|
| `research_agent/state.py` | Added an independent trace per run and defined its fixed fields, node names and outcomes. |
| `research_agent/graph.py` | Recorded each charged decision or tool step with its route, outcome, dispatch number when applicable and active duration. |
| `research_agent/limits.py` | Used the higher-resolution monotonic performance counter for timing and budget accounting. |
| `research_agent/persistence.py` | Supported loading and resuming older checkpoints that lack the trace channel. |
| `tests/test_state.py`, `tests/test_trace.py` | Checked initialization, isolation, routes, retries, timing, rejected actions and redaction. |
| `tests/test_recovery.py` | Checked pending and complete writes, interrupted runs, saved durations and three older checkpoint scenarios. |
| `README.md`, `PROJECT_STATUS.md` | Added a PowerShell trace example, field definitions, verification and the review checkpoint. |

`state["trace"]` uses only fixed labels, numbers and nulls. It omits questions, plans, arguments, source content, answers and error text. The rest of the state and the database remain private. External tracing stays disabled. Each event is saved with its step. Old runs retain their original step numbers and have no invented timings for earlier work.

A rejected request can consume a step without a dispatch. A refusal before step admission produces no event. Waiting and finishing use the decision's event. The run's status records the final result. Durations measure charged work and exclude pauses and checkpoint writes. End-to-end latency remains a separate measurement.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_trace.py tests/test_recovery.py tests/test_persistence.py tests/test_state.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The baseline passed 490 tests. The final offline suite passed 501 tests, including eight new in-memory trace cases and three older checkpoint cases. All five standalone state tests also passed without site packages. The test guard recorded no attempted access to the network, protected benchmark or real model assets.
- The first PowerShell run recorded seven zero-duration events. Python reported 15.625 ms resolution for the original Windows clock. After switching to `perf_counter`, all 11 events had positive durations in the repeated example. Their sum matched the active time within a nanosecond. The five attempts were numbered 1 through 5 and the cited answer verified.
- Synthetic private markers in the question, plan, proposal, query, source identifiers, URL, passage, exception and planner mutations stayed out of the trace. The controlled timeout and retry consumed 2.5 and 0.25 simulated seconds.
- All ten storage interruptions preserved the saved trace prefix across a fresh interpreter, with no repeated attempts or steps. A simulated hour offline added no active time. Checkpoints without traces resumed after a tool call, before finishing and before waiting for clarification.
- No installation, real model inference, live search or held-out evaluation was performed. Task 14 has not started.

## Task 12 record

| File | Work |
|---|---|
| `research_agent/graph.py` | Pause before the first decision and continue an existing LangGraph thread with its saved results. |
| `research_agent/persistence.py` | Add `prepare(question)` and `resume(run_id)`. Validate the saved ID, state and plan before continuing a running thread. |
| `tests/test_recovery.py` | Exercise both storage boundaries, fresh-process recovery, repeated interruptions, retries, isolation, time limits and stopped runs. |
| `README.md`, `PROJECT_STATUS.md` | Document the PowerShell recovery workflow, its limits, verification and stopping point. |

Use `prepare` to get the run ID before any decision or tool execution. Save that ID and call `resume` with the same trusted database, planner and data. Use one writer per run. LangGraph can reuse a committed tool result even when the next full checkpoint is missing. This uses the existing SQLite saver without a second result cache or a schema change. Waiting runs still require `clarify`. Completed, failed and insufficient runs return their saved state.

Recovery preserves saved step, attempt and active time counters. A recorded timeout can consume an allowed retry. An interruption **before** a result reaches durable storage can cause the unfinished call to run again. There is no guarantee of exactly-once execution for external side effects.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_recovery.py tests/test_persistence.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The baseline passed 477 tests. All 33 focused tests passed, including 13 recovery tests. All 490 tests passed in the final offline suite. The guard recorded zero attempts to access the network, protected benchmark or real model files.
- For each of five tool attempts, tests interrupted once after SQLite committed the result and once after the following checkpoint. The tests checked the stored checkpoint and pending writes directly. A fresh interpreter resumed all ten cases in reverse order. Every combined dispatch history matched the uninterrupted five calls. All answers verified with the same citations and 11 steps.
- Separate process-exit checks stopped an eight-hour run after saving the web result and again after the first calculation checkpoint. Only the final calculation remained. The answer was 3 USD. A six-hour run stopped after a saved timeout and after the retry checkpoint. It completed in 12 steps with one retry and an answer of 2.25 USD. The first run stayed unchanged. SQLite integrity checks passed.
- Four concurrent resumes on one handle after an interrupted clarification produced the same verified answer with five total tool calls. Another run stopped at three search attempts across three interruptions. A simulated hour offline left one second of active time, and the late tool result was rejected.
- The README PowerShell example produced identical cited answers on two resumes, with 11 steps, five tool calls and 14 checkpoints in one thread. Temporary databases and their sidecars were removed.
- No new dependencies, live search, model inference or held-out evaluation were needed. Task 13 has not started.

## Task 11 record

| File | Work |
|---|---|
| `research_agent/graph.py` | Added optional synchronous LangGraph checkpoints keyed by run ID and a way to read the latest state without executing graph nodes. |
| `research_agent/persistence.py` | Added the `SqliteRuns` context manager for starting, loading and clarifying runs. Checked database ownership, run IDs and stored state structure. |
| `tests/test_persistence.py` | Added 20 checks covering fresh-process reads, intermediate states, concurrent calls, saved limits, isolation, invalid data and connection cleanup. |
| `pyproject.toml` | Declared the directly used `langgraph-checkpoint` dependency. Version 4.4.1 is already pinned and installed. |
| `README.md`, `PROJECT_STATUS.md` | Added a PowerShell walkthrough, storage guidance, results and the next review checkpoint. |

`OfflineGraph()` still runs in memory. In a `with SqliteRuns(path)` block, `start(question)` generates a new run ID and uses it as the LangGraph thread ID. SQLite saves the graph state before the next step. `load(run_id)` returns a detached state. `clarify(run_id, question)` reads the waiting state from storage and preserves its ID, history and limits. A caller cannot submit an edited copy as a checkpoint.

Use a trusted, dedicated local file and one writer per run. Operations on the same handle are serialized. The database and its SQLite sidecars can contain unencrypted questions, evidence, tool inputs and answers. Run IDs separate histories but do not provide access control. Reopening saved states and continuing a waiting run are covered here. Mid-tool interruption recovery belongs to Task 12.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_persistence.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The baseline passed 457 tests. All 20 persistence tests and all 477 tests in the final full run passed. The guard recorded zero attempts to access the network, protected benchmark or local model assets. The first test guard blocked the reader process before it ran. Specifying the virtual environment's Python executable explicitly allowed the intended reader.
- A new Python interpreter loaded two completed states in reverse ID order. Every field matched and both answers verified. The stored histories included all steps from 0 through 11.
- Independently, a writer exited after saving two completed runs and one waiting run. A separate reader with graph execution and all four tools disabled matched all three full-state fingerprints. The runs had 14, 14 and 4 checkpoints respectively. A third process clarified the waiting question. Only its history changed, to 18 checkpoints. The 16-hour estimate was 6 USD. SQLite integrity checks passed.
- Repeated questions received independent IDs. Two connections saw each other's committed changes. Concurrent clarification attempts on one handle advanced the same waiting state only once. Reopening did not reset the stall limit. An unrelated SQLite database remained byte-for-byte unchanged.
- The PowerShell walkthrough printed `completed waiting` and the four-hour estimate of 1.5 USD. The eight-hour estimate remained 3 USD. Temporary databases were removed. All seven runtime dependency ranges accept the installed versions.
- No installation, real model inference, live search, interrupted tool replay or held-out evaluation was performed. Task 12 has not started.

## Task 10 record

| File | Work |
|---|---|
| `research_agent/state.py` | Added a per-run `stop_reason` for waiting, insufficient and failed outcomes. |
| `research_agent/graph.py` | Routed web timeouts back to the same guarded search. Bounded clarification and stopped when evidence was missing or contradictory. |
| `research_agent/limits.py` | Shared admission limits with retry scheduling and checked remaining time and steps. |
| `research_agent/uncertainty.py` | Checked the workshop revision, power rating, dates and competing prices using the supported sample statements. |
| `research_agent/offline.py` | Requested the full recorded tariff response and reused the evidence checks when selecting inputs. |
| `research_agent/web_search.py`, `research_agent/citations.py` | Checked the entire tariff response and reconciled successful calls, retry errors and admission counts when verifying answers. |
| `research_agent/model_check.py` | Kept the compatibility check limited to one recorded search. |
| `tests/test_retries.py`, `tests/test_uncertainty.py` | Tested successful retries, exhausted budgets, altered histories, repeated clarification and conflicting or missing evidence. |
| `tests/test_graph.py`, `tests/test_citations.py`, `tests/test_model_check.py` | Checked the additional retained passages, earlier stops and compatibility check limit. |
| `README.md`, `PROJECT_STATUS.md` | Documented the outcomes, timeout example, measured checks and review checkpoint. |

Only a web search that raises `TimeoutError` can repeat automatically. Each retry reuses the same validated action, spends a fresh step and attempt, and leaves previous work intact. Scheduling requires room for a full 15-second search and a subsequent decision. The two-retry maximum, 12-attempt budget, 30-step budget, 120-second active time and three-step stall limit all still apply. The stall limit can end retries earlier. The compatibility check opts out.

A recovered answer must account for every failed search and its matching timeout. Only the successful step can supply evidence. The workshop keeps up to five recorded web results, checks for conflicting rates and cites only the applicable rate and the two selected local passages. These checks cover the known workshop formats and retrieved records. They cannot resolve arbitrary prose or detect disagreements outside that evidence.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_uncertainty.py tests/test_retries.py tests/test_graph.py tests/test_citations.py tests/test_limits.py tests/test_model_check.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- All 422 baseline tests passed. The final focused run passed 170 tests and the guarded full suite passed 457. The guard observed zero attempts to connect to the network, open the real model assets or access the protected benchmark.
- All three README graph examples passed. Across 24 durations, the displayed answers and formulas matched independent decimal arithmetic exactly. Numeric state values agreed within 1e-12.
- A simulated web timeout followed by success produced the verified 3 USD estimate in 12 steps and six tool calls. The successful search at step 7 supplied the web evidence. The slow archive recording stopped after three failed attempts. A repeated ambiguous question stopped after three decisions without any tool calls.
- A separate check caught automatic retries in the one-search compatibility probe. After the correction, a synthetic slow recording stopped after one call. Eight additional date and price examples passed after adjusting the supported March statements and historical qualifiers.
- Twelve runs shared one compiled graph across four workers. Four succeeded immediately, four recovered after one timeout and four stopped at the no-progress limit. All retained independent IDs and histories.
- No dependencies were installed. No live search, real model inference, persistent storage, process restart or held-out evaluation was performed. Task 11 has not started.

## Task 09 record

| File | Work |
|---|---|
| `research_agent/state.py` | Added per-run evidence origins and citations with exact quotes. |
| `research_agent/citations.py` | Checked collected records against admitted requests, approved sections and recorded web sources. Verified the two products and assembled the cited answer. |
| `research_agent/graph.py` | Collected evidence after successful calls, checked answers inside the last decision's deadline and exposed `verify_answer` for saved results. |
| `research_agent/offline.py` | Shared parsing of the requested hours and selected the workshop answer format for the default planner. |
| `research_agent/limits.py` | Reused the admission counter's request fingerprint to check the saved history. |
| `research_agent/calculator.py` | Separated calculation from tool dispatch so records can be checked. Limited display precision while preserving numeric values. |
| `research_agent/web_search.py` | Checked source records against the captured query and result limit without replaying the search. |
| `tests/test_citations.py` | Added tests for fabricated references, unsupported claims, changed quantities, altered records, malformed outputs and late answers. |
| `tests/test_graph.py`, `tests/test_state.py` | Checked inline references, alternate sources, clarification, JSON compatibility and run isolation. |
| `README.md`, `PROJECT_STATUS.md` | Updated the offline examples, verification limits and review checkpoint. |

Each passage ID retains its first collection step. A second, conflicting record under the same ID stops the run. Before publishing, the graph checks the full source records and uses exact sentences from the matching specification revision, power section and tariff. It verifies the calculator records and separately multiplies the supported values, including the hours from the question. Rejected evidence leaves the answer and citations empty. The existing deadline also covers verification.

This first verifier supports the fictional workshop question and known sentence formats. It cannot interpret arbitrary prose or establish whether a source is true. Other planners can return records and checked formulas. They do not receive a verified workshop answer by default.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_citations.py tests/test_graph.py tests/test_state.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The baseline passed 367 tests. All 93 focused tests and 422 tests in the guarded full suite passed. The guard recorded zero attempts to access the protected benchmark, open the real model assets or connect to the network.
- Both README graph examples passed. The eight-hour run produced 20 kWh and 3 USD with three citations in 11 steps and five tool calls. The result verified after a JSON round trip. Clarification preserved the run ID.
- Checked 24 durations from 0 through 744 hours against independent decimal arithmetic. Three fractional cases initially displayed floating-point noise. After limiting display to 15 significant digits, all 24 displayed costs and formulas matched the decimal results exactly. Stored values agreed within 1e-12.
- The graph withheld results for an altered tariff, a wrong total, correctly calculated but unsupported inputs, malformed tool outputs and conflicting records. A simulated deadline during verification discarded the answer and citations. A forged reference, changed quote or extra claim failed the saved-answer check.
- The final repeat also passed all 422 tests. An independent check removed each of 48 required record fields in turn. All 48 altered runs failed verification. Counting actual calls through the original run and every recheck showed one vector search, one document lookup, one recorded web search and two calculations in total.
- No dependency installation, live search, real model inference, persistent storage, recovery run or held-out evaluation was performed. Task 10 has not started.

## Task 08A record

The owner authorized local inference with no API charges and delegated model selection. I chose Qwen2.5 0.5B Instruct Q4_K_M for this laptop's CPU and available memory. The check uses llama.cpp 6191 with external access disabled. It starts no server and passes no provider credentials. Model weights, archives, licenses and the Windows runtime stay in `.venv\local-llm`. The local files use about 723 MB.

| File | Work |
|---|---|
| `research_agent/model_setup.py` | Added explicit Windows setup with fixed sources and SHA-256 checks for the model and CPU runtime. |
| `research_agent/model_check.py` | Ran a bounded, two-decision planner through the existing validator, graph and web replay tool. |
| `tests/test_model_check.py` | Tested the real graph with synthetic replies, malformed output, incorrect rates, isolation, timeouts and accidental extra searches. |
| `tests/test_model_setup.py` | Checked download and extraction rules with synthetic files, including tampering and reuse. |
| `pyproject.toml` | Declared the optional extraction dependency. The existing Windows environment already included the pinned zstandard 0.26.0. |
| `README.md` | Documented setup, the separate real-model command and what a pass establishes. |
| `PROJECT_STATUS.md` | Recorded the results and next approval point. |

The constrained JSON format offers a recorded search or finish on both turns. The first action must request the fictional workshop tariff. The graph sends the returned passage back to the model. The second action must finish, and the separately extracted price must match the passage. Only validated actions enter the graph. The check allows at most two generations of 60 tokens each, with a 50-second timeout per call. The graph's 120-second limit is unchanged.

### Verification

Run from the workspace root in PowerShell. The model is already prepared in this workspace. The README includes the separate download command for fresh environments.

```powershell
.\.venv\Scripts\python.exe -B -m research_agent.model_check
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_model_check.py tests/test_model_setup.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The baseline passed 327 tests. All 40 focused tests and all 367 tests in the guarded full suite passed. The suite used synthetic replies and no model credentials. It recorded zero attempts to open the real model assets, access the protected benchmark or connect to the network.
- Three real local graph runs returned 0.15 USD/kWh from `web:tariff-2026` in three steps with two model calls and one successful recorded search each. Active graph times were 28.31, 24.09 and 22.51 seconds. These exclude startup and asset verification. API charges were USD 0.
- Checked installation hashes and repeated setup with network access blocked. Verified both download sources using the license and smallest runtime archive. The normal planner still produced the eight-hour workshop result without loading a model.
- An initial long prompt timed out at 60 seconds before graph integration. A shorter prompt worked, but an early follow-up requested another search. The final prompt makes the finish condition explicit. A separate model check with an altered passage extracted 0.28 USD/kWh. A Windows process guard initially stopped a launch before inference. Passing the verified executable explicitly resolved it.
- This demonstrates one constrained local interaction. It does not validate general planning, live web access, citation support, recovery or held-out performance. Preserve the prompt sensitivity and latency findings when designing Task 20.

## Task 08 record

| File | Work |
|---|---|
| `research_agent/graph.py` | Compiled conditional LangGraph routes for the four tools, clarification, finish and bounded stops. |
| `research_agent/offline.py` | Added a replaceable decision function and the deterministic workshop plan. |
| `research_agent/contracts.py` | Validated clarification and finish decisions alongside the existing tool contracts. |
| `pyproject.toml` | Declared the already pinned LangSmith library used to disable external tracing. |
| `tests/test_graph.py` | Covered route order, actual tool results, isolation, clarification, deadlines, validation and termination. |
| `README.md` | Added runnable cost and clarification examples and explained the scope. |
| `PROJECT_STATUS.md` | Recorded results, limitations and the next approval point. |

The graph gives the planner a copy of the run state. A validated decision selects one tool or a control action. Decisions and tool calls each spend one step. Tool results become available only after the deadline check succeeds. A waiting run retains its clarification question, ID and budget. Empty searches and unfinished plans stop as `insufficient`. Invalid decisions, exhausted budgets and tool errors stop as `failed` without automatic retries.

The demo accepts the documented Equipment A question for 0 to 744 hours in March 2026. It looks up the specification revision, uses the matching document ID to read the power rating, replays the tariff and calculates energy and metered cost. The fixed monthly fee is excluded. The current output is the calculation record in text form. Citation verification remains scheduled for Task 09.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_graph.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- Baseline 294 tests passed. All 33 graph tests and all 327 tests in the guarded full suite passed. The guard observed zero attempts to access the private benchmark or connect to the network.
- Inspected the actual node sequence. Six decisions, five tool calls and a finish transition produced 20 kWh and 3 USD for eight hours. Both README examples passed. Clarification added one decision while preserving the run ID and remaining budget.
- Independently checked 20 durations against decimal arithmetic and seven invalid inputs for clarification without tool calls. Changing the source ID, power and price changed the lookup and calculation as expected. A missing rate stopped with energy recorded and no fabricated cost.
- Four concurrent runs on one compiled graph retained independent histories and evidence. A late result was discarded. Step, attempt and no-progress limits stopped further execution.
- All six runtime dependency ranges accept the pinned versions. LangSmith 0.18.2 was already installed. No installation, model call, live search, persistent checkpoint, recovery test or held-out evaluation was performed.

## Task 07 record

| File | Work |
|---|---|
| `research_agent/web_search.py` | Added validated, in-memory replay with stable evidence IDs, captured dates and deadline checks. |
| `research_agent/sample_web_search.json` | Added three fictional workshop sources and four ordered responses, including empty and slow searches. |
| `research_agent/_samples.py` | Shared nonblank text, duplicate JSON field detection and file checks between both sample loaders. |
| `research_agent/documents.py` | Switched the local registry to the shared checks. |
| `pyproject.toml` | Included the new recordings in the package data. |
| `tests/test_web_search.py` | Tested replay, validation, source metadata, deadlines, isolation and step accounting. |
| `README.md` | Documented the four queries, a runnable example and replay limitations. |
| `PROJECT_STATUS.md` | Recorded verification and the next checkpoint. |

Queries match exactly after trimming surrounding spaces. An explicit empty response returns an empty list. A missing recording raises `MissingRecording` so a gap in the sample data cannot be mistaken for an unsuccessful search. A recorded delay that reaches or exceeds the step timeout raises `TimeoutError` without sleeping or publishing evidence. The run budget measures actual time spent. Each replay preserves the original source URL, publication date if known and UTC capture time. It cannot establish live freshness.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_web_search.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The baseline passed 234 tests. All 60 web replay tests and all 294 tests in the guarded full suite passed. The guard observed zero private benchmark access attempts and zero DNS or network connection attempts.
- Checked all four queries at five limits against the original JSON using two separately loaded providers. All 40 checks matched, including 20 with evidence, 10 empty responses and 10 timeouts. All three sources retained their citation fields. The README example returned both tariffs in one attempt. The 2026 rate and fee matched `DOC-003`.
- Additional validation caught control characters in URLs and malformed timestamp separators. Both now have regression tests. A synthetic five-result response also passed every limit with a 500-character query.
- Three timeouts separated by JSON round trips blocked the fourth step under the no-progress limit. A separate run still succeeded. This checked in-memory state and serialization only. Persistent recovery remains scheduled for Tasks 11 and 12.
- Verified package-data declarations and sample loading from another directory inside the workspace. No distribution was built. No live provider, model or held-out evaluation was used.

## Task 06 record

| File | Work |
|---|---|
| `research_agent/calculator.py` | Added conversions, addition, subtraction, multiplication and division with units. |
| `research_agent/contracts.py` | Shared the cached Pint unit registry between request validation and execution. |
| `tests/test_calculator.py` | Checked conversions, arithmetic, result reuse, invalid inputs, failed attempts and independent records. |
| `README.md` | Added a budgeted workshop cost example and explained result units and precision. |
| `PROJECT_STATUS.md` | Recorded verification and the next checkpoint. |

The calculator accepts structured operations and generates the formula for display. Callers save the record only after the step succeeds. Explicit targets control the output unit. Without a target, the tool reduces products and ratios and checks that the unit can be read back safely. Temperature differences default to kelvin to avoid applying an absolute temperature offset. The tool uses floating-point arithmetic and rejects non-finite results. Display rounding belongs to the caller.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_calculator.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The baseline passed 190 tests. All 44 calculator tests and all 234 tests in the guarded full suite passed. The guard observed zero attempts to access private benchmark files or directories, resolve network names or open network connections.
- Verified the workshop calculation in three budgeted steps. A 2.5 kW machine running for 8 hours uses 20 kWh per shift. Assuming 30 shifts, 600 kWh at 0.15 USD/kWh costs 90 USD before fixed fees. The run state survived a JSON round trip. The README example printed `(600 kWh) * (0.15 USD/kWh) = 90 USD`.
- Verified that incompatible dimensions, division by zero and overflow fail safely. A conversion that overflowed after admission consumed one attempt and saved no result. Added regression checks for units such as `ohm` whose abbreviated symbols fall outside the request syntax.
- Used only offline development examples and synthetic data. No external service, model or held-out evaluation was used.

## Task 05 record

| File | Work |
|---|---|
| `research_agent/vector_search.py` | Built an in-memory section index and bounded cosine ranking for validated search requests. |
| `research_agent/documents.py` | Shared evidence construction between exact retrieval and search. |
| `tests/test_vector_search.py` | Checked scoring, ranking, ties, provenance, empty results, request validation, index reuse and isolation. |
| `README.md` | Added a working search example and documented ranking and its limitations. |
| `PROJECT_STATUS.md` | Recorded the checks and next checkpoint. |

Each index belongs to one approved registry snapshot. Rebuild it after changes to access or content. Search uses the title, section label and text, preserving decimal measurements and weighting single words and adjacent word pairs. It returns up to five positive matches, with ties ordered by document and section ID. Scores stay separate from the original evidence. They measure lexical similarity and cannot establish factual support or freshness.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_vector_search.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The baseline passed 162 tests. All 28 new search tests and all 190 tests in the full suite passed. The guarded run observed zero private benchmark file or directory access attempts and zero DNS or network connection attempts.
- Checked cosine similarity against a hand calculation. Confirmed deterministic ties, no matches for unrelated queries and independent indexes for different registries with the same IDs. Repeated searches required no refit or file read.
- The README search returned `local:DOC-003:rate` first with a rounded score of 0.485. A second budgeted step used its IDs for exact retrieval and matched the text and metadata apart from the new retrieval timestamp. Searches for 2.5 kW and 3.0 kW ranked the current and archived sections first, respectively.
- These checks use fictional demo and synthetic data. No final benchmark evaluation, model call, persistent index or semantic embedding comparison was performed. The embedding comparison remains scheduled for Task 16A.

## Task 04 record

| File | Work |
|---|---|
| `research_agent/documents.py` | Added a validated, read-only registry and the `get_document` handler. |
| `research_agent/sample_documents.json` | Added five fictional workshop documents with ten sections, including separate current and archived specifications. |
| `pyproject.toml` | Declared the sample JSON as package data. |
| `tests/test_documents.py` | Checked exact text, metadata, isolation, permission changes, invalid IDs, malformed collections and access through a budgeted step. |
| `README.md` | Documented the catalog and a working retrieval example. |
| `PROJECT_STATUS.md` | Recorded the results and next checkpoint. |

The application loads one fixed collection. It derives permissions from validated records and checks them on each request. The tool accepts IDs only and makes no file reads during a lookup. Whole documents produce one evidence record per section in source order. A single section has the same citation ID and text whether fetched alone or within its document. Each lookup returns fresh records with a UTC retrieval time.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_documents.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- The starting suite passed 128 tests. All 34 focused retrieval tests and all 162 tests in the full suite passed. A guarded run observed zero attempts to open or list the private benchmark or its manifest and zero DNS or network connection attempts.
- Compared all ten sections with their source text and metadata. The README example returned `local:DOC-001:power` with the 2.5 kW rating in one step and one tool attempt. The archived 3.0 kW passage stayed separate.
- Verified the package-data declaration and local source execution. No distribution was built or installed. These are demo sources, separate from the future development evaluation cases. Cross-split overlap review remains due before benchmark use. No research workflow or held-out evaluation was run.

## Task 03 record

| File | Work |
|---|---|
| `research_agent/contracts.py` | Added strict Pydantic requests for the four approved tools and validation of permissions, dimensions and inputs. |
| `research_agent/limits.py` | Added a context manager that admits one sequential step, reserves attempts and checks deadlines. |
| `research_agent/state.py` | Added independent, JSON-compatible counters for active time, stalled steps and attempts per request. |
| `tests/test_contracts.py` | Covered valid inputs, rejected tool names, unexpected fields, invalid types, document permissions and quantity checks. |
| `tests/test_limits.py` | Covered exact limits, failed calls, elapsed time, clarification pauses, serialization and isolation with a controlled clock. |
| `README.md` | Documented the request format, application-owned permissions and step accounting. |
| `PROJECT_STATUS.md` | Recorded the verification results, decisions and remaining integration work. |

Only the application selects the provider, local index and approved document IDs. Both searches accept up to five results and a printable query of up to 500 characters before trimming. Document access defaults to denied. Calculator requests use structured quantities and a fixed set of operations. Pint checks dimensions with USD defined for the planned energy cost example.

The initial limits are 30 steps, 12 tool attempts, two retries per normalized request, three consecutive steps without progress, 120 active seconds and 15 seconds per web search. Invalid proposals consume a step. Failed calls also consume attempts. The retry counter counts every admission of identical normalized arguments, including successes. Only application-confirmed progress resets the stall count. Waiting outside a step costs no active time.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_contracts.py tests/test_limits.py
.\.venv\Scripts\python.exe -B -m pytest -q
python.exe -E -S -B -m unittest discover -s tests -p test_state.py -v
```

- Baseline passed 44 tests. After implementation all 84 focused cases and all 128 tests in the full suite passed. All five standard-library state tests also passed independently.
- The guarded suite recorded zero Python open/list attempts on the private benchmark or its public manifest and zero observed DNS or network connection attempts.
- Confirmed the documented document request and a populated budget round trip through the typed state. Additional checks caught raw query padding and malformed section permissions. Both now fail validation.
- The guard supplies a timeout and rejects late results when the step exits. It cannot interrupt a blocked operation. Future external handlers must pass the remaining timeout to their clients. Real tool execution, graph routing, retry scheduling and durable restart behavior remain untested.

## Task 02A record

An isolated curator prepared ten cases per category with fictional dated source snapshots, reference answers, tolerances and scheduled recovery faults. The curator reviewed source support, recalculated numerical targets, checked planned fault timing and found no suspected within-set duplicates. The development session received aggregate results and integrity digests only. Keep the curator's session history private because it may contain drafting inputs.

| File | Work |
|---|---|
| `benchmarks/protocol.md` | Fixed the scoring, custody, replay and failure recovery rules before evaluating the agent. |
| `benchmarks/manifest.json` | Recorded the version, category totals and digests of the exact private batch and protocol. |
| `benchmarks/__init__.py` | Separated benchmark helpers from application imports. |
| `benchmarks/development.py` | Restricted development input to approved IDs and rejected paths, links, duplicate fields, labels and other splits. |
| `benchmarks/freeze.py` | Added private validation, a create-only manifest, private byte verification and a public check without access to the answer key. |
| `benchmarks/Protect-Holdout.ps1` | Protected the batch under the owner's Windows profile and verified the recovered bytes. |
| `tests/test_benchmark_boundary.py` | Added synthetic checks for eligibility, isolation, unexpected disclosure, tampering and overwrites. |
| `README.md` | Documented the development boundary, public verification and separate curator procedures. |
| `PROJECT_STATUS.md` | Recorded results, private custody and the next checkpoint. |

### Verification

Run the public checks from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.freeze check-public
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_benchmark_boundary.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

- 37 benchmark tests and all 44 tests in the full suite passed. A separate guarded run after sealing recorded zero Python file-open or directory-list attempts against the real protected directory or public manifest during the suite.
- Verified 60 cases, ten in each of the six categories. The public manifest matched the independent curator's batch digest and the scoring protocol digest recorded before sealing. The private verifier also passed.
- The initial direct transfer stopped before any file write. An encrypted transfer of the same batch succeeded. The owner's Windows profile restored the protected bytes and verified their digest. The separate manifest copy matched. Temporary transfer material was removed.
- A disposable sample demonstrated overwrite and mismatch rejection. The development sandbox profile could not open that protected sample. Programs running as the owner may access data protected by that profile.
- **Local only** `.holdout/final-v1.dpapi` and `.holdout/manifest.json` stay together outside all development inputs. A separate private backup and continued access to the sealing Windows profile are important. Public files alone cannot restore the private cases.

### Remaining verification

No live websites, models, research workflows or performance benchmark were run. Before using new development data, have the curator check the proposed sources, templates and questions for overlap. Change any conflicting development cases. Verify the actual runner's isolation when it exists in Task 16. Leave the final set untouched during Task 19 and reserve scoring for Task 22.

## Task 02 record

Created a workspace-local `.venv` with CPython 3.12.10 for Windows x64 and system packages disabled. Downloaded binary wheels from PyPI to `.venv/wheels`, then installed from that directory with index access disabled and wheel hashes required. The environment and its wheel cache stay local. No global installation or editor configuration was needed.

| File | Work |
|---|---|
| `pyproject.toml` | Declared runtime dependencies and a pytest development extra. Limited test discovery to `tests` and disabled automatic third-party plugins and the pytest cache. |
| `requirements-dev.txt` | Pinned the complete set of 57 runtime and test wheels with SHA-256 hashes for this platform. |
| `tests/test_environment.py` | Added dependency import checks and a Pydantic JSON round trip using the existing typed run state. |
| `README.md` | Documented clean setup, VS Code interpreter selection and PowerShell verification. |
| `PROJECT_STATUS.md` | Recorded setup decisions, results and the next stopping point. |

Tested direct packages were LangGraph 1.3.5, langgraph-checkpoint-sqlite 3.2.0, Pydantic 2.14.4, scikit-learn 1.10.0, Pint 0.26.2 and pytest 9.2.0. All installed versions matched the 57 pins. The six direct pins satisfy the declared ranges. The only additional distribution was the environment's bundled pip 25.0.1.

### Verification

Run from the workspace root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m pytest --collect-only -q
.\.venv\Scripts\python.exe -B -m pytest -q
python.exe -E -S -B -m unittest discover -s tests -p test_state.py -v
```

- Dependency check passed. Pytest collected seven tests and all seven passed. The five original state tests also passed independently with site packages disabled.
- An extra offline test run initially blocked the standard library's Windows version lookup during the Pint import. After allowing that local `ver` query, all seven tests passed with Python connection and DNS audit events blocked. The temporary check did not change the application.
- Verification covers imports, dependency consistency and state compatibility. No graph, checkpoint database, external model, live search or benchmark was run. Other platforms and Python versions remain unverified.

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

Tasks 01 through 18, including 02A, 08A and 16A, are implemented. Tasks 19 onward are planned. Lettered tasks preserve the original numbering and each requires its own authorization.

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
