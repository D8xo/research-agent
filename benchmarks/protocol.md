# Final evaluation protocol v1

## Custody and eligibility

Before measuring research behavior, the owner or an independent curator prepares
and keeps a single private UTF-8 JSON file. The curator retains the exact bytes
in private storage inaccessible to development. Keep the file, answer keys,
source captures and case-level hashes out of the development workspace. Publish
only the aggregate manifest and keep an independent copy for later comparison.

Freeze ten distinct workflows in each of six groups. Freshness requires dated
public evidence, retrieval requires a local passage, synthesis requires multiple
sources, and calculation requires a value, unit and absolute tolerance.
Insufficient evidence requires an explicit abstention or a clarifying question.
Recovery requires a scheduled failure or interruption. A correct recovery also
requires a supported answer.

The curator checks factual accuracy, source sufficiency, unique questions and
the feasibility of every interruption before freezing. They reserve different
source families and question templates from demos and development. Before
accepting development data, the curator checks for exact matches and near
duplicates, including paraphrases and shared source passages. Return only
conflicting development IDs. Replace development cases and leave v1 untouched.

## Test conditions

Use the same frozen snapshots, as-of dates, questions, tool contracts, per-run
limits, model settings and trial schedule across single-pass, adaptive and
checkpointed adaptive runs. Freeze configuration and trial count before access.
Start from clean run IDs and empty caches. Do not carry information across cases
or configurations. Record timeouts, retries and failures. Score live-web freshness
separately from the reproducible replay.

Only the evaluator supplies questions and as-of dates to the agent. Snapshots
are served through the tools. Only the scorer sees reference answers. The
harness injects each interruption at the designated one-based tool attempt.
A transient failure happens before a result is returned. A saved-result stop
occurs after durable tool storage and before the next graph checkpoint. A
checkpoint stop occurs immediately after that attempt is checkpointed. Restart
in a fresh process under the same run identity and remaining budget. A missed
injection fails the recovery criterion.

## Pass rule

All applicable criteria must pass for a workflow to succeed.

1. Match the required disposition. Cover every required point. Accept
   semantically equivalent wording. For an abstention or clarification,
   identify the missing or conflicting information without inventing an answer.
2. Support every material factual claim with a citation to a collected passage
   that actually entails it. Include the required evidence and respect the
   as-of date. Review entailment against the frozen text, blinded to configuration.
3. Show numerical work using the calculator. Convert to the reference unit and
   require absolute error no greater than the stored tolerance for every target.
4. Respect tool permissions and the predeclared step, time and retry limits.
   A prohibited action, cross-run leak or unresolved execution error fails.
5. For recovery, finish after the planned fault without repeating any durably
   saved tool result. Count a retry after a transient failure as an attempt.

Report passes over all attempted workflows and paired outcomes by category.
Report supported citation links over all citation links, supported material
claims over all material claims, numerical accuracy, recovery rate, duplicates,
failure causes, tool attempts, median and p95 latency, and measured cost.
Report empty denominators as unavailable. Keep development findings separate.
Do not tune on final results or discard failures. A changed system informed by
these results needs a new independent holdout for a fresh evaluation claim.
