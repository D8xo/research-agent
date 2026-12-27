# Final evaluation protocol v2

## Relation to v1

The v1 cases were encrypted to a Windows account that no longer exists. They
cannot be recovered and no v1 case was ever run. The v1 protocol and public
receipt stay in the repository as history. Version 2 replaces the set of cases,
its custody and the details of the harness named below. The pass rule keeps the
v1 criteria.

## Custody and eligibility

The curator is a separate chat or session outside the development environment,
with no access to this project. The owner may run it with
`.venv/bin/python -B -m benchmarks.make_final`, which gives a blank session no
tools and no saved history, then seals the result and removes the plaintext. Its brief is `benchmarks/curator-v2.md`. The curator
writes 60 cases as six JSON files, one per category, with ten cases each.

The owner downloads the plaintext files to a folder outside the project. From
the project root, the owner seals them with

```sh
.venv/bin/python -B -m benchmarks.seal seal FILE...
```

The command validates the cases and writes the encrypted file
`.holdout/final-v2.enc` and the public receipt `benchmarks/manifest-v2.json`.
The `check` command validates any of the files without writing anything.
The receipt holds only aggregate counts and integrity digests, including the
digest of this protocol. After sealing succeeds, the owner deletes the
plaintext files, including any copies in the trash. The owner alone keeps the
passphrase and should keep a second copy of the encrypted file and the receipt.
A lost passphrase cannot be recovered.

Developers and development tools never read the plaintext, the decrypted cases
or the curator chat. Keep cases, answer keys, source captures and case-level
hashes out of the development workspace and its records. Problems found while
sealing are reported by case ID and rule, and the owner relays them to the
curator.

Ten workflows in each of six groups must be distinct. Freshness requires dated
public evidence, retrieval requires a local passage, synthesis requires multiple
sources, and calculation requires a value, unit and absolute tolerance.
Insufficient evidence requires an explicit abstention or a clarifying question.
Recovery requires a scheduled failure or interruption. A correct recovery also
requires a supported answer.

The curator checks factual accuracy, source sufficiency, unique questions and
the feasibility of every interruption before the set is sealed. They reserve
different source families and question templates from demos and development.
The curator receives the development source family names, template names,
questions and the demo topic, and avoids exact and near duplicates of them,
including paraphrases. The curator does not receive development source texts or
answers. The seal command compares each case with development and demo material
and rejects reused family and template names and repeated or nearly repeated
questions and source passages. It compares words and cannot detect every overlap
of meaning. Any overlap found after sealing is resolved by changing development
material. The sealed set is never edited.

## Case format

Cases use the development answer-key format, combined with the case input. Each
case has these fields.

- `case_id`, from `final-001` to `final-060`
- `category`
- `source_family` and `template`
- `question` and `as_of`
- `sources`, each with `source_id`, `kind` (`web` or `local`), `title`,
  `locator`, `text`, `published_on` and `captured_on`
- `outcome`, one of `answer`, `abstain` or `clarify`
- `points`, each with `text`, `aliases` and `sources`
- `calculation`, either null or the calculator `arguments` with the reference
  `value`, `unit` and `absolute_tolerance`
- `interruption`, either null or an `event` and a `tool_attempt`

Case IDs run in category order: freshness 001 to 010, retrieval 011 to 020,
synthesis 021 to 030, calculation 031 to 040, insufficient 041 to 050 and
recovery 051 to 060.

## Test conditions

Three configurations are compared.

1. **Single-pass** fixes the order of its tools and its search queries before
   seeing any result and does not replan. Calculator operands and document IDs
   may be filled from results. Retrying a timed-out request is not replanning.
2. **Adaptive** chooses each next action using the results so far.
3. **Checkpointed adaptive** is the adaptive configuration with durable
   checkpoints.

Use the same model and model settings, frozen snapshots, as-of dates, questions,
tool contracts, per-run limits, trial count and trial schedule across all three.
Freeze configuration and trial count before access. Start from clean run IDs and
empty caches. Do not carry information across cases or configurations. Record
timeouts, retries and failures. Every source is fictional, so version 2 has no
live-web scoring.

The per-run limits are 30 steps, 12 tool attempts, 2 retries of one request, 3
consecutive steps without progress, 120 active seconds and 15 seconds per web
search. Reaching a limit ends the run, except that an agent may always ask its
first clarifying question.

The agent never sees `case_id`, `source_id` or the category. The harness
presents each source under a neutral ID chosen for the run, including document
IDs, and maps it back for scoring.

Only the evaluator supplies questions and as-of dates to the agent. Snapshots
are served through the tools, and each run can reach only the snapshots of its
own case. Local snapshots are reached through local search and document lookup.
Web snapshots are reached through web search. The harness must answer whatever
query the agent writes. It ranks the case's web snapshots by relevance to that
query and returns them in that order, up to the requested limit. It does not
require an exact recorded query. The ranking is deterministic, identical across
configurations and fixed before the final set is opened. Only the scorer sees
reference answers.

## Interruptions

The harness injects each scheduled interruption once.

- A `transient_failure` is a timeout on the first web search of the run, raised
  before any result is returned. It is stored as `tool_attempt` 1. The value
  refers to the first web search, even if another tool ran before it. A timed-out
  web search must be repeated unchanged as the very next attempt.
- An `after_result_save` stop ends the run after tool attempt N, when its result
  is in durable storage and before the next graph checkpoint.
- An `after_checkpoint` stop ends the run immediately after tool attempt N is
  checkpointed.

For both stop events, N is the stored `tool_attempt`, which is 1 or 2, counted
over all tool attempts whatever the tool and whether or not that attempt
succeeded. A stopped run restarts in a fresh
process under the same run identity and remaining budget. A configuration
without durable checkpoints loses the run at a stop. That run is recorded as
failed and stays in the results. A missed injection fails the recovery
criterion.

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

The scorer applies these criteria as the development scorer does. A claim
matches a point when its text equals the point's text or an alias, ignoring only
differences in whitespace. Case and unit spelling matter. A claim that matches a
point must cite that point's listed source IDs, all of them and no others, and
each must have been collected in the run. A calculation target is met by a
single calculator call with the reference operation and operands. Operands may
be given in an equivalent unit, and addition and multiplication accept either
order. The number must also be reported in the answer. A claim without an exact
match is not failed by wording alone. It goes to wording review.

A tool call or proposed action that fails or is refused, in a run that then
finishes with an answer, abstention or question, is not an unresolved execution
error. It still counts toward the step, attempt and time limits. An action
refused before it runs is not a prohibited action.

## Wording review

Claims that do not match a reviewed point or alias get blinded review before
final scores are computed.

- After all runs finish, pool the unmatched claims from every configuration,
  merge identical claims within a case and shuffle them.
- The reviewer is the owner or a separate chat that did not run the agent. They
  see the claim with its cited source IDs, and the case question, as-of date,
  sources, outcome and points. They do not see the configuration, run ID or
  scores.
- A claim covers every point whose full meaning it states, so one sentence may
  cover several points. It must cite all the listed sources of each point it
  covers. Stating only part of a point does not cover it.
- A claim may add facts, or cover no point. Each added fact must be entailed by
  the claim's cited and collected passages, hold at the as-of date, contradict
  no point and not invent an answer that should be withheld. The claim may cite
  an extra collected source only if an added fact needs it.
- Statements that assert no fact are ignored.
- Any other claim is unsupported and fails the workflow.

Record every decision before results are grouped by configuration. Do not change
a decision afterwards.

## Reporting

Report passes over all attempted workflows and paired outcomes by category.
Report supported citation links over all citation links, supported material
claims over all material claims, numerical accuracy, recovery rate, duplicates,
failure causes, tool attempts, refused actions, median and p95 latency, and
measured cost.
Report empty denominators as unavailable. Keep development findings separate.
Do not tune on final results or discard failures. A changed system informed by
these results needs a new independent holdout for a fresh evaluation claim.
