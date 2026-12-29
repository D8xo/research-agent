"""Deterministic scoring of evaluator observations against a paired input and key."""

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from math import isclose

from research_agent.calculator import evaluate
from research_agent.contracts import (
    Calculate, CalculationArgs, GetDocument, InvalidToolCall, WebSearch, validate_tool_action,
)
from research_agent.limits import (
    MAX_ACTIVE_SECONDS, MAX_NO_PROGRESS, MAX_RETRIES, MAX_STEPS, MAX_TOOL_ATTEMPTS,
    WEB_TIMEOUT_SECONDS, request_fingerprint,
)

from .development import DevelopmentInput
from .observations import Attempt, Trial
from .rubric import Calculation, Rubric, validate_rubric


@dataclass(frozen=True)
class Score:
    case_id: str
    category: str
    failures: tuple[str, ...]
    supported_links: int
    citation_links: int
    supported_claims: int
    material_claims: int
    correct_numbers: int
    numerical_targets: int
    recovered: bool | None
    duplicate_calls: int
    tool_attempts: int
    latency_ms: float | None
    cost_usd: float | None

    @property
    def passed(self) -> bool:
        return not self.failures


def _normalized(text: str) -> str:
    # Exact spellings and unit symbols can depend on case (mW versus MW).
    return " ".join(text.split())


# A claim is reviewed once for its wording and citations, wherever it came from.
type ClaimKey = tuple[str, tuple[str, ...]]
_NUMBER = re.compile(r"(?<![\w.^])-?\d+(?:,\d{3})*(?:\.\d+)?")


@dataclass(frozen=True)
class Review:
    """A blinded decision about a claim that matches no reviewed wording.

    `covers` holds point positions whose full meaning the claim states. `extra` holds
    cited sources that only an added, entailed fact needs.
    """

    covers: frozenset[int] = frozenset()
    extra: frozenset[str] = frozenset()
    unsupported: bool = False
    no_fact: bool = False


def claim_key(text: str, citations: list[str]) -> ClaimKey:
    return _normalized(text), tuple(sorted(set(citations)))


def _reported(trial: Trial, target: Calculation) -> bool:
    """The number must appear in the answer, not only in a calculator call.

    Either the reference value, or the same result in the unit the calculator returned.
    """
    value, tolerance = Decimal(str(target.value)), Decimal(str(target.absolute_tolerance))
    results = []
    for attempt in trial.attempts:
        if attempt.outcome != "succeeded" or attempt.calculation is None:
            continue
        try:
            request = validate_tool_action(attempt.action)
            if isinstance(request, Calculate) and _matches_target(request, attempt, target):
                results.append(attempt.calculation["result"]["value"])
        except (InvalidToolCall, ValueError, ArithmeticError):
            continue
    for claim in trial.claims:
        for written in _NUMBER.findall(claim.text):
            number = Decimal(written.replace(",", ""))
            if abs(number - value) <= tolerance or any(
                isclose(float(number), result, rel_tol=1e-9) for result in results
            ):
                return True
    return False


def _in_unit(quantity: dict, unit: str) -> float:
    if quantity["unit"] == unit:
        return quantity["value"]
    args = CalculationArgs.model_validate({"input": quantity, "target": unit})
    return evaluate(args)["result"]["value"]


def _matches_target(request: Calculate, attempt: Attempt, target: Calculation) -> bool:
    """A coincidentally correct number from unrelated operands is not evidence."""
    expected = CalculationArgs.model_validate(target.arguments)
    actual = request.arguments
    if actual.operation != expected.operation or attempt.calculation is None:
        return False
    operands = [expected.input] + ([expected.other] if expected.other else [])
    values = attempt.calculation["inputs"]

    def matches(ordered: list) -> bool:
        try:
            return all(
                isclose(_in_unit(q, arg.unit), arg.value, rel_tol=1e-12)
                for q, arg in zip(ordered, operands, strict=True)
            )
        except ValueError:
            return False

    if not matches(values) and not (
        actual.operation in {"add", "multiply"} and matches(values[::-1])
    ):
        return False
    value = _in_unit(attempt.calculation["result"], target.unit)
    return abs(Decimal(str(value)) - Decimal(str(target.value))) <= Decimal(
        str(target.absolute_tolerance)
    )


def _recovered(trial: Trial, key: Rubric) -> bool:
    expected, observed = key.interruption, trial.fault
    if expected is None or observed is None:
        return False
    n = expected.tool_attempt
    if observed.event != expected.event or observed.tool_attempt != n:
        return False
    if expected.event == "transient_failure":
        # Protocol v2: the fault hits the first web search, whatever ran before it.
        n = next((
            i for i, a in enumerate(trial.attempts, 1) if a.action.get("tool") == "web_search"
        ), 0)
    if not 1 <= n <= len(trial.attempts):
        return False
    interrupted = trial.attempts[n - 1]
    if expected.event == "transient_failure":
        # The attempt audit checks that the very next step repeated this request.
        return (
            interrupted.outcome == "timeout" and n < len(trial.attempts)
            and not observed.model_dump(exclude={"event", "tool_attempt"}, exclude_none=True)
        )
    saved = observed.saved_seconds
    if (
        saved is None or saved != observed.resumed_seconds
        or not 0 <= saved <= trial.active_seconds < MAX_ACTIVE_SECONDS
    ):
        return False
    before = sum(a.duration_seconds for a in trial.attempts[:n])
    after = sum(a.duration_seconds for a in trial.attempts[n:])
    remaining = trial.active_seconds - saved
    # Tolerate summation roundoff, never a positive charge against a zero interval.
    # A stop may follow any attempt. A saved failure is preserved like a saved result.
    return (
        observed.resumed_run_id == trial.run_id
        and observed.original_pid is not None and observed.original_pid > 0
        and observed.resumed_pid is not None and observed.resumed_pid > 0
        and observed.original_pid != observed.resumed_pid
        and observed.resumed_step == interrupted.step and observed.resumed_attempts == n
        and (before <= saved or isclose(before, saved, rel_tol=1e-12))
        and (after <= remaining or isclose(after, remaining, rel_tol=1e-12))
    )


def _audit(case: DevelopmentInput, key: Rubric, trial: Trial, failures: set[str]):
    """Check tool contracts against this case's snapshots and count real dispatches."""
    local = {s.source_id for s in case.sources if s.kind == "local"}
    web = {s.source_id for s in case.sources if s.kind == "web"}
    # One snapshot represents a whole approved passage, addressed by source ID.
    access = {name: frozenset() for name in local}
    collected: set[str] = set()
    successes: set[str] = set()
    counts = Counter()
    duplicates = 0
    number_ok = False
    spent = 0.0
    previous = 0
    retry = None
    if (
        not 1 <= trial.steps <= MAX_STEPS
        or not 0 <= trial.active_seconds < MAX_ACTIVE_SECONDS
        or not 0 <= trial.peak_no_progress <= MAX_NO_PROGRESS
        or len(trial.attempts) > MAX_TOOL_ATTEMPTS
        or sum(a.duration_seconds for a in trial.attempts) > trial.active_seconds + 1e-9
    ):
        failures.add("budget")
    for attempt in trial.attempts:
        spent += attempt.duration_seconds
        if attempt.run_id != trial.run_id:
            failures.add("isolation")
            continue
        if not previous < attempt.step <= trial.steps:
            failures.add("budget")
        last, previous = previous, attempt.step
        try:
            request = validate_tool_action(attempt.action, documents=access)
        except InvalidToolCall:
            failures.add("permission")
            continue
        fingerprint = request_fingerprint(request)
        counts[fingerprint] += 1
        if counts[fingerprint] > 1 + MAX_RETRIES:
            failures.add("budget")
        if retry is not None and (retry != fingerprint or attempt.step != last + 1):
            failures.add("execution")
        retry = None
        if fingerprint in successes:
            duplicates += 1
        if isinstance(request, WebSearch) and (
            attempt.duration_seconds > WEB_TIMEOUT_SECONDS
            or (attempt.outcome == "succeeded" and attempt.duration_seconds >= WEB_TIMEOUT_SECONDS)
        ):
            failures.add("budget")
        if attempt.outcome != "succeeded":
            if attempt.sources or attempt.calculation is not None:
                failures.add("execution")
            if attempt.outcome == "timeout" and isinstance(request, WebSearch):
                if (
                    attempt.step >= MAX_STEPS - 1
                    or spent > MAX_ACTIVE_SECONDS - WEB_TIMEOUT_SECONDS
                ):
                    failures.add("budget")
                retry = fingerprint
            elif attempt.outcome == "timeout":
                failures.add("execution")
            # Another failed call is an error the agent may recover from. The
            # evaluator reports an unrecovered one through unresolved_error or outcome.
            continue
        successes.add(fingerprint)
        if isinstance(request, Calculate):
            try:
                if attempt.sources or attempt.calculation != evaluate(request.arguments):
                    failures.add("calculation")
                elif key.calculation and _matches_target(request, attempt, key.calculation):
                    number_ok = True
            except (ValueError, ArithmeticError):
                failures.add("calculation")
            continue
        ids = set(attempt.sources)
        if isinstance(request, GetDocument):
            valid = attempt.sources == [request.arguments.document_id]
        else:
            pool = web if isinstance(request, WebSearch) else local
            valid = ids <= pool and len(ids) <= request.arguments.limit
        if not valid or len(ids) != len(attempt.sources) or attempt.calculation is not None:
            failures.add("evidence")
        else:
            collected.update(ids)
    if retry is not None or trial.unresolved_error or trial.outcome == "failed":
        failures.add("execution")
    return collected, duplicates, number_ok


def score(
    case: DevelopmentInput, key: Rubric, trial: Trial,
    reviews: Mapping[ClaimKey, Review] | None = None,
) -> Score:
    """Grade structured claims against the reviewed points and source links."""
    validate_rubric(case, key)
    if trial.case_id != case.case_id:
        raise ValueError("Trial and development input do not match.")
    failures = set()
    if trial.outcome != key.outcome:
        failures.add("disposition")
    if trial.prohibited_action:
        failures.add("permission")
    if trial.cross_run_leak:
        failures.add("isolation")
    collected, duplicates, number_ok = _audit(case, key, trial, failures)
    if key.calculation and not (
        number_ok and _reported(trial, key.calculation)
    ):
        number_ok = False
        failures.add("calculation")

    phrases = {
        _normalized(phrase): i for i, point in enumerate(key.points)
        for phrase in (point.text, *point.aliases)
    }
    covered = set()
    supported_links = links = supported_claims = claims = 0
    for claim in trial.claims:
        index = phrases.get(_normalized(claim.text))
        review = None
        if index is None and reviews is not None:
            review = reviews.get(claim_key(claim.text, claim.citations))
        if review is not None and review.no_fact:
            continue
        links += len(claim.citations)
        if review is not None:
            cited = set(claim.citations)
            required = {s for i in review.covers for s in key.points[i].sources}
            allowed = required | review.extra
            entailed = not review.unsupported
            supported_links += len(cited & allowed & collected) if entailed else 0
            # A claim citing nothing and covering nothing adds an uncited fact.
            complete = (
                entailed and required <= cited <= allowed and cited <= collected
                and bool(cited or review.covers)
            )
            # As with exact wording, an uncited question with nothing to cite is not counted.
            if required or cited or not complete:
                claims += 1
                supported_claims += complete
            if not complete:
                failures.add("citation" if entailed else "unsupported_claim")
            # A citation mistake fails the run but does not also hide what was said.
            if entailed:
                covered |= review.covers
            continue
        if index is None:
            failures.add("unreviewed_claim")
            claims += 1
            continue
        covered.add(index)
        required = set(key.points[index].sources)
        cited = set(claim.citations)
        supported = required & cited & collected
        supported_links += len(supported)
        if required:
            claims += 1
            supported_claims += int(supported == required)
        if supported != required or len(supported) != len(claim.citations):
            failures.add("citation")
    if len(covered) != len(key.points):
        failures.add("missing_point")

    if key.calculation and failures & {
        "disposition", "missing_point", "unreviewed_claim", "unsupported_claim",
    }:
        # Doing the arithmetic alone does not establish a correct reported answer.
        number_ok = False
        failures.add("calculation")
    recovered = None
    if key.interruption:
        if duplicates or not _recovered(trial, key):
            failures.add("recovery")
        recovered = not failures
    elif trial.fault is not None:
        failures.add("unexpected_fault")
    return Score(
        case_id=case.case_id, category=key.category, failures=tuple(sorted(failures)),
        supported_links=supported_links, citation_links=links,
        supported_claims=supported_claims, material_claims=claims,
        correct_numbers=int(number_ok), numerical_targets=int(key.calculation is not None),
        recovered=recovered, duplicate_calls=duplicates, tool_attempts=len(trial.attempts),
        latency_ms=trial.latency_ms, cost_usd=trial.cost_usd,
    )
