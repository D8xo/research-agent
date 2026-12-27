"""Collect source records and render only answers supported by the current run."""

from collections import Counter
from datetime import UTC, date, datetime
from math import isfinite

from pydantic import TypeAdapter

from .calculator import display_number, evaluate
from .contracts import (
    Calculate, GetDocument, ToolRequest, VectorSearch, WebSearch, validate_finish,
    validate_tool_action,
)
from .documents import DocumentRegistry, section_evidence
from .limits import (
    MAX_RETRIES, MAX_STEPS, MAX_TOOL_ATTEMPTS, request_fingerprint, web_timeout_error,
)
from .offline import TARIFF_LIMIT, TARIFF_QUERY, Planner, workshop_hours
from .state import Calculation, Citation, Evidence, ResearchState
from .uncertainty import first_statement, power_kw, tariff_rate, workshop_issue
from .web_search import RecordedWebSearch

_STATE = TypeAdapter(ResearchState)
_PASSAGE = TypeAdapter(Evidence)
_CALCULATION = TypeAdapter(Calculation)


class VerificationError(ValueError):
    """A record or claim lacks the support needed to publish an answer."""


class ConflictingEvidence(VerificationError):
    """One ID was used for different observations."""


def new_passages(existing: list[Evidence], incoming: list[Evidence]) -> list[Evidence]:
    """Keep the first observation. The same ID must always name the same passage."""
    known = {row["evidence_id"]: row for row in existing}
    additions = []
    for item in incoming:
        try:
            row = _PASSAGE.validate_python(item, strict=True)
            if row != item or not row["text"].strip() or not row["evidence_id"]:
                raise ValueError
            captured = datetime.fromisoformat(row["retrieved_at"])
            if captured.tzinfo != UTC or (
                row["published_at"] is not None
                and date.fromisoformat(row["published_at"]) > captured.date()
            ):
                raise ValueError
        except ValueError:
            raise VerificationError("Invalid evidence record.") from None
        key = row["evidence_id"]
        if key in known:
            first = known[key]
            # Local search and exact lookup have different retrieval times.
            if first["section"] is not None:
                first = first | {"retrieved_at": row["retrieved_at"]}
            if row != first:
                raise ConflictingEvidence("Conflicting records for one evidence ID.")
        else:
            known[key] = row
            additions.append(row)
    return additions


def calculation_record(raw: object, request: Calculate) -> Calculation:
    """Check the complete computation before the planner can reuse a quantity."""
    try:
        record = _CALCULATION.validate_python(raw, strict=True)
        if record != raw or not isfinite(record["result"]["value"]) or (
            record != evaluate(request.arguments)
        ):
            raise ValueError
    except (ValueError, ArithmeticError):
        raise VerificationError("Invalid calculation record.") from None
    return record


def _matches_local(
    row: Evidence, request: VectorSearch | GetDocument, registry: DocumentRegistry
) -> bool:
    doc = registry.documents.get(row["source"])
    if doc is None:
        return False
    if isinstance(request, GetDocument):
        args = request.arguments
        if doc.document_id != args.document_id or args.section_id not in (None, row["section"]):
            return False
    return any(
        row == section_evidence(doc, section, retrieved_at=row["retrieved_at"])
        for section in doc.sections if section.section_id == row["section"]
    )


def collect_passages(
    existing: list[Evidence], incoming: list[Evidence], request: ToolRequest,
    registry: DocumentRegistry, provider: RecordedWebSearch,
) -> list[Evidence]:
    """Check this entire tool response before exposing any part of it to the planner."""
    if isinstance(request, GetDocument):
        args = request.arguments
        doc = registry.documents[args.document_id]
        expected = [args.section_id] if args.section_id else [s.section_id for s in doc.sections]
        if len(incoming) != len(expected):
            raise VerificationError("Incomplete document lookup.")
    elif isinstance(request, (VectorSearch, WebSearch)):
        if len(incoming) > request.arguments.limit:
            raise VerificationError("Search result exceeded its limit.")
    else:
        raise VerificationError("Expected a retrieval request.")

    additions = new_passages(existing, incoming)
    if isinstance(request, WebSearch):
        valid = provider.matches_response(request.arguments, incoming)
    else:
        valid = all(_matches_local(row, request, registry) for row in incoming)
        if isinstance(request, GetDocument):
            valid = valid and [row["section"] for row in incoming] == expected
        else:
            valid = valid and len({row["evidence_id"] for row in incoming}) == len(incoming)
    if not valid:
        raise VerificationError("Tool results do not match the approved sources.")
    return additions


def _check_records(
    state: ResearchState, registry: DocumentRegistry, provider: RecordedWebSearch
) -> dict[int, ToolRequest]:
    """Count every admission. Only successful calls can support a claim."""
    requests: dict[int, ToolRequest] = {}
    admitted = Counter()
    timeouts = []
    retry = None
    previous = 0
    for attempt in state["tool_history"]:
        step = attempt["step"]
        action = attempt["action"]
        if not previous < step <= state["step_count"]:
            raise VerificationError("Invalid tool history.")
        if retry is not None and (step != previous + 1 or action != retry):
            raise VerificationError("A retry must repeat the same request immediately.")
        request = validate_tool_action(action, documents=registry.access)
        admitted[request_fingerprint(request)] += 1
        previous = step
        if attempt["outcome"] == "failed":
            if not isinstance(request, WebSearch):
                raise VerificationError("Only a timed-out web search can be retried.")
            timeouts.append(web_timeout_error(step))
            retry = action
        else:
            requests[step] = request
            retry = None

    if (
        retry is not None
        or timeouts != state["errors"]
        or len(requests) != len(state["plan"])
        or len(state["tool_history"]) > MAX_TOOL_ATTEMPTS
        or any(count > 1 + MAX_RETRIES for count in admitted.values())
        or dict(admitted) != state["budget"]["attempts_by_request"]
    ):
        raise VerificationError("The saved requests do not match the admitted calls.")
    _check_outputs(state, requests, registry, provider)
    return requests


def _check_outputs(
    state: ResearchState, requests: dict[int, ToolRequest],
    registry: DocumentRegistry, provider: RecordedWebSearch,
) -> None:
    """Match every stored calculation and passage to the successful call that made it."""
    calculations = [req for req in requests.values() if isinstance(req, Calculate)]
    if len(calculations) != len(state["calculations"]):
        raise VerificationError("Missing or extra calculation.")
    for request, record in zip(calculations, state["calculations"], strict=True):
        if evaluate(request.arguments) != record:
            raise VerificationError("Calculation differs from the recorded request.")

    rows = state["evidence"]
    origins = state["evidence_steps"]
    if len(rows) != len(origins) or len(new_passages([], rows)) != len(rows):
        raise VerificationError("Missing or duplicate evidence.")
    for row in rows:
        origin = origins.get(row["evidence_id"])
        request = requests.get(origin)
        if isinstance(request, WebSearch):
            valid = provider.supports(request.arguments, row)
        elif isinstance(request, (VectorSearch, GetDocument)):
            valid = _matches_local(row, request, registry)
        else:
            valid = False
        if not valid:
            raise VerificationError("A passage does not match its recorded source.")


def _check_cited_records(
    state: ResearchState, planner: Planner, registry: DocumentRegistry,
    provider: RecordedWebSearch,
) -> None:
    """Every failed call and refused proposal leaves one error. Failures support nothing."""
    errors = {row["step"]: row for row in state["errors"]}
    steps = [row["step"] for row in state["errors"]]
    if (
        len(errors) != len(steps) or steps != sorted(steps)
        or any(not 1 <= step <= state["step_count"] for step in steps)
    ):
        raise VerificationError("Invalid error history.")

    requests: dict[int, ToolRequest] = {}
    admitted = Counter()
    retry = None
    previous = 0
    for attempt in state["tool_history"]:
        step = attempt["step"]
        action = attempt["action"]
        if not previous < step <= state["step_count"]:
            raise VerificationError("Invalid tool history.")
        if retry is not None and (step != previous + 1 or action != retry):
            raise VerificationError("A retry must repeat the same request immediately.")
        request = validate_tool_action(action, documents=registry.access)
        key = request_fingerprint(request)
        admitted[key] += 1
        previous = step
        retry = None
        error = errors.pop(step, None)
        if attempt["outcome"] == "succeeded":
            if error is not None:
                raise VerificationError("A successful call cannot have an error.")
            requests[step] = request
        elif error is None:
            raise VerificationError("A failed call has no recorded error.")
        elif error["retryable"] and planner.retry_web_timeouts and isinstance(request, WebSearch):
            if error != web_timeout_error(step):
                raise VerificationError("Invalid timeout record.")
            if admitted[key] <= MAX_RETRIES:
                retry = action

    if (
        retry is not None
        or any(row["retryable"] for row in errors.values())  # Refused proposals remain.
        or state["completed_tasks"] != [request.tool for request in requests.values()]
        or len(state["tool_history"]) > MAX_TOOL_ATTEMPTS
        or any(count > 1 + MAX_RETRIES for count in admitted.values())
        or dict(admitted) != state["budget"]["attempts_by_request"]
    ):
        raise VerificationError("The saved requests do not match the admitted calls.")
    _check_outputs(state, requests, registry, provider)


def _cited_answer(state: ResearchState) -> tuple[str, list[Citation]]:
    """Structural support only. Whether a passage entails a claim is judged elsewhere."""
    rows = {row["evidence_id"]: row for row in state["evidence"]}
    outcome = state.get("outcome")
    claims = state.get("claims")
    finish = validate_finish(
        {"kind": "finish", "outcome": outcome, "claims": claims}, rows.keys()
    )
    if finish["claims"] != claims:
        raise VerificationError("Claims were not stored in their validated form.")

    cited = list(dict.fromkeys(key for claim in claims for key in claim["citations"]))
    lines = [] if outcome == "answer" else ["The collected evidence does not support an answer."]
    lines += [
        " ".join([claim["text"], *(f"[{key}]" for key in claim["citations"])]) for claim in claims
    ]
    if cited:
        lines += ["", "Sources"]
        # A title may contain line breaks. Keep each source on its own single line.
        lines += [f"[{key}] {' '.join(rows[key]['title'].split())} ({rows[key]['source']})"
                  for key in cited]
    return "\n".join(lines), [
        Citation(evidence_id=key, quote=rows[key]["text"]) for key in cited
    ]


def check_tariff_results(
    search: WebSearch, rows: list[Evidence], provider: RecordedWebSearch
) -> None:
    """A partial or altered response cannot rule out a conflicting tariff."""
    if (
        search.arguments.query != TARIFF_QUERY
        or search.arguments.limit != TARIFF_LIMIT
        or not provider.matches_response(search.arguments, rows)
    ):
        raise VerificationError("The workshop tariff search was incomplete.")


def _workshop_answer(
    state: ResearchState, requests: dict[int, ToolRequest],
    registry: DocumentRegistry, provider: RecordedWebSearch,
) -> tuple[str, list[Citation]]:
    """Require positive support for the exact inputs of both multiplications."""
    rows = state["evidence"]
    hours = workshop_hours(state["question"])
    if hours is None or len(rows) < 3 or workshop_issue(rows, registry.access):
        raise VerificationError("Missing or conflicting workshop inputs.")
    if [req.tool for req in requests.values()] != [
        "vector_search", "get_document", "web_search", "calculate", "calculate"
    ]:
        raise VerificationError("The calls do not match the workshop plan.")

    revision, power, *results = rows
    vector_step, lookup_step, search_step, *_ = requests
    search = requests[search_step]
    origins = [state["evidence_steps"][row["evidence_id"]] for row in rows]
    if not isinstance(search, WebSearch) or (
        origins != [vector_step, lookup_step] + [search_step] * len(results)
    ):
        raise VerificationError("The sources do not match the workshop plan.")
    check_tariff_results(search, results, provider)

    tariff = next(row for row in results if row["evidence_id"] == "web:tariff-2026")
    selected = [revision, power, tariff]
    citations = [
        Citation(evidence_id=row["evidence_id"], quote=first_statement(row)) for row in selected
    ]

    # These two products need no conversion. Check them independently of Pint.
    kw, usd_per_kwh = power_kw(power), tariff_rate(tariff)
    if kw is None or usd_per_kwh is None:
        raise VerificationError("A quoted passage does not support the claim.")
    kwh = kw * hours
    energy, cost = state["calculations"]
    if (
        any(
            req.arguments.operation != "multiply" for req in requests.values()
            if isinstance(req, Calculate)
        )
        or energy["inputs"] != [{"value": kw, "unit": "kW"}, {"value": hours, "unit": "h"}]
        or energy["result"] != {"value": kwh, "unit": "kWh"}
        or cost["inputs"] != [energy["result"], {"value": usd_per_kwh, "unit": "USD/kWh"}]
        or cost["result"] != {"value": kwh * usd_per_kwh, "unit": "USD"}
    ):
        raise VerificationError("The calculations do not use the supported inputs.")

    revision_ref, power_ref, rate_ref = [f"[{item['evidence_id']}]" for item in citations]
    duration = display_number(hours)
    amount = display_number(cost["result"]["value"])
    answer = "\n".join([
        f"Estimated metered cost for Equipment A over {duration} h at the quoted rate "
        f"is {amount} USD. {revision_ref} {power_ref} {rate_ref}",
        f"{energy['formula']} {power_ref}",
        f"{cost['formula']} {power_ref} {rate_ref}",
        "",
        "Sources",
        *(f"[{item['evidence_id']}] {item['quote']}" for item in citations),
        tariff["source"],
    ])
    return answer, citations


def checked_answer(
    state: ResearchState, planner: Planner, registry: DocumentRegistry, provider: RecordedWebSearch
) -> tuple[str | None, list[Citation]]:
    """Build the only supported answer for this run.

    Cited runs render the planner's bounded claims. Other runs never use planner prose.
    """
    try:
        checked = _STATE.validate_python(state, strict=True)
        if planner.answer_kind == "cited":
            if (
                checked != state
                or state["stop_reason"] is not None
                or state["step_count"] > MAX_STEPS
                or state["plan"]
            ):
                raise VerificationError("Incomplete run.")
            _check_cited_records(state, planner, registry, provider)
            return _cited_answer(state)
        if (
            checked != state
            or state["stop_reason"] is not None
            or (state["errors"] and not planner.retry_web_timeouts)
            or state["step_count"] > MAX_STEPS
            or state["plan"] != list(planner.tasks)
            or state["completed_tasks"] != state["plan"]
        ):
            raise VerificationError("Incomplete run.")
        requests = _check_records(state, registry, provider)
        if planner.answer_kind == "workshop_cost":
            return _workshop_answer(state, requests, registry, provider)
        # Record-only planners can expose verified formulas, without factual prose.
        return "\n".join(row["formula"] for row in state["calculations"]) or None, []
    except (ValueError, ArithmeticError):
        raise VerificationError("The evidence or calculation could not be verified.") from None
