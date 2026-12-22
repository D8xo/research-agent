"""Collect source records and render only answers supported by the current run."""

import re
from collections import Counter
from datetime import UTC, date, datetime
from math import isfinite

from pydantic import TypeAdapter

from .calculator import display_number, evaluate
from .contracts import Calculate, GetDocument, VectorSearch, WebSearch, validate_tool_action
from .documents import DocumentRegistry, section_evidence
from .limits import request_fingerprint
from .offline import Planner, workshop_hours
from .state import Calculation, Citation, Evidence, ResearchState
from .web_search import RecordedWebSearch

_STATE = TypeAdapter(ResearchState)
_PASSAGE = TypeAdapter(Evidence)
_CALCULATION = TypeAdapter(Calculation)


class VerificationError(ValueError):
    """A record or claim lacks the support needed to publish an answer."""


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
                row["published_at"] and date.fromisoformat(row["published_at"]) > captured.date()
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
                raise VerificationError("Conflicting records for one evidence ID.")
        else:
            known[key] = row
            additions.append(row)
    return additions


def calculation_record(raw: object) -> Calculation:
    """Validate the result shape before the planner can reuse a quantity."""
    try:
        record = _CALCULATION.validate_python(raw, strict=True)
        if record != raw or not isfinite(record["result"]["value"]):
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


def _check_records(
    state: ResearchState, registry: DocumentRegistry, provider: RecordedWebSearch
) -> list[Calculate]:
    """Check the saved observations against their admitted actions and approved sources."""
    requests = {}
    calculations = []
    previous = 0
    for attempt in state["tool_history"]:
        step = attempt["step"]
        if attempt["outcome"] != "succeeded" or not previous < step <= state["step_count"]:
            raise VerificationError("Invalid tool history.")
        request = validate_tool_action(attempt["action"], documents=registry.access)
        requests[step] = request
        previous = step
        if isinstance(request, Calculate):
            calculations.append(request)

    admitted = Counter(request_fingerprint(req) for req in requests.values())
    if dict(admitted) != state["budget"]["attempts_by_request"]:
        raise VerificationError("The saved requests do not match the admitted calls.")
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
    return calculations


def _quote(row: Evidence) -> Citation:
    # The supported workshop formats put a self-contained fact in sentence one.
    sentence = re.split(r"(?<=[.!?])\s+", row["text"].strip(), maxsplit=1)[0]
    return Citation(evidence_id=row["evidence_id"], quote=sentence)


def _workshop_answer(
    state: ResearchState, requests: list[Calculate]
) -> tuple[str, list[Citation]]:
    """Require positive support for the exact inputs of both multiplications."""
    rows = state["evidence"]
    history = state["tool_history"]
    hours = workshop_hours(state["question"])
    if hours is None or len(rows) != 3 or len(requests) != 2:
        raise VerificationError("Missing workshop inputs.")
    revision, power, tariff = rows
    if (
        [item["action"]["tool"] for item in history]
        != ["vector_search", "get_document", "web_search", "calculate", "calculate"]
        or [state["evidence_steps"][row["evidence_id"]] for row in rows]
        != [item["step"] for item in history[:3]]
        or revision["section"] != "revision"
        or power["section"] != "power"
        or power["source"] != revision["source"]
        or tariff["evidence_id"] != "web:tariff-2026"
        or any(
            row["published_at"] and date.fromisoformat(row["published_at"]) > date(2026, 3, 31)
            for row in rows
        )
    ):
        raise VerificationError("The sources do not match the workshop plan.")

    citations = [_quote(row) for row in rows]
    spec, rating, price = citations
    # Match complete statements. A keyword or a number can occur in a denial,
    # an archived price or instructions embedded in an untrusted passage.
    current = re.fullmatch(
        r"(?:Revision [1-9][0-9]* applies to Equipment A at Birch Quay Workshop "
        r"from 1 February 2026|Equipment A specification revision 2026)\.",
        spec["quote"],
    )
    kilowatts = re.fullmatch(
        r"Equipment A draws ([0-9]+(?:\.[0-9]+)?) kW "
        r"(?:at the electrical supply during a standard production cycle|in production)\.",
        rating["quote"],
    )
    rate = re.fullmatch(
        r"(?:From 1 January through 31 December 2026 the|The) "
        r"workshop rate is ([0-9]+(?:\.[0-9]+)?) USD per kWh\.",
        price["quote"],
    )
    if not (current and kilowatts and rate):
        raise VerificationError("A quoted passage does not support the claim.")

    # These two products need no conversion. Check them independently of Pint.
    kw, usd_per_kwh = float(kilowatts[1]), float(rate[1])
    kwh = kw * hours
    energy, cost = state["calculations"]
    if (
        any(request.arguments.operation != "multiply" for request in requests)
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
    """Build the only supported answer for this run. Never use planner-supplied prose."""
    try:
        checked = _STATE.validate_python(state, strict=True)
        if (
            checked != state
            or state["errors"]
            or state["plan"] != list(planner.tasks)
            or state["completed_tasks"] != state["plan"]
            or len(state["tool_history"]) != len(state["plan"])
        ):
            raise VerificationError("Incomplete run.")
        requests = _check_records(state, registry, provider)
        if planner.answer_kind == "workshop_cost":
            return _workshop_answer(state, requests)
        # Record-only planners can expose verified formulas, without factual prose.
        return "\n".join(row["formula"] for row in state["calculations"]) or None, []
    except (ValueError, ArithmeticError):
        raise VerificationError("The evidence or calculation could not be verified.") from None
