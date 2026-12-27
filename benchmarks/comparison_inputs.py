"""Build isolated offline tools and bind the conditions shared by a comparison."""

import json
from hashlib import sha256

from research_agent import limits
from research_agent.documents import DocumentRegistry
from research_agent.web_search import RecordedWebSearch

from .development import DevelopmentInput, Snapshot
from .rubric import Interruption

TOOLS = ("web_search", "vector_search", "get_document", "calculate")
TRIALS = 1
SCORING_VERSION = "development-v1"
_WEB_LIMIT = 5


def settings() -> dict:
    """Return a fresh description of the comparison conditions for every arm."""
    return {
        "trials": TRIALS,
        "tools": list(TOOLS),
        "retrieval": "tfidf-cosine",
        "model": "deterministic-offline",
        "scoring": SCORING_VERSION,
        "web": {"mode": "recorded", "limit": _WEB_LIMIT, "elapsed_seconds": 0.0},
        "limits": {
            "steps": limits.MAX_STEPS,
            "tool_attempts": limits.MAX_TOOL_ATTEMPTS,
            "retries": limits.MAX_RETRIES,
            "no_progress": limits.MAX_NO_PROGRESS,
            "active_seconds": limits.MAX_ACTIVE_SECONDS,
            "web_timeout_seconds": limits.WEB_TIMEOUT_SECONDS,
        },
    }


def _checked(case: DevelopmentInput) -> DevelopmentInput:
    if type(case) is not DevelopmentInput:
        raise ValueError("Expected a development input.")
    # Nested snapshot lists are mutable. Revalidate the data at the point of use.
    case = DevelopmentInput.model_validate(case.model_dump(warnings=False), strict=True)
    if not any(source.kind == "local" for source in case.sources):
        raise ValueError("This comparison requires a local snapshot.")
    if len({source.source_id for source in case.sources}) != len(case.sources):
        raise ValueError("Duplicate comparison source ID.")
    for source in case.sources:
        if source.captured_on > case.as_of or (
            source.published_on and source.published_on > source.captured_on
        ):
            raise ValueError("Inconsistent comparison source dates.")
    return case


def document_record(source: Snapshot) -> dict:
    """Map one local snapshot to the registry's document format."""
    _, marker, suffix = source.locator.partition("#")
    return {
        "document_id": source.source_id,
        "title": source.title,
        "published_at": (source.published_on or source.captured_on).isoformat(),
        "sections": [{
            "section_id": suffix.lower() if marker else "passage", "text": source.text,
        }],
    }


def web_record(source: Snapshot) -> dict:
    """Map one web snapshot to the recorded search's source format."""
    return {
        "source_id": source.source_id, "title": source.title, "url": source.locator,
        "text": source.text,
        "published_at": source.published_on.isoformat() if source.published_on else None,
        "retrieved_at": f"{source.captured_on.isoformat()}T00:00:00Z",
    }


def resources(case: DevelopmentInput) -> tuple[DocumentRegistry, RecordedWebSearch]:
    """Prepare one independent pair of tools using only the supplied snapshots."""
    case = _checked(case)
    documents = [document_record(s) for s in case.sources if s.kind == "local"]
    sources = [web_record(s) for s in case.sources if s.kind == "web"]
    response = {
        "query": case.question, "elapsed_seconds": 0.0,
        "source_ids": [row["source_id"] for row in sources[:_WEB_LIMIT]],
    }
    return (
        DocumentRegistry(json.dumps(documents).encode()),
        RecordedWebSearch(json.dumps({"sources": sources, "responses": [response]}).encode()),
    )


def fingerprint(case: DevelopmentInput, fault: Interruption | None) -> str:
    """Bind the ordered inputs and schedule. Arm names and answer keys stay outside."""
    if fault is not None:
        if type(fault) is not Interruption:
            raise ValueError("Expected an interruption schedule.")
        fault = Interruption.model_validate(fault.model_dump(warnings=False), strict=True)
    payload = {
        "input": _checked(case).model_dump(mode="json"),
        "fault": fault.model_dump(mode="json") if fault is not None else None,
        "settings": settings(),
    }
    # Sorting object keys keeps source arrays in their original replay order.
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode()).hexdigest()
