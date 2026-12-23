"""Build paired, date-filtered retrieval inputs from reviewed development snapshots."""

import json
from dataclasses import dataclass

from research_agent.documents import DocumentRegistry

from .development import Snapshot, load_development
from .rubric import CASE_IDS, load_rubric, validate_rubric


@dataclass(frozen=True, slots=True)
class Trial:
    case_id: str
    question: str
    registry: DocumentRegistry
    required: frozenset[str]


def _document(source: Snapshot) -> dict:
    _, _, section = source.locator.partition("#")
    if not section:
        raise ValueError("Expected a local snapshot with a section ID.")
    return {
        "document_id": source.source_id,
        "title": source.title,
        "published_at": (source.published_on or source.captured_on).isoformat(),
        "sections": [{"section_id": section.lower(), "text": source.text}],
    }


def load_trials() -> tuple[Trial, ...]:
    """Use the same pool for every query, excluding snapshots captured after its cutoff."""
    cases = tuple(load_development(case_id) for case_id in CASE_IDS)
    pool = {}
    for case in cases:
        for source in case.sources:
            if source.source_id in pool:
                raise ValueError("Expected globally unique development source IDs.")
            pool[source.source_id] = source

    # Only approved local snapshots contribute index content. The key determines
    # query eligibility and evaluation labels, never document selection or order.
    local = tuple(source for source in pool.values() if source.kind == "local")
    trials = []
    for case in cases:
        key = load_rubric(case.case_id)
        validate_rubric(case, key)
        required = frozenset(
            ref for point in key.points for ref in point.sources if pool[ref].kind == "local"
        )
        if not required:
            continue
        docs = [_document(source) for source in local if source.captured_on <= case.as_of]
        registry = DocumentRegistry(json.dumps(docs).encode("utf-8"))
        trials.append(Trial(case.case_id, case.question, registry, required))
    return tuple(trials)
