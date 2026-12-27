"""Present one case's snapshots to the agent under neutral IDs.

Only the case input is read here. Answer keys and categories stay with the scorer,
and so does the mapping from neutral IDs back to the case's source IDs.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType

from research_agent.documents import DocumentRegistry
from research_agent.state import Evidence
from research_agent.web_search import RankedWebSearch

from .comparison_inputs import document_record, web_record
from .development import DevelopmentInput, Snapshot
from .final_set import FinalInput

_PREFIXES = {"local": "doc", "web": "page"}


@dataclass(frozen=True)
class CaseResources:
    """The tools for one case. `source_ids` is for scoring, never for the agent."""

    registry: DocumentRegistry
    provider: RankedWebSearch
    # Neutral document or page ID to the case's original source_id.
    source_ids: Mapping[str, str]

    def original_id(self, neutral_id: str) -> str:
        """Map a document ID, or the ID after `web:`, back to its source_id."""
        if neutral_id not in self.source_ids:
            raise ValueError("Unknown neutral ID for this case.")
        return self.source_ids[neutral_id]

    def source_id(self, evidence: Evidence) -> str:
        """Map a collected evidence row back to its source_id.

        This names the source only. The graph's verification checks the content.
        """
        section = evidence["section"]
        if section is None:
            kind, neutral_id = "web", evidence["evidence_id"].removeprefix("web:")
            expected = f"web:{neutral_id}"
        else:
            kind, neutral_id = "local", evidence["source"]
            expected = f"local:{neutral_id}:{section}"
        if (
            evidence["evidence_id"] != expected
            or not neutral_id.startswith(f"{_PREFIXES[kind]}-")
        ):
            raise ValueError("Unknown evidence for this case.")
        return self.original_id(neutral_id)


def _checked(case: DevelopmentInput) -> DevelopmentInput:
    if type(case) not in (DevelopmentInput, FinalInput):
        raise ValueError("Expected a development or final input.")
    # Nested snapshot lists are mutable. Revalidate the data at the point of use.
    case = type(case).model_validate(case.model_dump(warnings=False), strict=True)
    if len({source.source_id for source in case.sources}) != len(case.sources):
        raise ValueError("Duplicate case source ID.")
    for source in case.sources:
        if source.captured_on > case.as_of or (
            source.published_on and source.published_on > source.captured_on
        ):
            raise ValueError("Inconsistent case source dates.")
    return case


def _neutral_id(source: Snapshot) -> str:
    """Name a source by its content, so neither source_id nor list order can show through."""
    content = source.model_dump(mode="json", exclude={"source_id"})
    digest = sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    return f"{_PREFIXES[source.kind]}-{digest[:12]}"


def case_resources(case: DevelopmentInput) -> CaseResources:
    """Build fresh, isolated tools. The same case always gets the same neutral IDs."""
    case = _checked(case)
    named = {_neutral_id(source): source for source in case.sources}
    if len(named) != len(case.sources):
        raise ValueError("Identical sources in one case.")

    documents, pages = [], []
    # Catalog order follows the neutral IDs, not the order in the case file.
    for neutral_id, source in sorted(named.items()):
        if source.kind == "local":
            documents.append(document_record(source) | {"document_id": neutral_id})
        else:
            pages.append(web_record(source) | {"source_id": neutral_id})

    return CaseResources(
        registry=DocumentRegistry(json.dumps(documents).encode(), allow_empty=True),
        provider=RankedWebSearch(json.dumps(pages).encode()),
        source_ids=MappingProxyType({key: source.source_id for key, source in named.items()}),
    )
