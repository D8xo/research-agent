"""Exact lookup of approved local passages. Requests never supply a file path."""

from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ._samples import Text, Title, parse_sample, read_sample
from .contracts import (
    DocumentAccess,
    GetDocument,
    Identifier,
    InvalidToolCall,
    validate_tool_action,
)
from .state import Evidence

_SAMPLE = Path(__file__).with_name("sample_documents.json")


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    section_id: Identifier
    text: Text


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: Identifier
    title: Title
    published_at: date
    sections: tuple[Section, ...] = Field(min_length=1, max_length=64)


_COLLECTION = TypeAdapter(Annotated[tuple[Document, ...], Field(max_length=1024)])


class DocumentRegistry:
    """A validated snapshot of the documents approved by the application."""

    def __init__(self, data: bytes, *, allow_empty: bool = False):
        """Only an isolated test case without local sources may allow an empty collection."""
        try:
            documents = parse_sample(data, _COLLECTION)
        except (ValueError, RecursionError):
            raise ValueError("Invalid document collection.") from None

        if not documents and not allow_empty:
            raise ValueError("Empty document collection.")
        # The index repeats each document title once per section.
        if sum(len(doc.sections) for doc in documents) > 4096:
            raise ValueError("Too many sections in the document collection.")

        by_id = {}
        access = {}
        for doc in documents:
            if doc.document_id in by_id:
                raise ValueError("Duplicate document ID.")
            sections = frozenset(section.section_id for section in doc.sections)
            if len(sections) != len(doc.sections):
                raise ValueError("Duplicate section ID within a document.")
            by_id[doc.document_id] = doc
            access[doc.document_id] = sections

        self._documents = MappingProxyType(by_id)
        self._access = MappingProxyType(access)

    @property
    def documents(self) -> Mapping[str, Document]:
        return self._documents

    @property
    def access(self) -> DocumentAccess:
        return self._access


def load_sample_registry() -> DocumentRegistry:
    """Load only the bundled fictional collection, independent of the current directory."""
    return DocumentRegistry(read_sample(_SAMPLE))


def section_evidence(doc: Document, section: Section, *, retrieved_at: str) -> Evidence:
    """Give exact lookups and search hits the same passage text and citation ID."""
    return Evidence(
        evidence_id=f"local:{doc.document_id}:{section.section_id}",
        source=doc.document_id,
        title=doc.title,
        section=section.section_id,
        text=section.text,
        published_at=doc.published_at.isoformat(),
        retrieved_at=retrieved_at,
    )


def get_document(action: object, *, registry: DocumentRegistry) -> list[Evidence]:
    """Return one fresh evidence record per requested section, in source order."""
    # Recheck access even if a different registry admitted the request earlier.
    request = validate_tool_action(action, documents=registry.access)
    if not isinstance(request, GetDocument):
        raise InvalidToolCall("Expected a get_document request.")

    args = request.arguments
    doc = registry.documents[args.document_id]
    retrieved_at = datetime.now(UTC).isoformat()
    return [
        section_evidence(doc, section, retrieved_at=retrieved_at)
        for section in doc.sections
        if args.section_id is None or section.section_id == args.section_id
    ]
