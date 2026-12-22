"""Exact lookup of approved local passages. Requests never supply a file path."""

import json
import stat
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .contracts import (
    DocumentAccess,
    GetDocument,
    Identifier,
    InvalidToolCall,
    validate_tool_action,
)
from .state import Evidence

# Require nonblank text without stripping or normalizing the original passage.
Text = Annotated[str, Field(pattern=r"\S")]
_SAMPLE = Path(__file__).with_name("sample_documents.json")


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    section_id: Identifier
    text: Text


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: Identifier
    title: Text
    published_at: date
    sections: tuple[Section, ...] = Field(min_length=1)


_COLLECTION = TypeAdapter(tuple[Document, ...])


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON field.")
        fields[key] = value
    return fields


class DocumentRegistry:
    """A validated snapshot of the documents approved by the application."""

    def __init__(self, data: bytes):
        try:
            # Reject repeated JSON keys before the schema parser can overwrite them.
            json.loads(data, object_pairs_hook=_unique_fields)
            documents = _COLLECTION.validate_json(data, strict=True)
        except (ValueError, RecursionError):
            raise ValueError("Invalid document collection.") from None

        if not documents:
            raise ValueError("Empty document collection.")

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
    info = _SAMPLE.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Expected an ordinary, unlinked sample collection.")
    return DocumentRegistry(_SAMPLE.read_bytes())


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
