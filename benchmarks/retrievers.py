"""Paired local retrievers for the development study. Neither receives relevance labels."""

from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from research_agent.contracts import VectorSearch, validate_tool_action
from research_agent.documents import DocumentRegistry, section_evidence
from research_agent.vector_search import TfidfIndex, vector_search


def _request(question: str) -> dict:
    return {
        "kind": "tool", "tool": "vector_search",
        "arguments": {"query": question, "limit": 3},
    }


def _check_sections(registry: DocumentRegistry) -> None:
    if any(len(doc.sections) != 1 for doc in registry.documents.values()):
        raise ValueError("Each study source must contain exactly one passage.")


class Lexical:
    """Keep query validation, scoring and tie breaking on the production path."""

    def __init__(self, registry: DocumentRegistry):
        _check_sections(registry)
        self._index = TfidfIndex(registry)

    def search(self, question: str) -> tuple[str, ...]:
        hits = vector_search(_request(question), index=self._index)
        return tuple(hit["evidence"]["source"] for hit in hits)

    @property
    def index_bytes(self) -> int:
        # Inspect the production buffers only for measurement. Exclude vocabulary metadata.
        matrix = self._index._matrix
        if matrix is None:
            return 0
        return (
            matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            + self._index._vectorizer.idf_.nbytes
        )


class Semantic:
    """Encode the same passages in one batch and each validated query independently."""

    def __init__(self, registry: DocumentRegistry, encode: Callable[[list[str]], np.ndarray]):
        _check_sections(registry)
        self._encode = encode
        self._documents = registry.documents
        self._ids = tuple(self._documents)
        texts = [
            f"{doc.title} {section.section_id.replace('_', ' ')} {section.text}"
            for doc in registry.documents.values()
            for section in doc.sections
        ]
        self._matrix = self._vectors(texts)

    def _vectors(self, texts: list[str]) -> np.ndarray:
        rows = len(texts)
        raw = np.asarray(self._encode(texts))
        if (
            raw.ndim != 2 or raw.shape[0] != rows or not raw.shape[1]
            or raw.dtype.kind not in "fiu"
        ):
            raise ValueError("Expected one numeric embedding per text.")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            matrix = np.array(raw, dtype=np.float32, copy=True, order="C")
            norms = np.linalg.norm(matrix, axis=1)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Embedding norms must be finite and positive.")
        return matrix

    def search(self, question: str) -> tuple[str, ...]:
        request = validate_tool_action(_request(question))
        assert isinstance(request, VectorSearch)
        query = self._vectors([request.arguments.query])
        if query.shape[1] != self._matrix.shape[1]:
            raise ValueError("Query and passage embedding dimensions must match.")
        scores = cosine_similarity(query, self._matrix)[0]
        # One section per source makes the source ID a unique tie breaker.
        ranked = sorted(
            (-score, source) for score, source in zip(scores, self._ids, strict=True) if score > 0
        )
        # Match the evidence construction included in the production query timer.
        retrieved_at = datetime.now(UTC).isoformat()
        hits = []
        for _, source in ranked[:request.arguments.limit]:
            doc = self._documents[source]
            evidence = section_evidence(doc, doc.sections[0], retrieved_at=retrieved_at)
            hits.append(evidence["source"])
        return tuple(hits)

    @property
    def index_bytes(self) -> int:
        return self._matrix.nbytes
