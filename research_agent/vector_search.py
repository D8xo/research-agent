"""In-memory TF-IDF search over the sections of one approved registry."""

from datetime import UTC, datetime
from heapq import nsmallest
from typing import TypedDict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .contracts import InvalidToolCall, SearchArgs, VectorSearch, validate_tool_action
from .documents import DocumentRegistry, section_evidence
from .state import Evidence


class SearchHit(TypedDict):
    score: float
    evidence: Evidence


def fit_tfidf(texts: list[str]):
    """Return a vectorizer and matrix, or no matrix when no text has a searchable word."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        # Keep decimal measurements such as 2.5 and single-letter units.
        token_pattern=r"(?u)\b(?:\d+(?:\.\d+)+|\w+)\b",
    )
    # Even nonempty texts can contain only punctuation and stop words.
    analyze = vectorizer.build_analyzer()
    matrix = vectorizer.fit_transform(texts) if any(map(analyze, texts)) else None
    return vectorizer, matrix


class TfidfIndex:
    """Build once per approved snapshot. Rebuild when documents or permissions change."""

    def __init__(self, registry: DocumentRegistry):
        self._passages = tuple(
            (doc, section)
            for doc in registry.documents.values()
            for section in doc.sections
        )
        texts = [
            f"{doc.title} {section.section_id.replace('_', ' ')} {section.text}"
            for doc, section in self._passages
        ]
        self._vectorizer, self._matrix = fit_tfidf(texts)

    def _search(self, args: SearchArgs) -> list[SearchHit]:
        if self._matrix is None:
            return []

        query = self._vectorizer.transform([args.query])
        if query.nnz == 0:
            return []

        scores = cosine_similarity(query, self._matrix, dense_output=False).tocsr()

        def rank_key(match: tuple[int, float]) -> tuple[float, str, str]:
            row, score = match
            doc, section = self._passages[row]
            return -score, doc.document_id, section.section_id

        matches = zip(scores.indices, scores.data, strict=True)
        best = nsmallest(args.limit, matches, key=rank_key)
        retrieved_at = datetime.now(UTC).isoformat()
        return [
            SearchHit(
                score=min(1.0, float(score)),
                evidence=section_evidence(*self._passages[row], retrieved_at=retrieved_at),
            )
            for row, score in best
            if score > 0
        ]


def vector_search(action: object, *, index: TfidfIndex) -> list[SearchHit]:
    """Find matching sections without allowing the request to select a collection."""
    request = validate_tool_action(action)
    if not isinstance(request, VectorSearch):
        raise InvalidToolCall("Expected a vector_search request.")
    return index._search(request.arguments)
