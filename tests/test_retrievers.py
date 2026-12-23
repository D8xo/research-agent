"""Synthetic checks for both study adapters. No model, recordings or case files."""

import json

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from benchmarks.retrievers import Lexical, Semantic
from research_agent.contracts import InvalidToolCall
from research_agent.documents import DocumentRegistry
from research_agent.vector_search import TfidfIndex, vector_search


def registry(ids="dbca", *, title="Field notes", section="first_page", text="Red kite."):
    return DocumentRegistry(json.dumps([
        {
            "document_id": source, "title": title, "published_at": "2025-01-01",
            "sections": [{"section_id": section, "text": text}],
        }
        for source in ids
    ]).encode())


def test_same_text_as_production_one_batch_and_uncached_queries(monkeypatch):
    production, batches = [], []
    original = TfidfVectorizer.fit_transform

    def observe(self, texts):
        production.extend(texts)
        return original(self, texts)

    def encode(texts):
        batches.append(texts.copy())
        return np.ones((len(texts), 8), dtype=np.float64)

    docs = registry("ba", text="Red kite.\nSecond line.")
    monkeypatch.setattr(TfidfVectorizer, "fit_transform", observe)
    Lexical(docs)
    dense = Semantic(docs, encode)
    dense.search("  Red kite?  ")
    dense.search("  Red kite?  ")
    assert production == ["Field notes first page Red kite.\nSecond line."] * 2
    assert batches == [production, ["Red kite?"], ["Red kite?"]]
    assert dense.index_bytes == 2 * 8 * 4


def test_ties_and_top_three_match_production_and_buffer_accounting():
    docs = registry()
    lexical = Lexical(docs)
    dense = Semantic(docs, lambda texts: np.ones((len(texts), 4)))
    index = TfidfIndex(docs)
    action = {"kind": "tool", "tool": "vector_search", "arguments": {"query": "kite", "limit": 3}}
    hits = vector_search(action, index=index)
    expected = tuple(hit["evidence"]["source"] for hit in hits)
    assert lexical.search("kite") == dense.search("kite") == expected == ("a", "b", "c")
    matrix = index._matrix
    assert lexical.index_bytes == sum(buffer.nbytes for buffer in (
        matrix.data, matrix.indices, matrix.indptr, index._vectorizer.idf_,
    ))


def test_cosine_orders_by_direction_and_excludes_zero_and_negative_similarity():
    vectors = iter([
        [[100, 100], [1, 0], [0, 1], [-1, 0]],
        [[1, 0]],
    ])
    assert Semantic(registry(), lambda _: next(vectors)).search("probe") == ("b", "d")


def test_empty_vocabulary_unknown_query_and_no_positive_dense_hit_are_unpadded():
    empty = Lexical(registry(title="the", section="and", text="..."))
    assert empty.index_bytes == 0 and empty.search("kite") == ()
    assert Lexical(registry()).search("penguin") == ()
    vectors = iter([[[0, 1], [-1, 0]], [[1, 0]]])
    assert Semantic(registry("ab"), lambda _: next(vectors)).search("probe") == ()


@pytest.mark.parametrize("query", ["  ", "line\nbreak", "x" * 501, None])
def test_invalid_query_never_reaches_encoder(query):
    batches = []

    def encode(texts):
        batches.append(len(texts))
        return np.ones((len(texts), 2))

    docs = registry()
    for retriever in (Lexical(docs), Semantic(docs, encode)):
        with pytest.raises(InvalidToolCall):
            retriever.search(query)
    assert batches == [4]


@pytest.mark.parametrize("bad", [
    [1, 2], [[]], [[1], [2]], [[0, 0]], [[np.nan]], [[np.inf]], [[1e100]], [["1"]],
])
def test_bad_embeddings_rejected_for_passages_and_queries(bad):
    docs = registry("a")
    with pytest.raises(ValueError):
        Semantic(docs, lambda _: bad)
    vectors = iter([[[1, 0]], bad])
    with pytest.raises(ValueError):
        Semantic(docs, lambda _: next(vectors)).search("probe")


def test_query_dimension_must_match_passages():
    vectors = iter([[[1, 0]], [[1, 2, 3]]])
    with pytest.raises(ValueError, match="dimensions"):
        Semantic(registry("a"), lambda _: next(vectors)).search("probe")


def test_multi_section_documents_are_outside_the_paired_protocol():
    docs = DocumentRegistry(json.dumps([{
        "document_id": "a", "title": "Field notes", "published_at": "2025-01-01",
        "sections": [{"section_id": key, "text": "Red kite."} for key in ("first", "last")],
    }]).encode())
    with pytest.raises(ValueError):
        Lexical(docs)
    with pytest.raises(ValueError):
        Semantic(docs, lambda _: pytest.fail("Should fail before encoding"))
