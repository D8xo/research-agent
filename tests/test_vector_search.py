"""Offline checks for section ranking, provenance and index isolation."""

import json
from datetime import UTC, datetime
from math import log, sqrt
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from sklearn.feature_extraction.text import TfidfVectorizer

from research_agent import ResearchState, create_initial_state
from research_agent.contracts import InvalidToolCall
from research_agent.documents import DocumentRegistry, get_document, load_sample_registry
from research_agent.limits import run_step
from research_agent.vector_search import TfidfIndex, vector_search


def search(query, **kwargs):
    return {"kind": "tool", "tool": "vector_search", "arguments": {"query": query, **kwargs}}


def document(doc_id, text, *, title="The", section="and"):
    return {
        "document_id": doc_id,
        "title": title,
        "published_at": "2026-01-01",
        "sections": [{"section_id": section, "text": text}],
    }


def build(*docs):
    return TfidfIndex(DocumentRegistry(json.dumps(docs).encode()))


@pytest.fixture(scope="module")
def registry():
    return load_sample_registry()


@pytest.fixture(scope="module")
def index(registry):
    return TfidfIndex(registry)


@pytest.mark.parametrize(("query", "expected"), [
    ("What is the power rating of Equipment A?", "local:DOC-001:power"),
    ("2.5 kW", "local:DOC-001:power"),
    ("3.0 kW", "local:DOC-005:power"),
    ("drive efficiency", "local:DOC-002:efficiency"),
    ("metered electricity rate per kWh", "local:DOC-003:rate"),
    ("  FIXED MONTHLY ACCOUNT FEE  ", "local:DOC-003:fees"),
    ("maintenance downtime", "local:DOC-004:maintenance"),
])
def test_sample_ranking(index, query, expected):
    hits = vector_search(search(query), index=index)
    assert hits[0]["evidence"]["evidence_id"] == expected
    scores = [hit["score"] for hit in hits]
    assert all(0 < score <= 1 for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_cosine_matches_hand_calculation_for_rare_term():
    # Only 'metal' occurs in both texts. Each document also has one rare
    # unigram and one rare bigram. The title and section are stop words.
    index = build(document("one", "metal nickel"), document("two", "metal zinc"))
    (hit,) = vector_search(search("nickel"), index=index)
    rare_idf = 1 + log(3 / 2)
    assert hit["score"] == pytest.approx(rare_idf / sqrt(1 + 2 * rare_idf**2))
    assert hit["evidence"]["source"] == "one"


def test_matching_word_pair_outranks_reversed_words():
    index = build(document("A", "quartz blue"), document("B", "blue quartz"))
    best, second = vector_search(search("blue quartz"), index=index)
    assert best["evidence"]["source"] == "B"
    assert best["score"] == pytest.approx(1)
    assert best["score"] > second["score"]


def test_ties_use_document_then_section_id_before_truncation():
    first = document("A", "nickel", section="the")
    first["sections"].append({"section_id": "and", "text": "nickel"})
    others = [document(letter, "nickel") for letter in "BCDEFG"]
    for index in (build(first, *others), build(*reversed(others), first)):
        hits = vector_search(search("nickel"), index=index)
        assert [h["evidence"]["evidence_id"] for h in hits] == [
            "local:A:and", "local:A:the", "local:B:and", "local:C:and", "local:D:and",
        ]
        one = vector_search(search("nickel", limit=1), index=index)
        assert len(one) == 1
        assert one[0]["evidence"]["evidence_id"] == "local:A:and"


@pytest.mark.parametrize("query", ["quasar pulsar", "the and of", "...?!", "9.9912"])
def test_no_shared_terms_means_no_results(index, query):
    assert vector_search(search(query), index=index) == []


def test_tokenless_collection_has_no_matches():
    index = build(document("one", "the !!!"))
    assert vector_search(search("anything"), index=index) == []


def test_titles_and_section_labels_help_discovery_without_changing_the_quote():
    text = "  Keep this original quotation.\nSecond line.  "
    index = build(document("A", text, title="Quartz", section="copper_wire"))
    for query in ("quartz", "copper wire"):
        (hit,) = vector_search(search(query), index=index)
        assert hit["evidence"]["text"] == text
        assert hit["evidence"]["section"] == "copper_wire"


def test_hits_match_direct_retrieval_and_share_one_utc_timestamp(registry, index):
    hits = vector_search(search("equipment power"), index=index)
    assert len(hits) > 1
    assert len({hit["evidence"]["retrieved_at"] for hit in hits}) == 1
    for hit in hits:
        row = hit["evidence"]
        action = {
            "kind": "tool",
            "tool": "get_document",
            "arguments": {"document_id": row["source"], "section_id": row["section"]},
        }
        (exact,) = get_document(action, registry=registry)
        assert row == exact | {"retrieved_at": row["retrieved_at"]}
        assert datetime.fromisoformat(row["retrieved_at"]).tzinfo == UTC


def test_repeated_queries_do_not_refit_read_files_or_share_results(index, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("index should be reused")

    with monkeypatch.context() as guard:
        guard.setattr(TfidfVectorizer, "fit_transform", forbidden)
        guard.setattr(TfidfVectorizer, "fit", forbidden)
        guard.setattr(Path, "open", forbidden)
        first = vector_search(search("maintenance downtime"), index=index)
        first[0]["evidence"]["text"] = "changed"
        again = vector_search(search("maintenance downtime"), index=index)
    assert first[0]["score"] == again[0]["score"]
    assert "maintenance downtime" in again[0]["evidence"]["text"]


def test_separate_snapshots_with_same_id_never_share_passages():
    first = build(document("doc", "copper"))
    second = build(document("doc", "nickel"))
    assert vector_search(search("nickel"), index=first) == []
    assert vector_search(search("copper"), index=second) == []
    assert vector_search(search("nickel"), index=second)[0]["evidence"]["text"] == "nickel"
    assert vector_search(search("copper"), index=first)[0]["evidence"]["text"] == "copper"


@pytest.mark.parametrize("action", [
    search(""),
    search("x", limit=0),
    search("x", limit=6),
    search("x", limit=True),
    search("x", path="unapproved"),
    search("x", collection="unapproved"),
    search("x") | {"tool": "web_search"},
    search("x") | {"tool": "unknown"},
])
def test_rejected_actions_do_not_query_index(index, monkeypatch, action):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid request reached vectorizer")

    monkeypatch.setattr(TfidfVectorizer, "transform", forbidden)
    with pytest.raises(InvalidToolCall):
        vector_search(action, index=index)


def test_one_budgeted_search_can_add_evidence_without_storing_the_index(index):
    state = create_initial_state("Electricity rate")
    with run_step(state, search("metered electricity rate", limit=2)) as step:
        hits = vector_search(step.request, index=index)
        step.made_progress = bool(hits)
    state["evidence"].extend(hit["evidence"] for hit in hits)
    assert len(hits) == 2
    assert state["step_count"] == 1
    assert sum(state["budget"]["attempts_by_request"].values()) == 1
    assert "score" not in state["evidence"][0]
    assert TypeAdapter(ResearchState).validate_json(json.dumps(state)) == state
    assert json.loads(json.dumps(hits, allow_nan=False)) == hits
