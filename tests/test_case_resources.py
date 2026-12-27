"""Ranked, neutrally named tools for every development case. No answer keys are read."""

import json
from datetime import date

import pytest

from benchmarks.case_resources import case_resources
from benchmarks.development import CASE_IDS, DevelopmentInput, Snapshot, load_development
from benchmarks.final_set import FinalInput
from research_agent.citations import VerificationError, collect_passages
from research_agent.contracts import InvalidToolCall, SearchArgs, validate_tool_action
from research_agent.documents import DocumentRegistry, get_document
from research_agent.vector_search import TfidfIndex, vector_search
from research_agent.web_search import RankedWebSearch, RecordedWebSearch, web_search

UNRELATED = "zyzzyva quux flibbertigibbet"


def action(tool, **arguments):
    return {"kind": "tool", "tool": tool, "arguments": arguments}


def web(tools, query, limit=5):
    return web_search(action("web_search", query=query, limit=limit), provider=tools.provider)


def local(tools, query, limit=5):
    hits = vector_search(
        action("vector_search", query=query, limit=limit), index=TfidfIndex(tools.registry)
    )
    return [hit["evidence"] for hit in hits]


def lookup(tools, document_id):
    return get_document(action("get_document", document_id=document_id), registry=tools.registry)


def timeless(rows):
    """Local lookups stamp the time of the call."""
    return [row | {"retrieved_at": None} if row["section"] else row for row in rows]


def everything(tools, case):
    """All rows the three retrieval tools can show for this case."""
    rows = []
    for query in (case.question, UNRELATED, *(source.title for source in case.sources)):
        rows += web(tools, query) + local(tools, query)
    for document_id in tools.registry.documents:
        rows += lookup(tools, document_id)
    return rows


def page(source_id, title, text, **changes):
    return Snapshot(**{
        "source_id": source_id, "kind": "web", "title": title,
        "locator": f"https://harbour.example/{title.lower().replace(' ', '-')}", "text": text,
        "published_on": date(2026, 2, 1), "captured_on": date(2026, 2, 2),
    } | changes)


def synthetic(*sources):
    return DevelopmentInput(
        split="development", case_id="dev-900", question="When does the harbour open?",
        as_of=date(2026, 2, 10), sources=list(sources),
    )


def harbour():
    return synthetic(
        page("a", "Harbour hours", "The harbour gate opens at nine."),
        page("b", "Lighthouse tours", "Tours climb the lighthouse on Fridays."),
        page("c", "Net repairs", "Volunteers mend nets beside the slipway."),
        page("d", "Tide tables", "High tide is printed each morning."),
        page("e", "Ferry fares", "A single ferry fare costs two shells."),
        page("f", "Bakery notice", "Bread is sold from the blue hatch."),
    )


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_every_development_source_is_reachable_and_maps_back(case_id):
    case = load_development(case_id)
    tools = case_resources(case)
    assert sorted(tools.source_ids.values()) == sorted(s.source_id for s in case.sources)

    for source in case.sources:
        neutral, = (k for k, v in tools.source_ids.items() if v == source.source_id)
        assert tools.original_id(neutral) == source.source_id
        if source.kind == "web":
            assert neutral not in tools.registry.documents
            found = web(tools, source.title)
            row, = (r for r in found if r["evidence_id"] == f"web:{neutral}")
            assert row["source"] == source.locator
        else:
            row, = lookup(tools, neutral)
            _, marker, section = source.locator.partition("#")
            assert row["section"] == (section.lower() if marker else "passage")
            assert row["evidence_id"] in {r["evidence_id"] for r in local(tools, source.text)}
        assert row["text"] == source.text and row["title"] == source.title
        assert tools.source_id(row) == source.source_id

    shown = json.dumps(everything(tools, case))
    catalog = json.dumps([d.model_dump(mode="json") for d in tools.registry.documents.values()])
    for source in case.sources:
        assert source.source_id not in shown + catalog
    assert case.case_id not in shown + catalog


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_ids_and_results_ignore_source_ids_and_list_order(case_id):
    case = load_development(case_id)
    tools = case_resources(case)
    again = case_resources(case)
    assert again.provider is not tools.provider and again.registry is not tools.registry
    assert again.source_ids == tools.source_ids
    assert timeless(everything(again, case)) == timeless(everything(tools, case))

    renamed = case.model_copy(update={"sources": [
        source.model_copy(update={"source_id": f"renamed-{number}"})
        for number, source in enumerate(reversed(case.sources))
    ]})
    other = case_resources(renamed)
    assert other.source_ids.keys() == tools.source_ids.keys()
    assert list(other.registry.documents) == list(tools.registry.documents)
    for query in (case.question, UNRELATED):
        assert web(other, query) == web(tools, query)


def test_reworded_queries_rank_the_relevant_page_first():
    tools = case_resources(load_development("dev-001"))
    for query, expected in (
        ("Which jetty is in use while the pier is repaired?", "s001b"),
        ("repairs at Copper Jetty", "s001b"),
        ("winter timetable start", "s001a"),
    ):
        rows = web(tools, query)
        assert len(rows) == 2 and tools.source_id(rows[0]) == expected
    assert [tools.source_id(row) for row in web(tools, "Copper Jetty", limit=1)] == ["s001b"]


def test_unmatched_pages_follow_matches_in_a_stable_order_up_to_the_limit():
    tools = case_resources(harbour())
    unmatched = web(tools, UNRELATED)
    ids = [row["evidence_id"] for row in unmatched]
    assert len(ids) == 5 and ids == sorted(ids)
    # Stop words and punctuation share no searchable word either.
    assert web(tools, "the of and") == web(tools, "?!") == unmatched

    matched = web(tools, "lighthouse")
    assert tools.source_id(matched[0]) == "b"
    rest = [row["evidence_id"] for row in matched[1:]]
    assert rest == sorted(rest)
    assert web(tools, "lighthouse", limit=2) == matched[:2]


def test_case_without_local_documents():
    case = load_development("dev-001")
    tools = case_resources(case)
    assert not tools.registry.documents and not tools.registry.access
    assert local(tools, case.question) == []
    with pytest.raises(InvalidToolCall):
        lookup(tools, "s001a")
    with pytest.raises(InvalidToolCall):
        lookup(tools, next(iter(tools.source_ids)))


def test_case_without_web_sources_and_case_without_any_source():
    case = load_development("dev-004")
    tools = case_resources(case)
    assert web(tools, case.question) == web(tools, UNRELATED) == []
    assert local(tools, UNRELATED) == []
    assert tools.provider.matches_response(SearchArgs(query="anything"), [])

    nothing = case_resources(synthetic())
    assert web(nothing, "harbour") == local(nothing, "harbour") == []
    assert not nothing.source_ids


def test_pages_without_searchable_words_are_still_returned():
    tools = case_resources(synthetic(page("a", "The", "And of the.")))
    assert [tools.source_id(row) for row in web(tools, "harbour")] == ["a"]


def test_normal_constructors_stay_strict():
    with pytest.raises(ValueError, match="Invalid document collection"):
        DocumentRegistry(b"{}", allow_empty=True)
    with pytest.raises(ValueError, match="Empty document collection"):
        DocumentRegistry(b"[]")
    with pytest.raises(ValueError, match="Invalid web search recordings"):
        RecordedWebSearch(b'{"sources": [], "responses": []}')
    for data in (b"{}", b"[{}]"):
        with pytest.raises(ValueError, match="Invalid web sources"):
            RankedWebSearch(data)


def test_verification_accepts_real_results_and_rejects_altered_rows():
    tools = case_resources(harbour())
    args = SearchArgs(query="lighthouse tours", limit=3)
    rows = web(tools, args.query, args.limit)
    assert tools.provider.matches_response(args, rows)
    assert all(tools.provider.supports(args, row) for row in rows)
    request = validate_tool_action(action("web_search", query=args.query, limit=args.limit))
    assert collect_passages([], rows, request, tools.registry, tools.provider) == rows

    for key, value in (
        ("evidence_id", "web:page-000000000000"), ("text", "Tours are cancelled."),
        ("title", "Other"), ("source", "https://harbour.example/other"),
        ("section", "passage"), ("published_at", "2026-01-31"),
        ("retrieved_at", "2026-02-03T00:00:00Z"),
    ):
        altered = rows[0] | {key: value}
        assert not tools.provider.supports(args, altered)
        assert not tools.provider.matches_response(args, [altered, *rows[1:]])
        with pytest.raises(VerificationError):
            collect_passages(
                [], [altered, *rows[1:]], request, tools.registry, tools.provider
            )

    for window in (rows[:-1], rows[::-1], [*rows, rows[0]], []):
        assert not tools.provider.matches_response(args, window)
    # A real page outside the requested window cannot support a citation.
    outside, = (r for r in web(tools, "ferry fare", 1))
    assert not tools.provider.supports(args.model_copy(update={"limit": 1}), outside)


def test_mapping_refuses_unknown_or_inconsistent_evidence():
    tools = case_resources(load_development("dev-008"))
    rows = everything(tools, load_development("dev-008"))
    page_row = next(row for row in rows if row["section"] is None)
    document_row = next(row for row in rows if row["section"] is not None)
    for row in (
        page_row | {"evidence_id": "web:s008d"},
        page_row | {"evidence_id": f"web:{document_row['source']}"},
        page_row | {"evidence_id": page_row["evidence_id"].removeprefix("web:")},
        document_row | {"source": "s008c"},
        document_row | {"section": "other"},
    ):
        with pytest.raises(ValueError):
            tools.source_id(row)
    with pytest.raises(ValueError):
        tools.original_id("s008c")
    with pytest.raises(TypeError):
        tools.source_ids["page-000000000000"] = "s008c"


def test_final_inputs_build_the_same_tools():
    case = load_development("dev-008")
    final = FinalInput(
        split="final", case_id="final-001", question=case.question, as_of=case.as_of,
        sources=case.sources,
    )
    assert case_resources(final).source_ids == case_resources(case).source_ids


def test_inputs_are_revalidated_at_use():
    with pytest.raises(ValueError):
        case_resources(harbour().model_dump())
    for changes in (
        {"source_id": "a"},  # Repeats the first ID.
        {"captured_on": date(2026, 3, 1)},
        {"published_on": date(2026, 2, 3)},
        {"locator": "not a url"},
    ):
        case = harbour()
        case.sources[1] = case.sources[1].model_copy(update=changes)
        with pytest.raises(ValueError):
            case_resources(case)
    case = harbour()
    case.sources.append(case.sources[0].model_copy(update={"source_id": "copy"}))
    with pytest.raises(ValueError, match="Identical sources"):
        case_resources(case)
