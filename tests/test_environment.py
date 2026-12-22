"""Offline compatibility checks for the installed research dependencies."""

from research_agent import ResearchState, create_initial_state


def test_research_components_import():
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import StateGraph
    from pint import UnitRegistry
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    components = StateGraph, SqliteSaver, UnitRegistry, TfidfVectorizer, cosine_similarity
    for component in components:
        assert callable(component)


def test_pydantic_can_round_trip_the_typed_state():
    from pydantic import TypeAdapter

    adapter = TypeAdapter(ResearchState)
    state = create_initial_state("Check the state schema")
    assert adapter.validate_json(adapter.dump_json(state)) == state
