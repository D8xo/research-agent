"""Contract tests use invented actions and an in-memory document allowlist."""

import json

import pytest

from research_agent.contracts import (
    Calculate,
    GetDocument,
    InvalidToolCall,
    VectorSearch,
    WebSearch,
    validate_tool_action,
)

DOCUMENTS = {"DOC-001": {"power", "specs_2"}, "summary": set()}


def proposal(tool, **arguments):
    return {"kind": "tool", "tool": tool, "arguments": arguments}


@pytest.mark.parametrize(("name", "expected"), [
    ("web_search", WebSearch),
    ("vector_search", VectorSearch),
])
def test_search_normalizes_without_mutating_the_proposal(name, expected):
    raw = proposal(name, query="  operating hours  ")
    request = validate_tool_action(raw)
    assert isinstance(request, expected)
    assert request.arguments.query == "operating hours"
    assert request.arguments.limit == 5
    assert raw["arguments"] == {"query": "  operating hours  "}
    assert validate_tool_action(json.loads(request.model_dump_json())) == request
    assert validate_tool_action(proposal(name, query="a" * 500, limit=1)).arguments.limit == 1


@pytest.mark.parametrize("raw", [
    None, [], {}, {"kind": "finish"}, {"tool": "web_search", "arguments": {"query": "x"}},
    proposal("shell", command="private-marker"),
    proposal("Web_Search", query="x"),
    proposal("web_search", query="x") | {"kind": "clarify"},
    proposal("web_search", query="x") | {"timeout_seconds": 999},
    proposal("web_search", query="x", provider="private-marker"),
    proposal("web_search", query="x", url="private-marker"),
    proposal("vector_search", query="x", collection="private-marker"),
    proposal("vector_search", query="x", path="private-marker"),
    proposal("vector_search", query="x", retry=True),
    proposal("web_search"),
    proposal("web_search", query="   "),
    proposal("web_search", query=" " * 500 + "x"),
    proposal("web_search", query="hidden\x00field"),
    proposal("vector_search", query="line\nbreak"),
    proposal("vector_search", query="\u200b"),
    proposal("vector_search", query="x" * 501),
    proposal("vector_search", query=42),
    proposal("calculate", expression="private-marker"),
    proposal("get_document", document_id="summary", documents=DOCUMENTS),
])
def test_invalid_shape_or_extra_capabilities_are_rejected_without_echoing_input(raw):
    with pytest.raises(InvalidToolCall) as exc:
        validate_tool_action(raw, documents=DOCUMENTS)
    assert "private-marker" not in str(exc.value)


@pytest.mark.parametrize("limit", [0, -1, 6, True, 1.0, "3", None])
def test_result_count_is_strictly_bounded(limit):
    with pytest.raises(InvalidToolCall):
        validate_tool_action(proposal("web_search", query="units", limit=limit))


def test_document_and_section_access_require_the_current_catalog():
    doc = proposal("get_document", document_id="summary")
    section = proposal("get_document", document_id="DOC-001", section_id="specs_2")
    assert isinstance(validate_tool_action(doc, documents=DOCUMENTS), GetDocument)
    assert validate_tool_action(section, documents=DOCUMENTS).arguments.section_id == "specs_2"
    with pytest.raises(InvalidToolCall):
        validate_tool_action(doc)
    with pytest.raises(InvalidToolCall):
        validate_tool_action(section, documents={"DOC-001": {"power"}})
    with pytest.raises(InvalidToolCall):
        validate_tool_action(section, documents={"DOC-001": "specs_20"})


@pytest.mark.parametrize(("document", "section"), [
    ("unknown", None), ("doc-001", "power"), ("summary", "power"),
    ("DOC-001", "unknown"), ("DOC-001", "../other"), ("DOC-001", ""),
    ("../folder", None), (r"C:\data", None), ("page.txt", None), ("a" * 65, None),
])
def test_unapproved_ids_and_paths_are_rejected(document, section):
    with pytest.raises(InvalidToolCall):
        validate_tool_action(
            proposal("get_document", document_id=document, section_id=section),
            documents=DOCUMENTS,
        )


def quantity(value, unit):
    return {"value": value, "unit": unit}


def test_existing_state_conversion_format_is_accepted():
    raw = proposal("calculate", input=quantity(500, "W"), target="kW")
    checked = validate_tool_action(raw)
    assert isinstance(checked, Calculate)
    assert checked.arguments.operation == "convert"
    assert checked.arguments.input.value == 500.0


@pytest.mark.parametrize(("operation", "left", "right", "target"), [
    ("add", "m", "cm", "km"),
    ("subtract", "kg", "g", None),
    ("multiply", "kW", "h", "kWh"),
    ("multiply", "kWh", "USD/kWh", "USD"),
    ("divide", "km", "h", "m/s"),
])
def test_compatible_operations(operation, left, right, target):
    action = proposal(
        "calculate", operation=operation, input=quantity(2, left),
        other=quantity(3, right), target=target,
    )
    assert validate_tool_action(action).arguments.operation == operation


@pytest.mark.parametrize("value", [True, "2", None, float("nan"), float("inf"), -float("inf")])
def test_numbers_must_be_finite_and_numeric(value):
    with pytest.raises(InvalidToolCall):
        validate_tool_action(proposal("calculate", input=quantity(value, "m"), target="km"))


@pytest.mark.parametrize("arguments", [
    {"operation": "power", "target": "m"},
    {},
    {"target": "s"},
    {"target": "unknownunit"},
    {"target": "m", "other": quantity(1, "m")},
    {"target": "m", "input": quantity(1, "m + 10")},
    {"target": "m", "input": quantity(1, "2*m")},
    {"target": "m", "input": quantity(1, "m") | {"formula": "x"}},
    {"operation": "multiply"},
    {"operation": "add", "other": quantity(1, "s")},
    {"operation": "subtract", "other": quantity(1, "m"), "target": "s"},
    {"operation": "multiply", "other": quantity(1, "s"), "target": "m/s"},
    {"operation": "divide", "other": quantity(-0.0, "s")},
])
def test_unknown_operations_invalid_operands_and_incompatible_units(arguments):
    args = {"input": quantity(1, "m")} | arguments
    with pytest.raises(InvalidToolCall):
        validate_tool_action(proposal("calculate", **args))
