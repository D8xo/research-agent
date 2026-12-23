"""Untrusted decisions cannot supply executable objects or widen tool access."""

import pytest

from research_agent.contracts import InvalidToolCall, validate_action, validate_tool_action

DOCUMENTS = {"DOC-001": {"power"}}


def tool(name, **arguments):
    return {"kind": "tool", "tool": name, "arguments": arguments}


class ForcedFinish(dict):
    def __eq__(self, other):
        pytest.fail("The validator compared a caller-controlled mapping.")


class Coercible:
    def __float__(self):
        pytest.fail("The validator executed an arbitrary numeric conversion.")

    def __repr__(self):
        pytest.fail("The validator rendered caller-controlled data.")


@pytest.mark.parametrize("proposal", [
    ForcedFinish(kind="private-marker"),
    {"kind": "clarify", "question": "private-marker\u202e"},
    {"kind": "clarify", "question": "private-marker", "next_action": {"kind": "finish"}},
    {"kind": "finish", "private-marker": True},
    tool("private-marker", query="ignored"),
    tool("web_search", query="private-marker", **{"\ud800": "private-marker"}),
    tool("web_search", query="private-marker", limit=1, timeout_seconds=300),
    tool("vector_search", query="private-marker", limit={"value": 1}),
    tool("calculate", input={"value": Coercible(), "unit": "m"}, target="cm"),
    tool("calculate", input={"value": 1 << 16384, "unit": "m"}, target="cm"),
    tool("calculate", input={"value": 1, "unit": "m", "private-marker": 0}, target="m"),
])
def test_rejects_untrusted_proposals_without_echoing_input(proposal):
    with pytest.raises(InvalidToolCall) as error:
        validate_action(proposal, documents=DOCUMENTS)
    assert "private-marker" not in str(error.value)


@pytest.mark.parametrize("name", [
    r"..\private-marker", "private-marker/../power", r"\\host\private-marker",
    "power:private-marker", "power%2fprivate-marker", "power\u0000private-marker",
])
def test_identifiers_cannot_redirect_to_paths_even_if_listed(name):
    catalog = {name: {"power"}, "DOC-001": {name}}
    for args in ({"document_id": name}, {"document_id": "DOC-001", "section_id": name}):
        with pytest.raises(InvalidToolCall) as error:
            validate_tool_action(tool("get_document", **args), documents=catalog)
        assert "private-marker" not in str(error.value)


def test_cyclic_and_oversized_objects_are_rejected():
    recursive = {}
    recursive["value"] = recursive
    for args in (recursive, {str(i): "private-marker" for i in range(100)}):
        with pytest.raises(InvalidToolCall):
            validate_tool_action(tool("calculate", input=args, target="m"))


def test_revalidate_nested_fields_on_previously_validated_requests():
    raw = tool("calculate", input={"value": 2, "unit": "m"}, target="cm")
    request = validate_tool_action(raw)
    quantity = request.arguments.input.model_copy(update={"value": Coercible()})
    args = request.arguments.model_copy(update={"input": quantity})
    with pytest.raises(InvalidToolCall):
        validate_tool_action(request.model_copy(update={"arguments": args}))
    assert validate_tool_action(request) == request


def test_valid_decisions_keep_normalization_and_cannot_retain_permission():
    assert validate_action(tool("web_search", query="  cost  ")) == tool(
        "web_search", query="cost", limit=5
    )
    proposal = tool("get_document", document_id="DOC-001", section_id="power")
    checked = validate_tool_action(proposal, documents=DOCUMENTS)
    assert validate_action(checked, documents=DOCUMENTS) == proposal
    with pytest.raises(InvalidToolCall):
        validate_action(checked, documents={"DOC-001": {"revision"}})
