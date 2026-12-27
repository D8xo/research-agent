"""Offline calculator checks using the public request and run-state interfaces."""

import json
from copy import deepcopy

import pytest
from pydantic import TypeAdapter

from research_agent import create_initial_state
from research_agent.calculator import calculate
from research_agent.contracts import InvalidToolCall, validate_tool_action
from research_agent.limits import run_step
from research_agent.state import ResearchState


def quantity(value, unit):
    return {"value": value, "unit": unit}


def action(**arguments):
    return {"kind": "tool", "tool": "calculate", "arguments": arguments}


def test_default_conversion_records_original_quantity_and_result():
    record = calculate(action(input=quantity(500, "W"), target="kW"))
    assert record == {
        "inputs": [quantity(500, "W")],
        "formula": "500 W = 0.5 kW",
        "result": quantity(0.5, "kW"),
    }


@pytest.mark.parametrize(("source", "expected"), [
    ((1.5, "h"), (90, "min")),
    ((72, "km/h"), (20, "m/s")),
    ((1, "kWh"), (3.6, "MJ")),
    ((32, "degF"), (0, "degC")),
    ((-40, "degC"), (-40, "degF")),
    ((0.125, "1"), (12.5, "%")),
    ((50, "%"), (0.5, "1")),
    ((0.15, "USD/kWh"), (150, "USD/MWh")),
])
def test_converts_to_requested_unit(source, expected):
    value, unit = expected
    record = calculate(action(operation="convert", input=quantity(*source), target=unit))
    assert record["result"]["value"] == pytest.approx(value)
    assert record["result"]["unit"] == unit


@pytest.mark.parametrize(("operation", "left", "right", "target", "expected"), [
    ("add", (1, "kg"), (500, "g"), None, (1.5, "kg")),
    ("add", (1, "m"), (25, "cm"), "mm", (1250, "mm")),
    ("add", (1, "ohm"), (250, "milliohm"), None, (1.25, "ohm")),
    ("multiply", (1, "ohm"), (2, "m"), None, (2, "meter*ohm")),
    ("subtract", (15, "min"), (1, "h"), None, (-45, "min")),
    ("subtract", (1.5, "h"), (30, "min"), "s", (3600, "s")),
    ("subtract", (50, "degF"), (32, "degF"), None, (10, "K")),
    ("multiply", (2, "m"), (3, "m"), None, (6, "m^2")),
    ("multiply", (2, "m"), (10, "cm"), "m^2", (0.2, "m^2")),
    ("multiply", (125, "W"), (20, "%"), None, (25, "W")),
    ("multiply", (0.15, "USD/kWh"), (20, "kWh"), None, (3, "USD")),
    ("divide", (180, "km"), (2, "h"), "m/s", (25, "m/s")),
    ("divide", (6, "m"), (2, "s^2"), None, (3, "m/s^2")),
    ("divide", (10, "m"), (50, "cm"), None, (20, "1")),
    ("divide", (1, "m"), (4, "m"), "%", (25, "%")),
    ("divide", (1, "1"), (4, "s"), None, (0.25, "1/s")),
])
def test_arithmetic_returns_reusable_quantity(operation, left, right, target, expected):
    inputs = [quantity(*left), quantity(*right)]
    record = calculate(action(operation=operation, input=inputs[0], other=inputs[1], target=target))
    assert record["inputs"] == inputs
    value, unit = expected
    assert record["result"]["unit"] == unit
    assert record["result"]["value"] == pytest.approx(value)
    assert calculate(action(input=record["result"], target=unit))["result"] == record["result"]


def test_records_do_not_share_mutable_data_with_requests_or_other_calls():
    raw = action(operation="add", input=quantity(1, "kg"), other=quantity(200, "g"))
    original = deepcopy(raw)
    request = validate_tool_action(raw)
    first = calculate(raw)
    second = calculate(request)
    assert first == second
    first["inputs"][0]["value"] = 99
    first["inputs"][1]["unit"] = "m"
    first["result"]["value"] = 0
    assert raw == original
    assert second == calculate(raw)
    assert second["formula"] == "(1 kg) + (200 g) = 1.2 kg"


@pytest.mark.parametrize("bad", [
    {"kind": "tool", "tool": "web_search", "arguments": {"query": "private-marker"}},
    action(expression="private-marker"),
    action(input=quantity("1+2", "m"), target="cm"),
    action(input=quantity(True, "m"), target="cm"),
    action(input=quantity(float("nan"), "m"), target="cm"),
    action(input=quantity(float("inf"), "m"), target="cm"),
    action(input=quantity(1, "m"), target="unknownunit"),
    action(input=quantity(1, "m"), target="m + private-marker"),
    action(input=quantity(1, "m"), target="s"),
    action(operation="add", input=quantity(1, "m"), other=quantity(1, "s")),
    action(operation="multiply", input=quantity(2, "m"), other=quantity(3, "s"), target="m/s"),
    action(operation="divide", input=quantity(1, "m"), other=quantity(-0.0, "s")),
    action(operation="add", input=quantity(1, "degC"), other=quantity(2, "degC")),
    action(operation="subtract", input=quantity(300, "K"), other=quantity(290, "K"), target="degC"),
    action(operation="multiply", input=quantity(1e308, "W"), other=quantity(2, "h")),
    action(input=quantity(1e308, "km"), target="m"),
])
def test_rejects_invalid_requests_and_unrepresentable_results(bad):
    with pytest.raises(InvalidToolCall) as exc:
        calculate(bad)
    assert "private-marker" not in str(exc.value)


def test_workshop_cost_chains_budgeted_steps_and_round_trips_through_json():
    state = create_initial_state("What does 30 shifts of standard production cost?")
    current = quantity(2.5, "kW")
    for other, target in [
        (quantity(8, "h"), "kWh"),
        (quantity(30, "1"), "kWh"),
        (quantity(0.15, "USD/kWh"), "USD"),
    ]:
        proposal = action(operation="multiply", input=current, other=other, target=target)
        with run_step(state, proposal) as step:
            record = calculate(step.request)
            step.made_progress = True
        state["calculations"].append(record)
        current = record["result"]

    assert [entry["result"] for entry in state["calculations"]] == [
        quantity(20, "kWh"), quantity(600, "kWh"), quantity(90, "USD"),
    ]
    assert state["calculations"][-1]["formula"] == "(600 kWh) * (0.15 USD/kWh) = 90 USD"
    assert state["step_count"] == sum(state["budget"]["attempts_by_request"].values()) == 3
    assert state["budget"]["no_progress_steps"] == 0
    saved = json.dumps(state, allow_nan=False)
    assert TypeAdapter(ResearchState).validate_json(saved) == state


def test_failed_calculation_charges_attempt_without_publishing_a_result():
    state = create_initial_state("Convert to meters.")
    proposal = action(input=quantity(1e308, "km"), target="m")
    with pytest.raises(InvalidToolCall):
        with run_step(state, proposal) as step:
            record = calculate(step.request)
            step.made_progress = True
        state["calculations"].append(record)
    assert state["calculations"] == []
    assert state["step_count"] == state["budget"]["no_progress_steps"] == 1
    assert sum(state["budget"]["attempts_by_request"].values()) == 1


def test_unusual_unit_combinations_fail_as_invalid_requests():
    with pytest.raises(InvalidToolCall):
        calculate({"kind": "tool", "tool": "calculate", "arguments": {
            "operation": "subtract",
            "input": {"value": 1e308, "unit": "octave"},
            "other": {"value": 1e308, "unit": "1/B"},
        }})
