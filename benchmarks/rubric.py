"""Read scorer-only development keys from the six fixed category files."""

import json
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field, FiniteFloat, TypeAdapter, field_validator

from research_agent.contracts import CalculationArgs, UnitName, validate_tool_action
from research_agent.limits import MAX_TOOL_ATTEMPTS

from .development import (
    CASE_IDS, DevelopmentInput, Record, Text, _check_case_id, _check_file, _unique_keys,
)

FINAL_IDS = tuple(f"final-{n:03d}" for n in range(1, 61))

KEYS = Path(__file__).resolve().parent / "keys"
_GROUPS = {
    "freshness": CASE_IDS[:3],
    "retrieval": CASE_IDS[3:7],
    "synthesis": CASE_IDS[7:10],
    "calculation": CASE_IDS[10:14],
    "insufficient": CASE_IDS[14:17],
    "recovery": CASE_IDS[17:],
}
CATEGORIES = tuple(_GROUPS)


class Point(Record):
    text: Text
    aliases: list[Text] = Field(default_factory=list)
    sources: list[Text] = Field(default_factory=list)


class Calculation(Record):
    arguments: dict[str, object]
    value: FiniteFloat
    unit: UnitName
    absolute_tolerance: FiniteFloat = Field(ge=0)

    @field_validator("arguments")
    @classmethod
    def check_arguments(cls, arguments: dict[str, object]) -> dict[str, object]:
        validate_tool_action({"kind": "tool", "tool": "calculate", "arguments": arguments})
        return arguments


class Interruption(Record):
    event: Literal["after_result_save", "after_checkpoint", "transient_failure"]
    tool_attempt: int = Field(ge=1, le=MAX_TOOL_ATTEMPTS)


class _Entry(Record):
    case_id: str
    source_family: Text
    template: Text
    outcome: Literal["answer", "abstain", "clarify"]
    points: list[Point] = Field(min_length=1)
    calculation: Calculation | None = None
    interruption: Interruption | None = None


class Rubric(_Entry):
    category: str


_ENTRIES = TypeAdapter(list[_Entry])


def _category(case_id: str) -> str:
    _check_case_id(case_id)
    return next(name for name, group in _GROUPS.items() if case_id in group)


def load_rubric(case_id: str) -> Rubric:
    """Select a fixed category from a known ID. Never construct a path from caller text."""
    category = _category(case_id)
    path = KEYS / f"{category}.json"
    _check_file(path, "rubric")

    try:
        rows = json.loads(path.read_bytes().decode("utf-8-sig"), object_pairs_hook=_unique_keys)
        entries = _ENTRIES.validate_python(rows, strict=True)
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("Invalid development rubric.") from None
    expected = _GROUPS[category]
    if tuple(row.case_id for row in entries) != expected:
        raise ValueError("Development rubric IDs must exactly match category order.")
    row = entries[expected.index(case_id)]
    return Rubric(category=category, **row.model_dump())


def _check_calculation(target: Calculation) -> None:
    """Reproduce a reference using the pure arithmetic evaluator, without tool dispatch."""
    from research_agent.calculator import evaluate

    result = evaluate(CalculationArgs.model_validate(target.arguments))["result"]
    if result["unit"] != target.unit:
        conversion = CalculationArgs.model_validate({"input": result, "target": target.unit})
        result = evaluate(conversion)["result"]
    error = abs(Decimal(str(result["value"])) - Decimal(str(target.value)))
    if error > Decimal(str(target.absolute_tolerance)):
        raise ValueError("The reference calculation falls outside its absolute tolerance.")


def pair_problems(case, key, category: str) -> Iterator[ValueError]:
    """Checks shared by both splits, in order. Messages never include case content.

    `case` supplies sources and as_of. `key` supplies outcome, points,
    calculation and interruption.
    """
    sources = {source.source_id: source for source in case.sources}
    if len(sources) != len(case.sources):
        yield ValueError("Duplicate source ID.")
    for source in case.sources:
        if source.captured_on > case.as_of or (
            source.published_on and source.published_on > source.captured_on
        ):
            yield ValueError("Inconsistent source dates.")

    seen = set()
    required = set()
    for point in key.points:
        for phrase in (point.text, *point.aliases):
            normalized = " ".join(phrase.casefold().split())
            if normalized in seen:
                yield ValueError("Ambiguous rubric point or alias.")
            seen.add(normalized)
        if not point.sources and key.outcome != "clarify":
            yield ValueError("A factual point requires evidence.")
        cited = set(point.sources)
        if len(cited) != len(point.sources) or not cited.issubset(sources):
            yield ValueError("Missing or repeated source reference.")
        required.update(cited & sources.keys())

    if (category == "insufficient") != (key.outcome != "answer"):
        yield ValueError("The disposition does not match the category.")
    if category == "freshness" and not any(
        sources[s].kind == "web" and sources[s].published_on for s in required
    ):
        yield ValueError("Freshness requires dated public evidence.")
    if category == "retrieval" and not any(sources[s].kind == "local" for s in required):
        yield ValueError("Retrieval requires a local passage.")
    if category == "synthesis" and len({sources[s].locator for s in required}) < 2:
        yield ValueError("Synthesis requires multiple sources.")
    if (category == "recovery") != (key.interruption is not None):
        yield ValueError("Only recovery cases must have an interruption.")
    if category == "calculation" and key.calculation is None:
        yield ValueError("Missing calculation target.")
    if key.calculation is not None:
        try:
            _check_calculation(key.calculation)
        except ValueError as error:
            yield error


def _expected_category(case: DevelopmentInput, key: Rubric) -> str:
    """Development IDs have fixed categories. A final key carries its own."""
    if case.split != "final":
        return _category(case.case_id)
    if type(case.case_id) is not str or case.case_id not in FINAL_IDS:
        raise ValueError("Expected a known final ID.")
    if key.category not in CATEGORIES:
        raise ValueError("Unknown category.")
    return key.category


def validate_rubric(case: DevelopmentInput, key: Rubric) -> None:
    """Check a paired input and key without making the reference available to the agent."""
    if key.case_id != case.case_id or key.category != _expected_category(case, key):
        raise ValueError("Development input and rubric do not match.")
    for problem in pair_problems(case, key, key.category):
        raise problem
