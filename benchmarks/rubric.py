"""Read scorer-only development keys from the six fixed category files."""

import json
import stat
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field, FiniteFloat, TypeAdapter, field_validator

from research_agent.contracts import CalculationArgs, UnitName, validate_tool_action
from research_agent.limits import MAX_TOOL_ATTEMPTS

from .development import DevelopmentInput, Record, Text, _unique_keys

KEYS = Path(__file__).resolve().parent / "keys"
CASE_IDS = tuple(f"dev-{n:03d}" for n in range(1, 21))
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
    if type(case_id) is not str or case_id not in CASE_IDS:
        raise ValueError("Expected a known development ID.")
    return next(name for name, group in _GROUPS.items() if case_id in group)


def load_rubric(case_id: str) -> Rubric:
    """Select a fixed category from a known ID. Never construct a path from caller text."""
    category = _category(case_id)
    path = KEYS / f"{category}.json"
    for entry in (KEYS, path):
        info = entry.lstat()
        attributes = getattr(info, "st_file_attributes", 0)
        if stat.S_ISLNK(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Linked rubric paths are forbidden.")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a regular, unshared rubric file.")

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


def validate_rubric(case: DevelopmentInput, key: Rubric) -> None:
    """Check a paired input and key without making the reference available to the agent."""
    if key.case_id != case.case_id or key.category != _category(case.case_id):
        raise ValueError("Development input and rubric do not match.")

    sources = {source.source_id: source for source in case.sources}
    if len(sources) != len(case.sources):
        raise ValueError("Duplicate source ID.")
    for source in case.sources:
        if source.captured_on > case.as_of or (
            source.published_on and source.published_on > source.captured_on
        ):
            raise ValueError("Inconsistent source dates.")

    seen = set()
    required = set()
    for point in key.points:
        for phrase in (point.text, *point.aliases):
            normalized = " ".join(phrase.casefold().split())
            if normalized in seen:
                raise ValueError("Ambiguous rubric point or alias.")
            seen.add(normalized)
        if not point.sources and key.outcome != "clarify":
            raise ValueError("A factual point requires evidence.")
        cited = set(point.sources)
        if len(cited) != len(point.sources) or not cited.issubset(sources):
            raise ValueError("Missing or repeated source reference.")
        required.update(cited)

    if (key.category == "insufficient") != (key.outcome != "answer"):
        raise ValueError("The disposition does not match the category.")
    if key.category == "freshness" and not any(
        sources[s].kind == "web" and sources[s].published_on for s in required
    ):
        raise ValueError("Freshness requires dated public evidence.")
    if key.category == "retrieval" and not any(sources[s].kind == "local" for s in required):
        raise ValueError("Retrieval requires a local passage.")
    if key.category == "synthesis" and len({sources[s].locator for s in required}) < 2:
        raise ValueError("Synthesis requires multiple sources.")
    if (key.category == "recovery") != (key.interruption is not None):
        raise ValueError("Only recovery cases must have an interruption.")
    if key.category == "calculation" and key.calculation is None:
        raise ValueError("Missing calculation target.")
    if key.calculation is not None:
        _check_calculation(key.calculation)
