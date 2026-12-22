"""A deterministic planner for the fictional workshop demonstration."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .state import Action, Quantity, ResearchState, ToolAction


@dataclass(frozen=True, slots=True)
class Planner:
    """The application supplies the plan. Each decision is validated by the graph."""

    tasks: tuple[str, ...]
    decide: Callable[[ResearchState], object]
    answer_kind: Literal["records", "workshop_cost"] = "records"


_QUESTION = re.compile(
    r"How much does it cost to run Equipment A for ([0-9]+(?:\.[0-9]+)?) "
    r"hours? in March 2026\??",
    re.IGNORECASE,
)


def workshop_hours(question: str) -> float | None:
    match = _QUESTION.fullmatch(question.strip())
    if not match:
        return None
    hours = float(match[1])
    return hours if 0 <= hours <= 31 * 24 else None


def _multiply(left: Quantity, right: Quantity, target: str) -> ToolAction:
    return {
        "kind": "tool",
        "tool": "calculate",
        "arguments": {
            "operation": "multiply",
            "input": dict(left),
            "other": dict(right),
            "target": target,
        },
    }


def _workshop_decision(state: ResearchState) -> Action:
    """Use only the known sample formats and the results already in this run."""
    hours = workshop_hours(state["question"])
    if hours is None:
        return {
            "kind": "clarify",
            "question": (
                "How many hours should I use (0 to 744)? For this demo, ask "
                "'How much does it cost to run Equipment A for 8 hours in March 2026?' "
                "with the number of hours you want."
            ),
        }

    completed = len(state["completed_tasks"])
    if completed == 0:
        return {
            "kind": "tool",
            "tool": "vector_search",
            "arguments": {
                "query": "Equipment A operating specification revision 2026",
                "limit": 1,
            },
        }
    if completed == 1:
        hit = state["evidence"][0]
        if hit["section"] != "revision":
            return {"kind": "finish"}
        return {
            "kind": "tool",
            "tool": "get_document",
            "arguments": {"document_id": hit["source"], "section_id": "power"},
        }
    if completed == 2:
        return {
            "kind": "tool",
            "tool": "web_search",
            "arguments": {"query": "Birch Quay workshop electricity rates", "limit": 1},
        }

    passages = {row["evidence_id"]: row["text"] for row in state["evidence"]}
    if completed == 3:
        doc = state["evidence"][0]["source"]
        power = re.match(
            r"Equipment A draws ([0-9]+(?:\.[0-9]+)?) kW ",
            passages.get(f"local:{doc}:power", ""),
        )
        if power:
            return _multiply(
                Quantity(value=float(power[1]), unit="kW"),
                Quantity(value=hours, unit="h"),
                "kWh",
            )
    if completed == 4:
        rate = re.search(
            r"workshop rate is ([0-9]+(?:\.[0-9]+)?) USD per kWh",
            passages.get("web:tariff-2026", ""),
        )
        if rate:
            return _multiply(
                state["calculations"][-1]["result"],
                Quantity(value=float(rate[1]), unit="USD/kWh"),
                "USD",
            )
    # An early finish leaves the plan incomplete if a required value was missing.
    return {"kind": "finish"}


WORKSHOP_PLANNER = Planner(
    tasks=(
        "Find the Equipment A specification revision.",
        "Read the power section of the matching document.",
        "Look up the recorded 2026 workshop tariff.",
        "Calculate electricity use over the requested hours.",
        "Calculate the metered charge without the fixed account fee.",
    ),
    decide=_workshop_decision,
    answer_kind="workshop_cost",
)
