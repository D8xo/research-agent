"""Deterministic comparison policies. The harness controls snapshot availability."""

import re
from copy import deepcopy
from datetime import date

from research_agent.contracts import SearchArgs
from research_agent.offline import Planner
from research_agent.state import Action, ResearchState, ToolAction

from .observations import Claim

_CONVERSION = re.compile(
    r"Read document ([A-Za-z0-9][A-Za-z0-9_-]{0,63}) and convert ([+-]?[0-9]+) m to cm\."
)


def _actions(question: str) -> tuple[ToolAction, ToolAction]:
    match = _CONVERSION.fullmatch(question)
    if match:
        return (
            ToolAction(kind="tool", tool="get_document", arguments={"document_id": match[1]}),
            ToolAction(kind="tool", tool="calculate", arguments={
                "operation": "convert", "input": {"value": int(match[2]), "unit": "m"},
                "target": "cm",
            }),
        )
    return (
        ToolAction(kind="tool", tool="web_search", arguments={"query": question, "limit": 1}),
        ToolAction(kind="tool", tool="vector_search", arguments={"query": question, "limit": 1}),
    )


def planner(question: str, as_of: date, *, adaptive: bool) -> Planner:
    """Precommit both actions. Only the adaptive local query may use a web title."""
    if type(as_of) is not date or type(adaptive) is not bool:
        raise ValueError("Expected a date and a boolean comparison mode.")
    query = SearchArgs(query=question).query
    actions = _actions(query)

    def decide(state: ResearchState) -> Action:
        position = len(state["completed_tasks"])
        if position >= len(actions):
            return {"kind": "finish"}
        action = deepcopy(actions[position])
        if adaptive and action["tool"] == "vector_search":
            for row in state["evidence"]:
                if row["evidence_id"].startswith("web:"):
                    title = row["title"]
                    expanded = f"{query} {title}"
                    if title.strip() and expanded.isprintable() and len(expanded) <= 500:
                        action["arguments"]["query"] = expanded
                    break
        return action

    return Planner((actions[0]["tool"], actions[1]["tool"]), decide, answer_kind="records")


def claims(state: ResearchState) -> list[Claim]:
    """Use only records from a completed graph run after its normal verification."""
    if state["status"] != "completed":
        return []
    result = []
    seen = set()
    local = set()
    for row in state["evidence"]:
        evidence_id = row["evidence_id"]
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        if evidence_id.startswith("web:"):
            source = evidence_id.removeprefix("web:")
        else:
            source = row["source"]
            local.add(source)
        result.append(Claim(text=row["text"], citations=[source]))

    # The conversion plan reads exactly one named document.
    if len(local) == 1:
        for calculation in state["calculations"]:
            result.append(Claim(text=calculation["formula"], citations=list(local)))
    return result
