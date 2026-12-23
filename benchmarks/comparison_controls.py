"""Synthetic pairs for checking the comparison harness without opening any datasets.

IDs reuse the category slots expected by the scorer. Only the evaluator sees
the rubrics. Neither the paired inputs nor their keys come from disk.
"""

from datetime import date
from typing import Literal

from .development import DevelopmentInput, Snapshot
from .rubric import Calculation, Interruption, Point, Rubric

_AS_OF = date(2026, 3, 1)
type Pair = tuple[DevelopmentInput, Rubric]


def _source(
    source_id: str, kind: Literal["web", "local"], title: str, text: str
) -> Snapshot:
    locator = (
        f"https://lantern.example.org/notices/{source_id}"
        if kind == "web" else f"{source_id}#notes"
    )
    return Snapshot(
        source_id=source_id, kind=kind, title=title, locator=locator, text=text,
        published_on=date(2026, 2, 17), captured_on=_AS_OF,
    )


def _synthesis(
    number: int, question: str, web: Snapshot, local: Snapshot, *,
    decoy: Snapshot | None = None, fault: Interruption | None = None,
) -> Pair:
    case_id = f"dev-{number:03d}"
    sources = [web, local] if decoy is None else [web, decoy, local]
    case = DevelopmentInput(
        split="development", case_id=case_id, as_of=_AS_OF,
        question=question, sources=sources,
    )
    key = Rubric(
        case_id=case_id, category="recovery" if fault else "synthesis",
        source_family=f"control-venue-{number}", template=f"control-visit-{number}",
        outcome="answer", interruption=fault,
        points=[Point(text=s.text, sources=[s.source_id]) for s in (web, local)],
    )
    return case, key


def _walk(number: int, town: str, fault: Interruption | None = None) -> Pair:
    return _synthesis(
        number, f"Where does the {town} lantern walk start and which badge is required?",
        _source(
            f"news{number}", "web", f"{town} lantern walk route",
            f"The {town} lantern walk starts at the stone bridge.",
        ),
        _source(
            f"notes{number}", "local", f"{town} lantern walk admission",
            f"The {town} lantern walk requires a copper badge.",
        ),
        fault=fault,
    )


def _gala() -> Pair:
    # The old venue shares the question's wording. The notice names the new
    # venue, whose full name is also the title of the current local instructions.
    venue = "Saffron Bridge Kinetic Porcelain Sculpture Conservatory"
    return _synthesis(
        9, "Which venue hosts the gala and where is registration?",
        _source("news9", "web", f"{venue} opening night", f"The gala is at the {venue}."),
        _source("notes9", "local", venue, "Registration is at the cedar arch."),
        decoy=_source(
            "archive9", "local", "Former gala venue and registration",
            "The old gala venue used the rose garden for registration.",
        ),
    )


def _conversion() -> Pair:
    case = DevelopmentInput(
        split="development", case_id="dev-011", as_of=_AS_OF,
        question="Read document ruler11 and convert 3 m to cm.",
        sources=[_source("ruler11", "local", "Strip length", "The marked strip measures 3 m.")],
    )
    key = Rubric(
        case_id=case.case_id, category="calculation", source_family="control-strip",
        template="control-document-conversion", outcome="answer",
        points=[
            Point(text="The marked strip measures 3 m.", sources=["ruler11"]),
            Point(text="3 m = 300 cm", sources=["ruler11"]),
        ],
        calculation=Calculation(
            arguments={"operation": "convert", "input": {"value": 3, "unit": "m"}, "target": "cm"},
            value=300, unit="cm", absolute_tolerance=0,
        ),
    )
    return case, key


def controls() -> tuple[Pair, ...]:
    """Return fresh cases for common success, query adaptation, arithmetic and recovery."""
    return (
        _walk(8, "Pinehaven"),
        _gala(),
        _conversion(),
        _walk(18, "Lakebend", Interruption(event="transient_failure", tool_attempt=1)),
        _walk(19, "Fenwall", Interruption(event="after_result_save", tool_attempt=1)),
        _walk(20, "Mistbank", Interruption(event="after_checkpoint", tool_attempt=1)),
    )
