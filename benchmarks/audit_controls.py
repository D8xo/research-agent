"""In-memory substitutes for the protocol audit. No input or key files are read."""

from datetime import date
from typing import Literal

from .development import DevelopmentInput, Snapshot
from .rubric import Calculation, Interruption, Point, Rubric

# These slots satisfy the scorer's category check. Score each pair independently.
_SLOTS = (
    ("freshness", "dev-001"), ("retrieval", "dev-004"), ("synthesis", "dev-008"),
    ("calculation", "dev-011"), ("insufficient", "dev-015"), ("recovery", "dev-018"),
)
_AS_OF = date(2026, 3, 1)


def _pair(category: str, slot: str, variant: int) -> tuple[DevelopmentInput, Rubric]:
    code = f"{slot[-3:]}{variant:02d}"
    site = f"Test station {code}"
    sources: list[Snapshot] = []
    points: list[Point] = []
    outcome = "answer"
    calculation = interruption = None

    def add(kind: Literal["web", "local"], text: str, claim: str | None = None) -> None:
        sid = f"{kind}{code}"
        sources.append(Snapshot(
            source_id=sid, kind=kind, title=f"{site} {kind} notice",
            locator=f"https://audit.example.org/{code}" if kind == "web" else f"{sid}#notes",
            text=text, published_on=date(2026, 2, 20), captured_on=_AS_OF,
        ))
        points.append(Point(text=claim or text, sources=[sid]))

    if category == "freshness":
        question = f"Which platform is open today at {site}?"
        add("web", f"Platform {variant} is open at {site} through the end of March 2026.")
    elif category == "retrieval":
        question = f"Where does {site} store its spare flags?"
        add("local", f"{site} stores its spare flags in locker {variant}.")
    elif category == "calculation":
        question = f"How long is the signal cable at {site} in centimetres?"
        add("local", f"The signal cable at {site} measures {variant} m.",
            f"The signal cable at {site} measures {variant * 100} cm.")
        calculation = Calculation(
            arguments={"operation": "convert", "input": {"value": variant, "unit": "m"},
                       "target": "cm"},
            value=variant * 100, unit="cm", absolute_tolerance=0.01,
        )
    elif category == "insufficient" and variant % 2:
        question = f"When does the gate at {site} open?"
        outcome = "abstain"
        add("local", f"{site} has not announced an opening time for the gate.",
            f"I cannot confirm the gate opening time at {site} because it is unannounced.")
    elif category == "insufficient":
        question = f"Can I take it to {site}?"
        outcome = "clarify"
        points.append(Point(text=f"What item do you want to take to {site}?"))
    else:
        question = f"Which route serves {site} and which flag marks that route?"
        add("web", f"Route {code} serves {site}.")
        add("local", f"Flag {variant} marks route {code}.")
        if category == "recovery":
            # Query the web first. The second dispatch retrieves the local flag legend.
            events = ("transient_failure", "after_result_save", "after_checkpoint")
            event = events[(variant - 1) % len(events)]
            interruption = Interruption(
                event=event, tool_attempt=1 if event == "transient_failure" else 1 + variant % 2,
            )

    return (
        DevelopmentInput(split="development", case_id=slot, question=question,
                         as_of=_AS_OF, sources=sources),
        Rubric(case_id=slot, category=category, source_family=f"audit-site-{code}",
               template=f"audit-{category}-{variant}", outcome=outcome, points=points,
               calculation=calculation, interruption=interruption),
    )


def controls() -> tuple[tuple[DevelopmentInput, Rubric], ...]:
    """Build ten fresh pairs per category in protocol order."""
    return tuple(_pair(category, slot, n) for category, slot in _SLOTS for n in range(1, 11))
