"""Evidence requirements for the fictional March 2026 workshop question."""

import re
from datetime import date
from decimal import Decimal

from .contracts import DocumentAccess
from .state import Evidence

_REVISION = re.compile(
    r"(?:Revision [1-9][0-9]* applies to Equipment A at Birch Quay Workshop "
    r"from 1 February 2026|Equipment A specification revision 2026)\."
)
_POWER = re.compile(
    r"Equipment A draws ([0-9]+(?:\.[0-9]+)?) kW "
    r"(?:at the electrical supply during a standard production cycle|in production)\."
)
_RATE = re.compile(
    r"(?:(?:From 1 January through 31 December 2026|In March 2026) the|The) "
    r"workshop rate is ([0-9]+(?:\.[0-9]+)?) USD per kWh(?: in (?:March )?2026)?\."
)
_RATE_PERIOD = re.compile(r"(?:This|The) rate (?:applied|applies) only in ([0-9]{4})\.")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def first_statement(row: Evidence) -> str:
    return _SENTENCE_BREAK.split(row["text"].strip(), maxsplit=1)[0]


def _published_by_march(row: Evidence) -> bool:
    published = row["published_at"]
    return published is None or date.fromisoformat(published) <= date(2026, 3, 31)


def _applicable_rate(row: Evidence) -> bool:
    # A following sentence can explicitly restrict a quoted rate to another year.
    return _published_by_march(row) and all(
        match[1] == "2026"
        for sentence in _SENTENCE_BREAK.split(row["text"].strip())
        if (match := _RATE_PERIOD.fullmatch(sentence))
    )


def power_kw(row: Evidence) -> float | None:
    match = _POWER.fullmatch(first_statement(row))
    return float(match[1]) if match else None


def tariff_rate(row: Evidence) -> float | None:
    if not _applicable_rate(row):
        return None
    match = _RATE.fullmatch(first_statement(row))
    return float(match[1]) if match else None


def _conflict(rows: list[Evidence], pattern: re.Pattern[str]) -> bool:
    # Compare like statements, excluding historical tariffs and fixed monthly charges.
    values = {
        Decimal(match[1])
        for row in rows
        if _published_by_march(row)
        for sentence in _SENTENCE_BREAK.split(row["text"].strip())
        if (match := pattern.fullmatch(sentence))
    }
    return len(values) > 1


def workshop_issue(rows: list[Evidence], access: DocumentAccess) -> str | None:
    """Check each collection stage before spending a call on the next one."""
    if not rows:
        return "No workshop evidence was found."
    revision = rows[0]
    if (
        revision["section"] != "revision" or not _published_by_march(revision)
        or not _REVISION.fullmatch(first_statement(revision))
    ):
        return "I could not confirm which Equipment A specification applies in March 2026."
    if "power" not in access.get(revision["source"], ()):
        return "The selected specification has no approved power section."
    if len(rows) == 1:
        return None

    power = rows[1]
    if (
        power["section"] != "power" or power["source"] != revision["source"]
        or not _published_by_march(power) or power_kw(power) is None
    ):
        return "I could not verify a power rating for Equipment A in the selected specification."
    if _conflict(rows, _POWER):
        return "The evidence gives conflicting power ratings for Equipment A."
    if len(rows) == 2:
        return None

    if _conflict([row for row in rows if _applicable_rate(row)], _RATE):
        return "The evidence gives conflicting workshop electricity rates for March 2026."
    tariff = next((row for row in rows[2:] if row["evidence_id"] == "web:tariff-2026"), None)
    if tariff is None or tariff_rate(tariff) is None:
        return "I could not verify the workshop electricity rate for March 2026."
    return None
