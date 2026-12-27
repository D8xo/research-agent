"""The v2 final-case format and its validation. Problems never include case content."""

import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import Field, TypeAdapter, ValidationError

from research_agent._samples import read_sample
from research_agent.contracts import Identifier
from research_agent.documents import DocumentRegistry
from research_agent.web_search import RecordedWebSearch

from .comparison_inputs import document_record, web_record
from .development import (
    CASE_IDS, DevelopmentInput, Record, Snapshot, Text, load_development, load_unique_json,
)
from .rubric import (
    CATEGORIES, FINAL_IDS, Calculation, Interruption, Point, Rubric, load_rubric, pair_problems,
)

PER_CATEGORY = 10
# Minimum mix, checked once every category is full.
MIN_MIX = 3
_DEMO = Path(__file__).resolve().parents[1] / "research_agent"
# The demo question lives in code and documentation, not in the sample files.
_DEMO_QUESTION = "How much does it cost to run Equipment A for 8 hours in March 2026?"
_NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?")
_QUESTION_OVERLAP = 0.7
_TEXT_OVERLAP = 0.6
# Locator forms promised to the curator in curator-v2.md.
_LOCATORS = {
    "web": re.compile(r"https://(?:[a-z0-9-]+\.)+example(?:/[a-z0-9./-]*)?"),
    "local": re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}#[a-z0-9][a-z0-9_-]{0,63}"),
}
_IDENTIFIER = TypeAdapter(Identifier)

Category = Literal[
    "freshness", "retrieval", "synthesis", "calculation", "insufficient", "recovery"
]


class FinalCase(Record):
    case_id: Annotated[str, Field(pattern=r"^final-(00[1-9]|0[1-5][0-9]|060)$")]
    category: Category
    source_family: Text
    template: Text
    question: Text
    as_of: date
    sources: list[Snapshot] = Field(max_length=100)
    outcome: Literal["answer", "abstain", "clarify"]
    points: list[Point] = Field(min_length=1)
    calculation: Calculation | None
    interruption: Interruption | None


class FinalSet(Record):
    version: Literal["v2"]
    split: Literal["final"]
    cases: list[FinalCase]


class FinalInput(DevelopmentInput):
    """What the agent side may see of a final case."""

    split: Literal["final"]


assert get_args(Category) == CATEGORIES
# Only these names may appear in an error location. Anything else came from the file.
_FIELDS = {
    name for model in (FinalCase, Snapshot, Point, Calculation, Interruption)
    for name in model.model_fields
}


def as_pair(case: FinalCase) -> tuple[FinalInput, Rubric]:
    """Split one case into the agent-facing input and the scorer-only key."""
    data = case.model_dump()
    return (
        FinalInput(split="final", **{
            k: data[k] for k in ("case_id", "question", "as_of", "sources")
        }),
        Rubric(**{k: data[k] for k in Rubric.model_fields}),
    )


def canonical(cases: list[FinalCase]) -> bytes:
    """Deterministic bytes for a set, independent of part order and formatting."""
    ordered = sorted(cases, key=lambda case: case.case_id)
    data = FinalSet(version="v2", split="final", cases=ordered).model_dump(mode="json")
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def _rows(raw: bytes) -> list:
    """Accept either a whole set object or a bare array of cases."""
    _, data = load_unique_json(raw)
    if type(data) is dict:
        if (
            data.keys() != {"version", "split", "cases"}
            or data["version"] != "v2" or data["split"] != "final"
        ):
            raise LookupError
        data = data["cases"]
    if type(data) is not list:
        raise LookupError
    return data


def _schema_problems(error: ValidationError) -> Iterator[str]:
    for item in error.errors(include_input=False, include_context=False, include_url=False):
        where = ".".join(
            str(part) if type(part) is int or part in _FIELDS else "<unknown field>"
            for part in item["loc"]
        )
        yield f"{where or 'case'}: {item['type']}"


def parse_parts(parts: list[bytes]) -> tuple[list[FinalCase], list[str]]:
    """Merge the parts, keeping every readable case and reporting every unreadable one."""
    cases, problems = [], []
    for number, raw in enumerate(parts, 1):
        try:
            rows = _rows(raw)
        except json.JSONDecodeError as error:
            problems.append(
                f"file {number}: not valid JSON at line {error.lineno}, column {error.colno}"
            )
            continue
        except LookupError:
            problems.append(f"file {number}: expected a v2 final set or an array of cases")
            continue
        except (ValueError, RecursionError):
            problems.append(f"file {number}: not UTF-8, repeated JSON key, or unreadable value")
            continue
        for index, row in enumerate(rows, 1):
            case_id = row.get("case_id") if type(row) is dict else None
            known = type(case_id) is str and case_id in FINAL_IDS
            name = f"case {case_id}" if known else f"file {number}, entry {index}"
            try:
                cases.append(FinalCase.model_validate_json(json.dumps(row), strict=True))
            except ValidationError as error:
                problems.extend(f"{name}: {problem}" for problem in _schema_problems(error))
            except (ValueError, RecursionError):
                problems.append(f"{name}: unreadable value")
    return cases, problems


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.casefold()))


def _near(words: frozenset[str], others: list[frozenset[str]], threshold: float) -> bool:
    return any(
        words | other and len(words & other) / len(words | other) >= threshold
        for other in others
    )


@dataclass
class _Reserved:
    """Development and demo material that a final case may not reuse."""

    questions: list[str]
    texts: list[str]
    families: set[str]
    templates: set[str]

    def __post_init__(self):
        self.question_words = [_words(q) for q in self.questions]
        self.text_words = [_words(t) for t in self.texts]
        self.questions = {_normalized(q) for q in self.questions}
        self.texts = {_normalized(t) for t in self.texts}


def _reserved() -> _Reserved:
    inputs = [load_development(case_id) for case_id in CASE_IDS]
    keys = [load_rubric(case_id) for case_id in CASE_IDS]
    documents = json.loads(read_sample(_DEMO / "sample_documents.json"))
    web = json.loads(read_sample(_DEMO / "sample_web_search.json"))
    return _Reserved(
        questions=[_DEMO_QUESTION, *(case.question for case in inputs)],
        texts=[
            *(source.text for case in inputs for source in case.sources),
            *(section["text"] for doc in documents for section in doc["sections"]),
            *(source["text"] for source in web["sources"]),
        ],
        families={_normalized(key.source_family) for key in keys},
        templates={_normalized(key.template) for key in keys},
    )


def _loads(source: Snapshot) -> bool:
    """Whether the offline tools accept this snapshot."""
    try:
        if source.kind == "local":
            DocumentRegistry(json.dumps([document_record(source)]).encode())
        else:
            record = web_record(source)
            response = {
                "query": "load check", "elapsed_seconds": 0.0, "source_ids": [source.source_id],
            }
            RecordedWebSearch(
                json.dumps({"sources": [record], "responses": [response]}).encode()
            )
    except ValueError:
        return False
    return True


def _is_identifier(value: str) -> bool:
    try:
        _IDENTIFIER.validate_python(value, strict=True)
    except ValidationError:
        return False
    return True


def _interruption_problems(case: FinalCase) -> Iterator[str]:
    fault = case.interruption
    if fault is None:
        return
    cited = {sid for point in case.points for sid in point.sources}
    kinds = {source.kind for source in case.sources if source.source_id in cited}
    if fault.event == "transient_failure":
        if fault.tool_attempt != 1:
            yield "A transient failure must use tool_attempt 1."
        if "web" not in kinds:
            yield "A transient failure requires a web source cited by a point."
    elif fault.tool_attempt > 2:
        yield "A saved-result or checkpoint stop must use tool_attempt 1 or 2."
    elif fault.tool_attempt == 2 and kinds != {"web", "local"}:
        yield "A stop at tool_attempt 2 requires a cited web source and a cited local source."


def _source_problems(case: FinalCase) -> Iterator[str]:
    if not 2 <= len(case.sources) <= 5:
        yield "A case requires 2 to 5 sources."
    titles, locators = set(), set()
    for number, source in enumerate(case.sources, 1):
        name = f"Source {number}:"
        if not _is_identifier(source.source_id):
            yield f"{name} source_id is not a valid identifier."
        elif not _LOCATORS[source.kind].fullmatch(source.locator):
            form = "DOC#section" if source.kind == "local" else "https://….example/…"
            yield f"{name} the locator must have the form {form}."
        elif not _loads(source):
            yield f"{name} cannot load, check its locator, title, text and dates."
        if not source.title.isprintable() or len(source.title) > 500:
            yield f"{name} the title must be printable and at most 500 characters."
        if not source.text.isprintable():
            yield f"{name} the text must be a single printable line."
        if source.kind == "local" and source.published_on is None:
            yield f"{name} a local source requires published_on."
        # The agent sees these fields, while source IDs stay with the scorer.
        visible = f"{source.title} {source.locator} {source.text}".casefold()
        if re.search(rf"(?<![a-z0-9]){re.escape(source.source_id.casefold())}(?![a-z0-9])", visible):
            yield f"{name} the source_id must not appear in the title, locator or text."
        if _normalized(source.title) in titles:
            yield f"{name} the title repeats another title in this case."
        if _normalized(source.locator) in locators:
            yield f"{name} the locator repeats another locator in this case."
        titles.add(_normalized(source.title))
        locators.add(_normalized(source.locator))


def _answer_problems(case: FinalCase) -> Iterator[str]:
    """Rules from the curator brief about points and calculation references."""
    if any(not 2 <= len(point.aliases) <= 4 for point in case.points):
        yield "Every point requires 2 to 4 aliases."
    if case.outcome == "clarify" and (len(case.points) != 1 or case.points[0].sources):
        yield "A clarify case requires one point with no sources."
    if case.calculation is None:
        return
    if case.calculation.absolute_tolerance <= 0:
        yield "The absolute tolerance must be greater than zero."
    cited = {sid for point in case.points for sid in point.sources}
    written = {
        float(match.replace(",", ""))
        for source in case.sources if source.source_id in cited
        for match in _NUMBER.findall(source.text)
    }
    arguments = case.calculation.arguments
    operands = [arguments[name] for name in ("input", "other") if arguments.get(name)]
    if any(abs(operand["value"]) not in written for operand in operands):
        yield "Each calculation operand must appear as a number in a cited source."


def _case_problems(case: FinalCase, reserved: _Reserved) -> Iterator[str]:
    first = CATEGORIES.index(case.category) * PER_CATEGORY
    if case.case_id not in FINAL_IDS[first:first + PER_CATEGORY]:
        yield "The case_id is outside the range for its category."
    if not case.question.isprintable() or len(case.question) > 500:
        yield "The question must be printable and at most 500 characters."
    if len(case.points) > 3:
        yield "A case requires 1 to 3 points."
    if not all(
        phrase.isprintable() for point in case.points for phrase in (point.text, *point.aliases)
    ):
        yield "Every point and alias must be a single printable line."
    if case.category != "calculation" and case.calculation is not None:
        yield "Only calculation cases may have a calculation."
    yield from _answer_problems(case)
    yield from _source_problems(case)

    for problem in pair_problems(case, case, case.category):
        # Only our own plain messages are safe to repeat.
        yield str(problem) if type(problem) is ValueError else "Invalid reference calculation."
    yield from _interruption_problems(case)

    if _normalized(case.question) in reserved.questions:
        yield "The question reuses development material."
    elif _near(_words(case.question), reserved.question_words, _QUESTION_OVERLAP):
        yield "The question is a near duplicate of development material."
    for number, source in enumerate(case.sources, 1):
        if _normalized(source.text) in reserved.texts:
            yield f"Source {number}: the text reuses development or demo material."
        elif _near(_words(source.text), reserved.text_words, _TEXT_OVERLAP):
            yield f"Source {number}: the text nearly duplicates development or demo material."
    if _normalized(case.source_family) in reserved.families:
        yield "The source_family reuses development material."
    if _normalized(case.template) in reserved.templates:
        yield "The template reuses development material."


def _mix_problems(cases: list[FinalCase]) -> Iterator[str]:
    outcomes = Counter(case.outcome for case in cases if case.category == "insufficient")
    for outcome in ("abstain", "clarify"):
        if outcomes[outcome] < MIN_MIX:
            yield f"insufficient: at least {MIN_MIX} {outcome} cases are required."
    events = Counter(
        case.interruption.event for case in cases
        if case.category == "recovery" and case.interruption
    )
    for event in get_args(Interruption.model_fields["event"].annotation):
        if events[event] < MIN_MIX:
            yield f"recovery: at least {MIN_MIX} {event} cases are required."


@dataclass(frozen=True)
class Report:
    cases: list[FinalCase]
    counts: dict[str, int]
    problems: list[str]
    missing: list[str]

    @property
    def complete(self) -> bool:
        return not self.problems and not self.missing


def check_parts(parts: list[bytes]) -> Report:
    """Collect every problem. Shortfalls are listed apart so partial sets can be checked."""
    cases, problems = parse_parts(parts)
    reserved = _reserved()
    ids: set[str] = set()
    # First case to use each value that must be unique across the whole set.
    seen: dict[tuple[str, str], int] = {}
    for position, case in enumerate(cases):
        name = f"case {case.case_id}"
        if case.case_id in ids:
            problems.append(f"{name}: the case_id appears more than once.")
        ids.add(case.case_id)
        for field in ("question", "source_family", "template"):
            first = seen.setdefault((field, _normalized(getattr(case, field))), position)
            if first != position:
                problems.append(f"{name}: the {field} repeats case {cases[first].case_id}.")
        for number, source in enumerate(case.sources, 1):
            first = seen.setdefault(("source_id", source.source_id), position)
            # A repeat within one case is reported by the shared checks.
            if first != position:
                problems.append(
                    f"{name}: Source {number}: source_id repeats case {cases[first].case_id}."
                )
        try:
            problems.extend(f"{name}: {problem}" for problem in _case_problems(case, reserved))
        except Exception as error:  # A traceback could print case content.
            problems.append(f"{name}: could not be checked ({type(error).__name__}).")

    tally = Counter(case.category for case in cases)
    counts = {category: tally[category] for category in CATEGORIES}
    missing = []
    for category, count in counts.items():
        if count > PER_CATEGORY:
            problems.append(f"{category}: {count} cases, exactly {PER_CATEGORY} are required.")
        elif count < PER_CATEGORY:
            missing.append(f"{category}: {PER_CATEGORY - count} more needed.")
    if all(count == PER_CATEGORY for count in counts.values()):
        problems.extend(_mix_problems(cases))
    return Report(cases=cases, counts=counts, problems=problems, missing=missing)
