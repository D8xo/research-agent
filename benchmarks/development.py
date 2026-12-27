"""Read a development input by ID. There is no final-split option or path argument."""

import json
import stat
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

DEVELOPMENT = Path(__file__).resolve().parent / "development"
CASE_IDS = tuple(f"dev-{n:03d}" for n in range(1, 21))
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Snapshot(Record):
    source_id: Text
    kind: Literal["web", "local"]
    title: Text
    locator: Text
    text: Text
    published_on: date | None
    captured_on: date


class DevelopmentInput(Record):
    split: Literal["development"]
    case_id: Text
    question: Text
    as_of: date
    sources: list[Snapshot] = Field(max_length=100)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Repeated JSON key.")
        result[key] = value
    return result


def load_unique_json(raw: bytes) -> tuple[str, object]:
    """Decode UTF-8 JSON and refuse repeated keys."""
    text = raw.decode("utf-8-sig")
    return text, json.loads(text, object_pairs_hook=_unique_keys)


def validate_json[T: Record](model: type[T], raw: bytes) -> T:
    """Reject duplicate fields before schema validation. Never echo input values."""
    try:
        text, _ = load_unique_json(raw)
        return model.model_validate_json(text, strict=True)
    except (ValueError, RecursionError):
        raise ValueError("Invalid benchmark input.") from None


def _check_case_id(case_id: str) -> None:
    # Reject subclasses before comparison or formatting can invoke their methods.
    if type(case_id) is not str or case_id not in CASE_IDS:
        raise ValueError("Expected a known development ID.")


def _check_file(path: Path, kind: Literal["development", "rubric"]) -> None:
    """Check the directory before looking up any child beneath it."""
    for entry in (path.parent, path):
        info = entry.lstat()
        attributes = getattr(info, "st_file_attributes", 0)
        if stat.S_ISLNK(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Linked {kind} paths are forbidden.")
        if entry == path.parent and not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Expected an ordinary {kind} directory.")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"Expected a regular, unshared {kind} file.")


def load_development(case_id: str) -> DevelopmentInput:
    """Only accept a single reviewed input directly under development/."""
    _check_case_id(case_id)
    path = DEVELOPMENT / f"{case_id}.json"
    _check_file(path, "development")
    data = validate_json(DevelopmentInput, path.read_bytes())
    if data.case_id != case_id:
        raise ValueError("Development ID mismatch.")
    return data
