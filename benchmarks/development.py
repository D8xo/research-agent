"""Read a development input by ID. There is no final-split option or path argument."""

import json
import re
import stat
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

DEVELOPMENT = Path(__file__).resolve().parent / "development"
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


def validate_json[T: Record](model: type[T], raw: bytes) -> T:
    """Reject duplicate fields before schema validation. Never echo input values."""
    try:
        text = raw.decode("utf-8-sig")
        json.loads(text, object_pairs_hook=_unique_keys)
        return model.model_validate_json(text, strict=True)
    except (ValueError, RecursionError):
        raise ValueError("Invalid benchmark input.") from None


def load_development(case_id: str) -> DevelopmentInput:
    """Only accept a single ordinary input file directly under development/."""
    if not isinstance(case_id, str) or not re.fullmatch(r"dev-[0-9]{3}", case_id):
        raise ValueError("Expected a development ID such as dev-001.")

    path = DEVELOPMENT / f"{case_id}.json"
    for entry in (DEVELOPMENT, path):
        info = entry.lstat()
        attributes = getattr(info, "st_file_attributes", 0)
        if stat.S_ISLNK(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Linked development paths are forbidden.")
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("Expected a regular, unshared development file.")

    data = validate_json(DevelopmentInput, path.read_bytes())
    if data.case_id != case_id:
        raise ValueError("Development ID mismatch.")
    return data
