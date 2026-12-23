"""Shared checks for the application's bundled offline samples."""

import json
import re
import stat
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, Field, TypeAdapter

MAX_SAMPLE_BYTES = 2 * 1024 * 1024

# Preserve tabs, LF and CRLF. Exclude terminal commands, cursor movement
# and directional formatting controls without restricting natural scripts.
_UNSAFE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]"
    r"|\r(?!\n)"
)


def _safe_text(value: str) -> str:
    if _UNSAFE.search(value):
        raise ValueError("Unsafe control character in sample text.")
    return value


Title = Annotated[str, Field(pattern=r"\S", max_length=512), AfterValidator(_safe_text)]
Text = Annotated[str, Field(pattern=r"\S", max_length=65_536), AfterValidator(_safe_text)]


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON field.")
        fields[key] = value
    return fields


def parse_sample[T](data: bytes, schema: TypeAdapter[T]) -> T:
    if not isinstance(data, bytes) or len(data) > MAX_SAMPLE_BYTES:
        raise ValueError("Expected a bounded sample in bytes.")
    # Reject repeated keys before the schema parser can overwrite them.
    json.loads(data, object_pairs_hook=_unique_fields)
    return schema.validate_json(data, strict=True)


def read_sample(path: Path) -> bytes:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Expected an ordinary, unlinked sample collection.")
    if info.st_size > MAX_SAMPLE_BYTES:
        raise ValueError("Sample file is too large.")
    # Bound the read even if the file grows after the metadata check.
    with path.open("rb") as stream:
        data = stream.read(MAX_SAMPLE_BYTES + 1)
    if len(data) > MAX_SAMPLE_BYTES:
        raise ValueError("Sample file is too large.")
    return data
