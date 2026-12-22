"""Shared checks for the application's bundled offline samples."""

import json
import stat
from pathlib import Path
from typing import Annotated

from pydantic import Field, TypeAdapter

# Require nonblank text without stripping or normalizing the original passage.
Text = Annotated[str, Field(pattern=r"\S")]


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("Duplicate JSON field.")
        fields[key] = value
    return fields


def parse_sample[T](data: bytes, schema: TypeAdapter[T]) -> T:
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
    return path.read_bytes()
