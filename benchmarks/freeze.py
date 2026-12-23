"""Validate a public receipt or freeze and verify private JSON supplied on stdin."""

import argparse
import hashlib
import json
import os
import stat
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field, FiniteFloat

from .development import Record, Snapshot, Text, validate_json

ROOT = Path(__file__).absolute().parent
MANIFEST = ROOT / "manifest.json"
RUBRIC = ROOT / "protocol.md"
CATEGORIES = ("freshness", "retrieval", "synthesis", "calculation", "insufficient", "recovery")
COUNTS = dict.fromkeys(CATEGORIES, 10)
MAX_BYTES = 32 * 1024 * 1024
_MAX_RECEIPT = 4 * 1024
_MAX_PROTOCOL = 64 * 1024


class PublicManifest(Record):
    version: Literal["v1"]
    total: int
    counts: dict[str, int]
    private_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _read_public(path: Path, limit: int) -> bytes:
    """Read only an ordinary, unshared public file within a fixed byte budget."""
    parent = path.parent.lstat()
    if (
        not stat.S_ISDIR(parent.st_mode)
        or getattr(parent, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Expected an ordinary public benchmark directory.")
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError("Expected an ordinary, unshared public benchmark file.")
    if info.st_size > limit:
        raise ValueError("Public benchmark file too large.")
    with path.open("rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise ValueError("Public benchmark file changed before opening.")
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Public benchmark file too large.")
    return raw


def _public_text(path: Path, limit: int) -> str:
    # Preserve the original text-mode handling of Windows and Unix line endings.
    return _read_public(path, limit).decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def protocol_digest() -> str:
    text = _public_text(RUBRIC, _MAX_PROTOCOL)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verified_public() -> PublicManifest:
    """Validate the aggregate receipt against the protocol without private input."""
    public = validate_json(PublicManifest, _read_public(MANIFEST, _MAX_RECEIPT))
    if public.total != sum(COUNTS.values()) or public.counts != COUNTS:
        raise ValueError("Incorrect workflow counts.")
    if public.protocol_sha256 != protocol_digest():
        raise ValueError("Protocol digest mismatch.")
    return public


def check_public() -> None:
    """Check the public receipt without requesting or reading the private batch."""
    verified_public()


class Target(Record):
    value: FiniteFloat
    unit: Text
    absolute_tolerance: FiniteFloat = Field(ge=0)


class Reference(Record):
    outcome: Literal["answer", "abstain", "clarify"]
    required_points: list[Text] = Field(min_length=1)
    required_sources: list[Text]
    numbers: list[Target]


class Interruption(Record):
    event: Literal["after_result_save", "after_checkpoint", "transient_failure"]
    tool_attempt: int = Field(ge=1, le=12)


class Case(Record):
    case_id: Text
    category: Text
    source_family: Text
    template: Text
    as_of: date
    question: Text
    sources: list[Snapshot] = Field(max_length=100)
    reference: Reference
    interruption: Interruption | None


class Holdout(Record):
    version: Literal["v1"]
    split: Literal["final"]
    cases: list[Case] = Field(min_length=60, max_length=60)


def _check_case(case: Case) -> None:
    sources = {s.source_id: s for s in case.sources}
    ref = case.reference
    required = set(ref.required_sources)
    if len(sources) != len(case.sources) or len(required) != len(ref.required_sources):
        raise ValueError("Duplicate evidence ID.")
    if not required.issubset(sources):
        raise ValueError("Reference has missing evidence.")
    for source in case.sources:
        if source.captured_on > case.as_of or (
            source.published_on and source.published_on > source.captured_on
        ):
            raise ValueError("Inconsistent snapshot dates.")
    if (case.category == "insufficient") != (ref.outcome in {"abstain", "clarify"}):
        raise ValueError("Unexpected answer disposition.")
    if ref.outcome == "answer" and not required:
        raise ValueError("A supported answer requires evidence.")
    if case.category == "freshness" and not any(
        sources[key].kind == "web" and sources[key].published_on for key in required
    ):
        raise ValueError("Missing dated web evidence.")
    if case.category == "retrieval" and not any(sources[key].kind == "local" for key in required):
        raise ValueError("Missing local evidence.")
    if case.category == "synthesis" and len({sources[key].locator for key in required}) < 2:
        raise ValueError("Synthesis requires multiple sources.")
    if case.category == "calculation" and not ref.numbers:
        raise ValueError("Missing numerical target.")
    if (case.category == "recovery") != (case.interruption is not None):
        raise ValueError("Invalid interruption schedule.")


def make_manifest(raw: bytes) -> dict:
    """Bind the exact private bytes and the public scoring protocol to one version."""
    if len(raw) > MAX_BYTES:
        raise ValueError("Input too large.")
    batch = validate_json(Holdout, raw)

    if Counter(case.category for case in batch.cases) != COUNTS:
        raise ValueError("Invalid category counts.")
    if len({case.case_id.casefold() for case in batch.cases}) != 60:
        raise ValueError("Duplicate case ID.")
    if len({" ".join(case.question.casefold().split()) for case in batch.cases}) != 60:
        raise ValueError("Duplicate question.")
    for case in batch.cases:
        _check_case(case)

    return {
        "version": batch.version,
        "total": len(batch.cases),
        "counts": COUNTS.copy(),
        "private_sha256": hashlib.sha256(raw).hexdigest(),
        "protocol_sha256": protocol_digest(),
    }


def run(action: str, raw: bytes) -> None:
    manifest = make_manifest(raw)
    public = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if action == "freeze":
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as file:
            file.write(public)
    elif action == "verify":
        if _public_text(MANIFEST, _MAX_RECEIPT) != public:
            raise ValueError("Manifest mismatch.")
    else:
        raise ValueError("Unknown action.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "verify", "check-public"))
    args = parser.parse_args()
    try:
        if args.action == "check-public":
            check_public()
            print("Public counts and protocol match. Private data was not checked.")
            return 0
        run(args.action, sys.stdin.buffer.read(MAX_BYTES + 1))
    except FileExistsError:
        print("Refused to replace a frozen manifest.", file=sys.stderr)
        return 1
    except (ValueError, OSError):
        print("Benchmark check failed. Check the inputs for this action.", file=sys.stderr)
        return 1
    print(f"{args.action} OK. 60 cases across 6 categories.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
