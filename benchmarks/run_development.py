"""Development scorer. No arbitrary paths, configuration selector or final split."""

import json
import sys
from collections.abc import Iterator
from dataclasses import asdict
from typing import Literal

from pydantic import Field

from .development import DevelopmentInput, Record, load_development, validate_json
from .metrics import summarize
from .observations import Trial
from .reference import reference_trial
from .rubric import CASE_IDS, Rubric, load_rubric, validate_rubric
from .scoring import score

_MAX_BATCH_BYTES = 8 * 1024 * 1024


class Batch(Record):
    split: Literal["development"]
    trials: list[Trial] = Field(min_length=len(CASE_IDS), max_length=len(CASE_IDS))


def _workflows() -> Iterator[tuple[DevelopmentInput, Rubric]]:
    """Select only the reviewed questions and evaluation keys, in stable ID order."""
    seen = set()
    for case_id in CASE_IDS:
        case = load_development(case_id)
        key = load_rubric(case_id)
        validate_rubric(case, key)
        identities = [
            ("question", case.question), ("family", key.source_family), ("template", key.template),
            *(("source", s.source_id) for s in case.sources),
            *(("passage", s.text) for s in case.sources),
        ]
        for kind, value in identities:
            token = kind, " ".join(value.casefold().split())
            if token in seen:
                raise ValueError("Duplicate development material.")
            seen.add(token)
        yield case, key


def self_check() -> dict:
    """Check the evaluator with known answers and controlled faults. No agent runs."""
    positive = negative = 0
    for case, key in _workflows():
        trial = reference_trial(case, key)
        first = score(case, key, trial)
        if not first.passed or first != score(case, key, reference_trial(case, key)):
            raise ValueError(f"Reference scoring failed for {case.case_id}.")
        positive += 1
        if key.interruption:
            trial.fault = None
        elif key.calculation:
            trial.attempts[-1].calculation = None
        elif key.outcome != "answer":
            trial.outcome = "answer"
        elif key.category == "synthesis":
            trial.claims.pop()
        else:
            trial.claims[0].citations.clear()
        if score(case, key, trial).passed:
            raise ValueError(f"Negative control passed for {case.case_id}.")
        negative += 1
    return {
        "mode": "reference_check", "workflows": len(CASE_IDS),
        "reference_passes": positive, "negative_rejections": negative,
    }


def score_batch(trials: list[Trial]) -> dict:
    """Score exactly one complete configuration, including failed attempts."""
    by_case = {trial.case_id: trial for trial in trials}
    if len(trials) != len(CASE_IDS) or set(by_case) != set(CASE_IDS):
        raise ValueError("Expected one trial for each reviewed development ID.")
    if len({trial.run_id for trial in trials}) != len(trials):
        raise ValueError("A run ID was reused across cases.")
    scores = [score(case, key, by_case[case.case_id]) for case, key in _workflows()]
    return {
        "mode": "development", "summary": summarize(scores),
        "cases": [
            {**asdict(item), "failures": list(item.failures), "passed": item.passed}
            for item in scores
        ],
    }


def main(argv: list[str] | None = None) -> int:
    """Use stdin for trusted evaluator observations. Never accept a dataset path."""
    args = sys.argv[1:] if argv is None else argv
    if args in (["--help"], ["-h"]):
        print("Use --self-check for reference checks or --score for one JSON batch on stdin.")
        return 0
    try:
        if args == ["--self-check"]:
            result = self_check()
        elif args == ["--score"]:
            raw = sys.stdin.buffer.read(_MAX_BATCH_BYTES + 1)
            if len(raw) > _MAX_BATCH_BYTES:
                raise ValueError("Batch too large.")
            result = score_batch(validate_json(Batch, raw).trials)
        else:
            print("Choose --self-check or --score.", file=sys.stderr)
            return 2
        print(json.dumps(result, allow_nan=False, sort_keys=True))
        return 0
    except (OSError, ValueError, ArithmeticError):
        print("Development scoring failed. Check inputs and the trial schema.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
