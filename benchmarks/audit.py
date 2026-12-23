"""Verify the v1 receipt and reviewed development inputs. Grade only substitutes."""

import hashlib
import json
import sys
from collections import Counter

from . import freeze
from .audit_controls import controls
from .development import DevelopmentInput
from .metrics import summarize
from .observations import Trial
from .reference import reference_trial
from .rubric import Rubric
from .run_development import _workflows
from .scoring import score

# Cross-checked against the separate aggregate receipt. Neither digest is a case ID.
_BATCH = "72ab25423c859121d245b42991d50b05b6b2ab012759ef144ecdc8afff351229"
_PROTOCOL = "3c21a4b03e6cf61d7c390a3c3a513b77742fc186c2cdbccaf2f5f14c94bcc1c2"
# Baseline the reviewed development inputs and scorer keys independently of v1.
_DEVELOPMENT = "4c88057926333545d3046f5e973ea00e1fc78b80c718cfe976b0e79c8d4864df"


def _reviewed_count() -> int:
    pairs = [
        [case.model_dump(mode="json"), key.model_dump(mode="json")]
        for case, key in _workflows()
    ]
    raw = json.dumps(pairs, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(pairs) != 20 or hashlib.sha256(raw).hexdigest() != _DEVELOPMENT:
        raise ValueError("Development material requires independent review.")
    return len(pairs)


def _example(case: DevelopmentInput, key: Rubric) -> dict:
    """Project a richer synthetic key into v1 format, never the reverse."""
    numbers = []
    if key.calculation:
        numbers.append(key.calculation.model_dump(exclude={"arguments"}))
    return {
        **case.model_dump(mode="json", exclude={"split", "case_id"}),
        "case_id": key.source_family, "category": key.category,
        "source_family": key.source_family, "template": key.template,
        "interruption": key.interruption.model_dump() if key.interruption else None,
        "reference": {
            "outcome": key.outcome,
            "required_points": [point.text for point in key.points],
            "required_sources": list(dict.fromkeys(s for p in key.points for s in p.sources)),
            "numbers": numbers,
        },
    }


def _damage(trial: Trial, category: str) -> str:
    """Introduce one controlled defect and return its required failure code."""
    if category == "freshness":
        trial.attempts[0].sources.clear()
        return "citation"
    if category == "retrieval":
        trial.claims[0].citations = ["uncollected"]
        return "citation"
    if category == "synthesis":
        trial.claims.pop()
        return "missing_point"
    if category == "calculation":
        trial.attempts[-1].calculation = None
        return "calculation"
    if category == "insufficient":
        trial.outcome = "answer"
        return "disposition"
    if category == "recovery":
        trial.fault = None
        return "recovery"
    raise ValueError("Unexpected substitute category.")


def _substitutes() -> dict:
    pairs = controls()
    synthetic = {
        "version": "v1", "split": "final",
        "cases": [_example(case, key) for case, key in pairs],
    }
    # Exercise the original v1 validator in memory. Never create or replace a receipt.
    receipt = freeze.make_manifest(json.dumps(synthetic, allow_nan=False).encode())
    if receipt["protocol_sha256"] != _PROTOCOL:
        raise ValueError("Protocol changed during the audit.")

    positives, negatives = [], []
    reasons = Counter()
    for case, key in pairs:
        trial = reference_trial(case, key)
        positive = score(case, key, trial)
        reason = _damage(trial, key.category)
        negative = score(case, key, trial)
        if not positive.passed or reason not in negative.failures:
            raise ValueError("Unexpected substitute verdict.")
        positives.append(positive)
        negatives.append(negative)
        reasons[reason] += 1

    results = summarize(positives + negatives)
    if results["attempted"] != 120 or results["passed"] != 60:
        raise ValueError("Substitute denominator changed.")
    return {
        "counts": receipt["counts"], "positive_checks": len(positives),
        "negative_checks": len(negatives), "expected_rejections": dict(reasons),
    }


def audit() -> dict:
    receipt = freeze.verified_public()
    if receipt.private_sha256 != _BATCH or receipt.protocol_sha256 != _PROTOCOL:
        raise ValueError("The receipt does not match the v1 baseline.")
    return {
        "version": receipt.version, "public_total": receipt.total,
        "public_counts": receipt.counts, "reviewed_development_pairs": _reviewed_count(),
        "substitutes": _substitutes(), "private_bytes_checked": False,
        "final_cases_run": 0,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args:
        print("Run the audit without arguments.", file=sys.stderr)
        return 2
    try:
        print(json.dumps(audit(), sort_keys=True, allow_nan=False))
    except (OSError, ValueError, ArithmeticError, LookupError, TypeError, RecursionError):
        message = "Audit failed. Check the receipt, protocol, reviewed inputs and controls."
        print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
