"""Paired local evidence and resource measurements under the rules in RETRIEVAL.md."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite
from statistics import median
from sys import float_info

_MIB = 1024**2


@dataclass(frozen=True)
class Sample:
    """One build, a stable ranking and three timed queries for one question."""

    hits: tuple[str, ...]
    build_ms: float
    query_ms: tuple[float, float, float]
    index_bytes: int
    encoder_peak_bytes: int


def _identifier(value: object) -> bool:
    return type(value) is str and bool(value) and value == value.strip()


def _resources(samples: dict[str, Sample], *, encoder: bool) -> dict:
    for sample in samples.values():
        if (
            not isinstance(sample, Sample) or type(sample.hits) is not tuple
            or len(sample.hits) > 3 or not all(map(_identifier, sample.hits))
            or len(set(sample.hits)) != len(sample.hits)
        ):
            raise ValueError("Expected up to three distinct ranked passage IDs.")
        if type(sample.query_ms) is not tuple or len(sample.query_ms) != 3:
            raise ValueError("Expected three timed queries per question.")
        for ms in (sample.build_ms, *sample.query_ms):
            if type(ms) not in (int, float) or not 0 <= ms <= float_info.max:
                raise ValueError("Expected finite nonnegative timings.")
        if (
            type(sample.index_bytes) is not int or sample.index_bytes < 0
            or type(sample.encoder_peak_bytes) is not int or sample.encoder_peak_bytes < 0
            or (encoder and (sample.index_bytes == 0 or sample.encoder_peak_bytes == 0))
        ):
            raise ValueError("Invalid index or encoder memory measurement.")

    builds = [s.build_ms for s in samples.values()]
    queries = sorted(ms for s in samples.values() for ms in s.query_ms)
    build_median, query_median = median(builds), median(queries)
    if not isfinite(build_median) or not isfinite(query_median):
        raise ValueError("Timing median overflowed.")
    return {
        "median_build_ms": build_median,
        "max_build_ms": max(builds),
        "median_query_ms": query_median,
        "p95_query_ms": queries[ceil(0.95 * len(queries)) - 1],
        "max_index_bytes": max(s.index_bytes for s in samples.values()),
        "encoder_peak_bytes": max(s.encoder_peak_bytes for s in samples.values()),
    }


def compare(
    required: dict[str, frozenset[str]],
    tfidf: dict[str, Sample],
    minilm: dict[str, Sample],
    *,
    extra_bytes: int,
) -> dict:
    """Score matched questions. Only the candidate must clear the resource thresholds."""
    if not required or required.keys() != tfidf.keys() or required.keys() != minilm.keys():
        raise ValueError("Expected identical nonempty question sets.")
    for case_id, targets in required.items():
        if (
            not _identifier(case_id) or type(targets) is not frozenset
            or not targets or not all(map(_identifier, targets))
        ):
            raise ValueError("Each question must have at least one required local passage.")
    if type(extra_bytes) is not int or extra_bytes <= 0:
        raise ValueError("Expected measured additional installed bytes.")

    baseline = _resources(tfidf, encoder=False)
    candidate = _resources(minilm, encoder=True)
    reasons = []
    paired = {}
    for k in (1, 3):
        # Exact fractions avoid rounding a ten-point improvement below its threshold.
        recalls = []
        for samples, summary in ((tfidf, baseline), (minilm, candidate)):
            values = [
                Fraction(len(targets.intersection(samples[q].hits[:k])), len(targets))
                for q, targets in required.items()
            ]
            summary[f"recall_at_{k}"] = float(sum(values) / len(required))
            summary[f"supported_at_{k}"] = values.count(1)
            recalls.append(values)
        previous, current = recalls
        gain = (sum(current) - sum(previous)) / len(required)
        pairs = list(zip(previous, current, strict=True))
        paired[f"at_{k}"] = {
            "wins": sum(a < b for a, b in pairs),
            "ties": sum(a == b for a, b in pairs),
            "losses": sum(a > b for a, b in pairs),
            "support_gains": sum(a < b == 1 for a, b in pairs),
            "support_losses": sum(b < a == 1 for a, b in pairs),
            "recall_gain": float(gain),
        }
        if k == 1 and gain < Fraction(1, 10):
            reasons.append("Recall at rank 1 improved by less than ten percentage points.")
        if k == 3 and gain < 0:
            reasons.append("Mean recall at rank 3 decreased.")

    if candidate["supported_at_1"] - baseline["supported_at_1"] < 2:
        reasons.append("Fewer than two additional questions were fully supported at rank 1.")
    if paired["at_3"]["support_losses"]:
        reasons.append("At least one question lost full support at rank 3.")
    if candidate["p95_query_ms"] > 500:
        reasons.append("Query p95 exceeded 500 ms.")
    if candidate["max_build_ms"] > 5000:
        reasons.append("The slowest index build exceeded 5 seconds.")
    if candidate["max_index_bytes"] > _MIB:
        reasons.append("The numeric index exceeded 1 MiB.")
    if candidate["encoder_peak_bytes"] > 512 * _MIB:
        reasons.append("The encoder working set exceeded 512 MiB.")
    if extra_bytes > 100 * _MIB:
        reasons.append("Additional installed files exceeded 100 MiB.")

    return {
        "questions": len(required), "tfidf": baseline, "minilm": candidate,
        "paired": paired, "extra_bytes": extra_bytes,
        "recommendation": "tfidf" if reasons else "minilm", "reasons": reasons,
    }
