"""Synthetic paired rankings only. No benchmark files or model assets are needed."""

import json
from dataclasses import replace

import pytest

from benchmarks.retrieval_metrics import Sample, compare

MIB = 1024**2
BASE = Sample((), 1.0, (2.0, 3.0, 4.0), 16, 0)
MODEL = Sample(("p",), 5000.0, (500.0, 500.0, 500.0), MIB, 512 * MIB)


def matched(n=2):
    required = {str(i): frozenset({"p"}) for i in range(n)}
    return required, dict.fromkeys(required, BASE), dict.fromkeys(required, MODEL)


def test_macro_recall_and_full_support_follow_ids_without_padding():
    targets = {"one": frozenset({"a", "b"}), "two": frozenset({"c"}), "three": frozenset({"d"})}
    baseline = {
        "one": replace(BASE, hits=("x", "a", "b")),
        "two": replace(BASE, hits=("c",)),
        "three": BASE,
    }
    candidate = {
        "three": replace(MODEL, hits=("d",)),
        "two": replace(MODEL, hits=("x", "c")),
        "one": replace(MODEL, hits=("a",)),
    }
    report = compare(targets, baseline, candidate, extra_bytes=1)
    assert report["questions"] == 3
    assert report["tfidf"]["recall_at_1"] == 1 / 3
    assert report["minilm"]["recall_at_1"] == 0.5
    assert report["minilm"]["supported_at_1"] == 1
    assert report["tfidf"]["supported_at_3"] == report["minilm"]["supported_at_3"] == 2
    assert report["minilm"]["recall_at_3"] == 5 / 6
    assert report["paired"]["at_3"] == {
        "wins": 1, "losses": 1, "ties": 1,
        "support_gains": 1, "support_losses": 1, "recall_gain": 1 / 6,
    }
    assert report["recommendation"] == "tfidf"
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_query_percentile_pools_all_three_trials_per_question():
    required, baseline, candidate = matched(12)
    for n, key in enumerate(required):
        times = (3 * n + 1, 3 * n + 2, 3 * n + 3)
        candidate[key] = replace(MODEL, build_ms=n, query_ms=times, index_bytes=n + 1)
    candidate["11"] = replace(candidate["11"], query_ms=(34, 500, 999))
    report = compare(required, baseline, candidate, extra_bytes=1)
    arm = report["minilm"]
    assert arm["median_query_ms"] == 18.5 and arm["p95_query_ms"] == 500
    assert arm["median_build_ms"] == 5.5 and arm["max_build_ms"] == 11
    assert arm["max_index_bytes"] == 12 and arm["encoder_peak_bytes"] == 512 * MIB
    assert report["tfidf"]["median_query_ms"] == 3
    assert report["recommendation"] == "minilm"


@pytest.mark.parametrize(("n", "expected"), [(20, "minilm"), (21, "tfidf")])
def test_ten_point_gain_and_resource_limits_are_inclusive(n, expected):
    required, baseline, candidate = matched(n)
    for i in range(n):
        if i < 4:
            baseline[str(i)] = replace(BASE, hits=("p",))
        if i >= 6:
            candidate[str(i)] = replace(MODEL, hits=())
    report = compare(required, baseline, candidate, extra_bytes=100 * MIB)
    assert report["recommendation"] == expected
    assert len(report["reasons"]) == (0 if n == 20 else 1)


def test_each_quality_gate_matters_even_when_other_gates_pass():
    required, baseline, candidate = matched(3)
    baseline["0"] = baseline["1"] = replace(BASE, hits=("x", "p"))
    required["2"] = frozenset({"p", "q"})
    baseline["2"] = replace(BASE, hits=("p",))
    candidate["2"] = replace(MODEL, hits=())
    report = compare(required, baseline, candidate, extra_bytes=1)
    assert report["paired"]["at_3"]["support_losses"] == 0
    assert report["recommendation"] == "tfidf" and len(report["reasons"]) == 1

    required, baseline, candidate = matched(3)
    baseline["0"] = replace(BASE, hits=("x", "p"))
    candidate["0"] = replace(MODEL, hits=())
    report = compare(required, baseline, candidate, extra_bytes=1)
    assert report["paired"]["at_3"]["recall_gain"] > 0
    assert report["recommendation"] == "tfidf" and len(report["reasons"]) == 1

    report = compare(*matched(1), extra_bytes=1)
    assert report["recommendation"] == "tfidf" and len(report["reasons"]) == 1


@pytest.mark.parametrize(("changes", "extra"), [
    ({"query_ms": (500, 500, 501)}, 1),
    ({"build_ms": 5000.1}, 1),
    ({"index_bytes": MIB + 1}, 1),
    ({"encoder_peak_bytes": 512 * MIB + 1}, 1),
    ({}, 100 * MIB + 1),
])
def test_any_single_resource_overrun_keeps_tfidf(changes, extra):
    required, baseline, candidate = matched()
    candidate["1"] = replace(MODEL, **changes)
    report = compare(required, baseline, candidate, extra_bytes=extra)
    assert report["recommendation"] == "tfidf" and len(report["reasons"]) == 1


@pytest.mark.parametrize("changes", [
    {"hits": ("a", "a")}, {"hits": ("a", "b", "c", "d")}, {"hits": ("",)},
    {"build_ms": -1}, {"build_ms": float("nan")}, {"query_ms": (1, 2)},
    {"query_ms": (1, float("inf"), 3)}, {"query_ms": (1, True, 3)},
    {"index_bytes": -1}, {"index_bytes": 0}, {"index_bytes": 5.5}, {"encoder_peak_bytes": 0},
])
def test_invalid_measurements_are_rejected(changes):
    required, baseline, candidate = matched()
    candidate["1"] = replace(MODEL, **changes)
    with pytest.raises(ValueError):
        compare(required, baseline, candidate, extra_bytes=1)


def test_incomplete_pairing_or_missing_targets_are_rejected():
    required, baseline, candidate = matched()
    for targets, first, second in (
        ({}, {}, {}),
        ({**required, "0": frozenset()}, baseline, candidate),
        (required, {"0": BASE}, candidate),
        (required, baseline, {"1": MODEL, "2": MODEL}),
    ):
        with pytest.raises(ValueError):
            compare(targets, first, second, extra_bytes=1)
    for invalid in (0, -1, True, None):
        with pytest.raises(ValueError):
            compare(required, baseline, candidate, extra_bytes=invalid)
