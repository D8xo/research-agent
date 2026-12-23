"""Exercise the reviewed development set with synthetic evaluator observations."""

import io
import json
import sys
from pathlib import Path

import pytest

from benchmarks.development import load_development
from benchmarks.reference import reference_trial
from benchmarks.rubric import load_rubric
from benchmarks.run_development import main, score_batch, self_check

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
IDS = tuple(f"dev-{i:03d}" for i in range(1, 21))
CATEGORIES = ("freshness", "retrieval", "synthesis", "calculation", "insufficient", "recovery")
INPUTS = {ROOT / "development" / f"{key}.json" for key in IDS}
KEYS = {ROOT / "keys" / f"{name}.json" for name in CATEGORIES}


@pytest.fixture
def trials():
    return [reference_trial(load_development(key), load_rubric(key)) for key in IDS]


def test_reference_checks_and_scoring_read_only_reviewed_files(monkeypatch, trials):
    # Allow only these exact paths, before opening a file or checking its metadata.
    allowed = INPUTS | KEYS
    directories = {ROOT / "development", ROOT / "keys"}
    opened = set()
    original_open, original_lstat = Path.open, Path.lstat

    def guarded_open(path, *args, **kwargs):
        if path not in allowed:
            raise AssertionError("Unexpected data read")
        opened.add(path)
        return original_open(path, *args, **kwargs)

    def guarded_lstat(path):
        if path not in allowed and path not in directories:
            raise AssertionError("Unexpected metadata read")
        return original_lstat(path)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", guarded_open)
        patch.setattr(Path, "lstat", guarded_lstat)
        first = self_check()
        assert opened == allowed
        opened.clear()
        result = score_batch(trials)
        assert opened == allowed
        assert self_check() == first
        assert score_batch(trials[::-1]) == result

    assert first == {
        "mode": "reference_check", "workflows": 20, "reference_passes": 20,
        "negative_rejections": 20,
    }
    assert result["mode"] == "development"
    assert [item["case_id"] for item in result["cases"]] == list(IDS)
    assert all(item["passed"] and not item["failures"] for item in result["cases"])
    summary = result["summary"]
    assert summary["attempted"] == summary["passed"] == 20
    assert set(summary["by_category"]) == set(CATEGORIES)
    assert summary["median_latency_ms"] is summary["total_cost_usd"] is None


def test_stdin_scores_a_complete_batch_and_keeps_failed_cases(trials, monkeypatch, capsys):
    trials[-1].fault = None
    rows = [trial.model_dump(mode="json") for trial in trials]
    raw = json.dumps({"split": "development", "trials": rows}).encode()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw)))
    assert main(["--score"]) == 0
    out = capsys.readouterr()
    assert not out.err and json.loads(out.out) == score_batch(trials)
    assert json.loads(out.out)["summary"]["passed"] == 19


@pytest.mark.parametrize("data", [
    b'{"split":"final","trials":[]}',
    b'{"split":"development","trials":[],"trials":[]}',
    b'{"split":"development","trials":[],"reference":"private-marker"}',
    b"private-marker",
])
def test_bad_batch_or_path_never_loads_development_data(data, monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("Bad batch reached an input file")

    monkeypatch.setattr("benchmarks.run_development.load_development", forbidden)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
    assert main(["--score", "private-marker"]) == 2
    assert main(["--score"]) == 1
    out = capsys.readouterr()
    assert not out.out and out.err and "private-marker" not in out.err


def test_inputs_and_results_do_not_export_scorer_labels(trials):
    report = json.dumps(score_batch(trials), allow_nan=False)
    for trial in trials:
        case = load_development(trial.case_id)
        assert set(case.model_dump()) == {"split", "case_id", "question", "as_of", "sources"}
        assert case.split == "development"
        for source in case.sources:
            assert set(source.model_dump()) == {
                "source_id", "kind", "title", "locator", "text", "published_on", "captured_on",
            }
        rubric = load_rubric(trial.case_id)
        hidden = [case.question, rubric.template, rubric.source_family, trial.run_id]
        for point in rubric.points:
            hidden.extend([point.text, *point.aliases, *point.sources])
        assert all(json.dumps(label) not in report for label in hidden)


def test_failed_trials_stay_in_the_denominator_and_report(trials):
    trials[0].claims[0].citations.clear()
    trials[1].unresolved_error = True
    report = score_batch(trials)
    assert report == score_batch(trials)
    summary = report["summary"]
    assert len(report["cases"]) == summary["attempted"] == 20
    assert summary["passed"] == 18 and summary["completion_rate"] == 0.9
    assert summary["failure_causes"] == {"citation": 1, "execution": 1}
    failed = {row["case_id"]: row["failures"] for row in report["cases"] if not row["passed"]}
    assert failed == {"dev-001": ["citation"], "dev-002": ["execution"]}
    assert summary["tool_attempts"] == sum(len(trial.attempts) for trial in trials)


@pytest.mark.parametrize("defect", ["incomplete", "case", "run", "dev-021", "external-001"])
def test_incomplete_repeated_or_unreviewed_workflows_are_rejected(trials, defect):
    if defect == "incomplete":
        trials.pop()
    elif defect == "case":
        trials[-1].case_id = trials[0].case_id
    elif defect == "run":
        trials[-1].run_id = trials[0].run_id
    else:
        trials[-1].case_id = defect
    with pytest.raises(ValueError):
        score_batch(trials)
