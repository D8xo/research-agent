"""Exercise the scorer boundary with synthetic inputs and temporary keys only."""

import json
import stat
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from benchmarks import rubric
from benchmarks.development import DevelopmentInput, Snapshot
from benchmarks.rubric import CASE_IDS, CATEGORIES, Rubric, load_rubric, validate_rubric


@pytest.fixture
def keys(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as directory:
        folder = Path(directory)
        monkeypatch.setattr(rubric, "KEYS", folder)
        yield folder


def entry(case_id):
    return {
        "case_id": case_id, "source_family": "sample", "template": "lookup",
        "outcome": "answer", "points": [{"text": "Blue", "sources": ["s1"]}],
    }


def sample(case_id, kind="web"):
    day = date(2026, 1, 2)
    source = Snapshot(
        source_id="s1", kind=kind, title="Color", locator="source",
        text="The color is blue.", published_on=day, captured_on=day,
    )
    return DevelopmentInput(
        split="development", case_id=case_id, question="Which color?", as_of=day, sources=[source],
    )


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_fixed_groups_and_derived_category(keys):
    offset = 0
    for name, size in zip(CATEGORIES, [3, 4, 3, 4, 3, 3], strict=True):
        ids = CASE_IDS[offset:offset + size]
        write(keys / f"{name}.json", [entry(case_id) for case_id in ids])
        for case_id in ids:
            key = load_rubric(case_id)
            assert key.category == name and key.case_id == case_id
            assert key.points[0].aliases == []
        offset += size
    assert len(CASE_IDS) == offset == 20


@pytest.mark.parametrize("case_id", ["../dev-001", "dev-000", "dev-021", "DEV-001", None])
def test_unknown_id_fails_before_file_selection(keys, case_id):
    with pytest.raises(ValueError):
        load_rubric(case_id)


@pytest.mark.parametrize("problem", [
    "order", "absent", "repeat", "extra", "duplicate", "type", "calculation",
])
def test_invalid_category_file_fails_closed_without_echoing_data(keys, problem):
    path = keys / "freshness.json"
    rows = [entry(case_id) for case_id in CASE_IDS[:3]]
    if problem == "order":
        rows.reverse()
    elif problem == "absent":
        rows.pop()
    elif problem == "repeat":
        rows[1] = rows[0]
    elif problem == "extra":
        rows[0]["category"] = "private-marker"
    elif problem == "type":
        rows[0]["interruption"] = {"event": "after_checkpoint", "tool_attempt": True}
    elif problem == "calculation":
        rows[0]["calculation"] = {
            "arguments": {"expression": "private-marker"}, "value": 1,
            "unit": "m", "absolute_tolerance": 0,
        }
    raw = json.dumps(rows)
    if problem == "duplicate":
        raw = raw.replace('"text":', '"text": "private-marker", "text":', 1)
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_rubric("dev-001")
    assert "private-marker" not in str(exc.value)


@pytest.mark.parametrize("link", ["directory", "file", "shared"])
def test_refuse_links_before_reading(keys, monkeypatch, link):
    path = keys if link == "directory" else keys / "freshness.json"
    real = Path.lstat

    def inspect(item):
        if item == path:
            return SimpleNamespace(
                st_mode=stat.S_IFREG if link == "shared" else stat.S_IFLNK, st_nlink=2,
            )
        return real(item)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", inspect)
        with pytest.raises(ValueError):
            load_rubric("dev-001")


@pytest.mark.parametrize("problem", ["id", "reference", "date", "duplicate", "source", "alias"])
def test_cross_checks_require_unambiguous_evidence(problem):
    case = sample("dev-001")
    key = Rubric(category="freshness", **entry(case.case_id))
    validate_rubric(case, key)
    if problem == "id":
        case.case_id = "dev-002"
    elif problem == "reference":
        key.points[0].sources = ["missing"]
    elif problem == "date":
        case.as_of = date(2026, 1, 1)
    elif problem == "duplicate":
        case.sources.append(case.sources[0])
    elif problem == "source":
        key.points[0].sources.append("s1")
    elif problem == "alias":
        key.points.append(key.points[0].model_copy(update={"text": "Sky", "aliases": [" BLUE "]}))
    with pytest.raises(ValueError):
        validate_rubric(case, key)


@pytest.mark.parametrize(("case_id", "name", "kind"), [
    ("dev-001", "freshness", "local"), ("dev-004", "retrieval", "web"),
    ("dev-008", "synthesis", "web"), ("dev-011", "calculation", "web"),
    ("dev-015", "insufficient", "local"), ("dev-018", "recovery", "local"),
])
def test_category_constraints_are_checked(case_id, name, kind):
    with pytest.raises(ValueError):
        validate_rubric(sample(case_id, kind), Rubric(category=name, **entry(case_id)))


def test_pure_clarification_needs_no_source():
    case = sample("dev-015")
    case.sources = []
    raw = entry(case.case_id)
    raw.update(outcome="clarify", points=[{"text": "Which date?"}])
    validate_rubric(case, Rubric(category="insufficient", **raw))


def test_calculation_is_reproduced_in_the_reference_unit_at_absolute_tolerance():
    case = sample("dev-011")
    key = Rubric(
        category="calculation", **entry(case.case_id),
        calculation={
            "arguments": {"input": {"value": 1, "unit": "km"}, "target": "m"},
            "value": 100001, "unit": "cm", "absolute_tolerance": 1,
        },
    )
    validate_rubric(case, key)
    key.calculation.value = 100002
    with pytest.raises(ValueError, match="tolerance"):
        validate_rubric(case, key)
