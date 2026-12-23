"""Check development retrieval inputs independently of either ranking method."""

from dataclasses import FrozenInstanceError
from datetime import date

import pytest

from benchmarks import retrieval_cases
from benchmarks.development import DevelopmentInput, Snapshot
from benchmarks.retrieval_cases import load_trials
from benchmarks.rubric import Rubric


def test_reviewed_development_labels_and_eligible_corpus_sizes():
    expected = [
        ("dev-004", "s004a", 7), ("dev-005", "s005b", 7),
        ("dev-006", "s006d", 18), ("dev-007", "s007e", 16),
        ("dev-008", "s008c", 8), ("dev-009", "s009d", 12),
        ("dev-010", "s010c", 19), ("dev-011", "s011a", 4),
        ("dev-013", "s013a", 10), ("dev-016", "s016a", 11),
        ("dev-017", "s017a", 20), ("dev-019", "s019a", 14),
    ]
    trials = load_trials()
    assert isinstance(trials, tuple)
    for trial, (case_id, ref, size) in zip(trials, expected, strict=True):
        assert trial.case_id == case_id
        assert trial.required == frozenset([ref])
        assert ref in trial.registry.documents and len(trial.registry.documents) == size
    with pytest.raises(FrozenInstanceError):
        trials[0].question = "different"


@pytest.fixture
def synthetic(monkeypatch):
    early, late = date(2026, 1, 2), date(2026, 1, 4)

    def source(name, day=early, kind="local"):
        return Snapshot(
            source_id=name, kind=kind, title=f"Title {name}", text=f"Passage {name}.",
            locator=f"{name}#NoteA", captured_on=day, published_on=None,
        )

    cases = {}
    keys = {}
    for case_id, day, sources, refs in [
        ("dev-004", early, [source("Z"), source("A"), source("W", kind="web")], ["Z"]),
        ("dev-005", late, [source("B", late)], ["B"]),
        ("dev-015", early, [source("C")], []),
    ]:
        cases[case_id] = DevelopmentInput(
            split="development", case_id=case_id, question=f"Question {case_id}?",
            as_of=day, sources=sources,
        )
        keys[case_id] = Rubric(
            category="retrieval" if refs else "insufficient",
            case_id=case_id, source_family="key family", template="key template",
            outcome="answer" if refs else "clarify",
            points=[{"text": "Only for scoring", "sources": refs}],
        )
    monkeypatch.setattr(retrieval_cases, "CASE_IDS", tuple(cases))
    monkeypatch.setattr(retrieval_cases, "load_development", cases.__getitem__)
    monkeypatch.setattr(retrieval_cases, "load_rubric", keys.__getitem__)
    return cases, keys


def test_pool_includes_same_day_and_unlabeled_local_sources_in_input_order(synthetic):
    cases, _ = synthetic
    cases["dev-005"].sources[0].published_on = date(2026, 1, 1)
    first, second = load_trials()
    assert first.question == cases["dev-004"].question
    assert tuple(first.registry.documents) == ("Z", "A", "C")
    assert tuple(second.registry.documents) == ("Z", "A", "B", "C")
    doc = first.registry.documents["Z"]
    assert doc.published_at == date(2026, 1, 2)
    assert second.registry.documents["B"].published_at == date(2026, 1, 1)
    assert doc.title == "Title Z" and len(doc.sections) == 1
    assert doc.sections[0].section_id == "notea" and doc.sections[0].text == "Passage Z."


def test_changing_the_answer_key_changes_only_the_labels(synthetic):
    _, keys = synthetic
    before = load_trials()[0]
    point = keys["dev-004"].points[0]
    point.sources = ["A"]
    point.text = "Different answer"
    after = load_trials()[0]
    assert before.required == {"Z"} and after.required == {"A"}
    assert before.question == after.question
    assert list(before.registry.documents.items()) == list(after.registry.documents.items())


def test_duplicate_ids_across_workflows_are_rejected(synthetic):
    cases, _ = synthetic
    cases["dev-015"].sources[0].source_id = "Z"
    with pytest.raises(ValueError, match="globally unique"):
        load_trials()


def test_missing_section_is_not_guessed(synthetic):
    cases, _ = synthetic
    cases["dev-004"].sources[0].locator = "No section"
    with pytest.raises(ValueError, match="section ID"):
        load_trials()
