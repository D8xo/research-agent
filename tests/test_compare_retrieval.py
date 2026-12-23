"""Exercise the paired runner without reading real inputs or starting an encoder."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks import compare_retrieval as runner
from benchmarks.retrieval_cases import Trial
from research_agent.documents import DocumentRegistry


@pytest.fixture
def trials(monkeypatch):
    docs = DocumentRegistry(json.dumps([{
        "document_id": "s1", "title": "Rain", "published_at": "2026-01-01",
        "sections": [{"section_id": "rainfall", "text": "Rain in May."}],
    }]).encode())
    rows = tuple(
        Trial(f"dev-{i:03}", f"Rain in May {i}?", docs, frozenset(["s1"]))
        for i in range(12)
    )
    monkeypatch.setattr(runner, "load_trials", lambda: rows)
    return rows


def test_paired_run_alternates_first_arm_and_keeps_labels_out_of_calls(trials, monkeypatch):
    calls = []

    class FakeEncoder:
        peak_bytes = 1600

        def __call__(self, texts):
            self.peak_bytes = 1600
            calls.append(tuple(texts))
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(runner, "MiniLM", FakeEncoder)
    for name in ("MODEL", "EXE", "LICENSE"):
        path = SimpleNamespace(name=name, stat=lambda: SimpleNamespace(st_size=50))
        monkeypatch.setattr(runner.embedding_setup, name, path)

    measure = Mock(wraps=runner._measure)
    monkeypatch.setattr(runner, "_measure", measure)
    report = runner.run()
    assert report["questions"] == report["tfidf"]["supported_at_1"] == 12
    assert report["minilm"]["supported_at_3"] == 12
    assert report["extra_bytes"] == 150
    assert report["recommendation"] == "tfidf"
    assert len(measure.call_args_list) == 24
    for i, trial in enumerate(trials):
        pair = measure.call_args_list[2 * i:2 * i + 2]
        for j, entry in enumerate(pair):
            docs, query, encoder = entry.args
            assert docs is trial.registry and query == trial.question
            assert (encoder is None) == ((i + j) % 2 == 0)
        assert calls[5 * i:5 * i + 5] == [
            ("Rain rainfall Rain in May.",), *[(trial.question,)] * 4
        ]
    assert "Rain" not in json.dumps(report)
    assert report["development_sha256"] == runner._fingerprint(trials)


def test_fingerprint_covers_order_question_and_targets(trials):
    original = runner._fingerprint(trials)
    assert original != runner._fingerprint(trials[::-1])
    for change in ({"question": "Changed?"}, {"required": frozenset(["s2"])}):
        changed = (replace(trials[0], **change), *trials[1:])
        assert original != runner._fingerprint(changed)


@pytest.mark.parametrize("count", [0, 12])
def test_partial_or_duplicate_runs_rejected_before_encoder(count, trials, monkeypatch):
    monkeypatch.setattr(runner, "load_trials", lambda: (trials[0],) * count)
    monkeypatch.setattr(runner, "MiniLM", lambda: pytest.fail("Unexpected model load"))
    with pytest.raises(ValueError, match="12 distinct"):
        runner.run()


@pytest.mark.parametrize("hits", [[("outside",)], [("s1",), ("s1",), ("s1",), ()]])
def test_unknown_or_unstable_rankings_abort(hits, trials, monkeypatch):
    fake = Mock()
    fake.search.side_effect = hits
    monkeypatch.setattr(runner, "Lexical", lambda registry: fake)
    with pytest.raises(ValueError):
        runner._measure(trials[0].registry, "Rain?", None)


def test_no_dataset_selector(monkeypatch):
    monkeypatch.setattr(runner, "run", lambda: pytest.fail("Unexpected execution"))
    monkeypatch.setattr("sys.argv", ["compare_retrieval", "--split", "other"])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
