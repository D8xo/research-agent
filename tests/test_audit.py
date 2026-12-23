"""The public audit accepts no input selector and can run entirely on substitutes."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from benchmarks import audit, freeze


@pytest.fixture
def substitute(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as directory:
        folder = Path(directory)
        monkeypatch.setattr(freeze, "MANIFEST", folder / "receipt.json")
        monkeypatch.setattr(freeze, "RUBRIC", folder / "protocol.md")
        freeze.RUBRIC.write_bytes(b"synthetic policy\n")
        monkeypatch.setattr(audit, "_PROTOCOL", freeze.protocol_digest())
        monkeypatch.setattr(audit, "_BATCH", "a" * 64)
        receipt = {
            "version": "v1", "total": 60, "counts": freeze.COUNTS.copy(),
            "private_sha256": audit._BATCH, "protocol_sha256": audit._PROTOCOL,
        }
        freeze.MANIFEST.write_text(json.dumps(receipt), encoding="utf-8")
        pairs = audit.controls()[:20]
        monkeypatch.setattr(audit, "_workflows", lambda: iter(pairs))
        data = [[c.model_dump(mode="json"), k.model_dump(mode="json")] for c, k in pairs]
        raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        monkeypatch.setattr(audit, "_DEVELOPMENT", hashlib.sha256(raw).hexdigest())
        yield receipt, pairs


def test_aggregate_audit_preserves_public_files_and_never_reads_stdin(
    substitute, monkeypatch, capsys
):
    before = [path.read_bytes() for path in (freeze.RUBRIC, freeze.MANIFEST)]
    monkeypatch.setattr(sys, "stdin", None)
    assert audit.main([]) == 0
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result["public_total"] == 60
    assert result["public_counts"] == dict.fromkeys(freeze.CATEGORIES, 10)
    assert result["reviewed_development_pairs"] == 20
    assert result["private_bytes_checked"] is False and result["final_cases_run"] == 0
    assert result["substitutes"] == {
        "counts": freeze.COUNTS, "positive_checks": 60, "negative_checks": 60,
        "expected_rejections": {
            "calculation": 10, "disposition": 10, "recovery": 10,
            "citation": 20, "missing_point": 10,
        },
    }
    assert "station" not in output and "dev-" not in output and audit._BATCH not in output
    assert before == [path.read_bytes() for path in (freeze.RUBRIC, freeze.MANIFEST)]


@pytest.mark.parametrize("edit", ["batch", "protocol"])
def test_matching_but_replaced_public_files_do_not_redefine_the_baseline(
    substitute, edit, monkeypatch
):
    receipt, _ = substitute
    if edit == "batch":
        receipt["private_sha256"] = "b" * 64
    else:
        freeze.RUBRIC.write_bytes(b"replacement policy")
        receipt["protocol_sha256"] = freeze.protocol_digest()
    freeze.MANIFEST.write_text(json.dumps(receipt), encoding="utf-8")
    freeze.check_public()  # Consistent internally, but different from the reviewed version.
    monkeypatch.setattr(audit, "_workflows", lambda: pytest.fail("Read past a mismatch"))
    with pytest.raises(ValueError, match="baseline"):
        audit.audit()


@pytest.mark.parametrize("edit", ["question", "passage", "alias", "template"])
def test_reviewed_development_changes_require_review(substitute, edit, monkeypatch, capsys):
    _, pairs = substitute
    case, key = pairs[0]
    if edit == "question":
        case.question = "sensitive-marker"
    elif edit == "passage":
        case.sources[0].text = "sensitive-marker"
    elif edit == "alias":
        key.points[0].aliases.append("sensitive-marker")
    else:
        key.template = "sensitive-marker"
    monkeypatch.setattr(audit, "_substitutes", lambda: pytest.fail("Ran past drift"))
    assert audit.main([]) == 1
    captured = capsys.readouterr()
    assert not captured.out and "sensitive-marker" not in captured.err


@pytest.mark.parametrize("args", [["--split", "final"], ["verify"], ["--path", "other.json"]])
def test_no_path_or_private_mode(args, monkeypatch):
    monkeypatch.setattr(audit, "audit", lambda: pytest.fail("Unexpected input access"))
    assert audit.main(args) == 2


def test_rejects_failure_for_the_wrong_reason(substitute, monkeypatch):
    def bad_mutation(trial, category):
        trial.prohibited_action = True
        return "citation"

    monkeypatch.setattr(audit, "_damage", bad_mutation)
    with pytest.raises(ValueError, match="verdict"):
        audit.audit()


def test_substitute_counts_are_checked_by_v1_schema(substitute, monkeypatch):
    rows = audit.controls()
    monkeypatch.setattr(audit, "controls", lambda: rows[:-1])
    with pytest.raises(ValueError):
        audit.audit()
