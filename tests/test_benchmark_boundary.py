"""Use synthetic inputs only. No test requires or opens a real final dataset."""

import io
import json
import stat
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from benchmarks import development, freeze


@pytest.fixture
def sandbox(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        root = Path(folder)
        monkeypatch.setattr(development, "DEVELOPMENT", root / "development")
        monkeypatch.setattr(freeze, "MANIFEST", root / "manifest.json")
        yield root


def sample(category, number):
    token = f"private-marker-{category}-{number}"
    sources = [
        dict(source_id=kind, kind=kind, title=token, locator=f"{kind}-{token}", text=token,
             published_on="2020-01-01", captured_on="2020-01-02")
        for kind in ("local", "web")
    ]
    target = dict(value=1, unit="example", absolute_tolerance=0.1)
    return dict(
        case_id=token, category=category, source_family=token, template=token,
        question=token, as_of="2020-01-03", sources=sources,
        reference=dict(
            outcome="abstain" if category == "insufficient" else "answer",
            required_points=[token], required_sources=["local", "web"],
            numbers=[target] if category == "calculation" else [],
        ),
        interruption=(
            dict(event="after_result_save", tool_attempt=1) if category == "recovery" else None
        ),
    )


@pytest.fixture
def batch():
    return dict(
        version="v1", split="final",
        cases=[sample(group, i) for group in freeze.CATEGORIES for i in range(10)],
    )


def encode(data):
    return json.dumps(data).encode()


def test_freeze_only_discloses_aggregates_and_refuses_overwrite(sandbox, batch):
    raw = encode(batch)
    freeze.run("freeze", raw)
    freeze.run("verify", raw)
    public = freeze.MANIFEST.read_text()
    manifest = json.loads(public)
    assert set(manifest) == {"version", "total", "counts", "private_sha256", "protocol_sha256"}
    assert manifest["total"] == 60
    assert list(manifest["counts"].values()) == [10] * 6
    assert "private-marker" not in public
    with pytest.raises(FileExistsError):
        freeze.run("freeze", raw)
    assert list(sandbox.iterdir()) == [freeze.MANIFEST]


def test_verify_rejects_changed_evidence_and_protocol(sandbox, batch, monkeypatch):
    raw = encode(batch)
    freeze.run("freeze", raw)
    batch["cases"][0]["sources"][0]["text"] = "altered"
    with pytest.raises(ValueError, match="mismatch"):
        freeze.run("verify", encode(batch))
    new_protocol = sandbox / "protocol.md"
    new_protocol.write_text("changed")
    monkeypatch.setattr(freeze, "RUBRIC", new_protocol)
    with pytest.raises(ValueError, match="mismatch"):
        freeze.run("verify", raw)


@pytest.mark.parametrize("mutate", [
    lambda rows: rows.pop(),
    lambda rows: rows[0].update(category="retrieval"),
    lambda rows: rows[0].update(case_id=rows[1]["case_id"]),
    lambda rows: rows[0].update(question=rows[1]["question"].upper()),
    lambda rows: rows[0]["reference"].update(required_sources=["missing"]),
    lambda rows: rows[0]["sources"][1].update(published_on=None),
    lambda rows: rows[0].update(as_of="2019-01-01"),
    lambda rows: rows[10]["reference"].update(required_sources=["web"]),
    lambda rows: rows[20]["reference"].update(required_sources=["local"]),
    lambda rows: rows[20]["sources"][0].update(locator=rows[20]["sources"][1]["locator"]),
    lambda rows: rows[30]["reference"].update(numbers=[]),
    lambda rows: rows[30]["reference"]["numbers"][0].update(absolute_tolerance=-1),
    lambda rows: rows[40]["reference"].update(outcome="answer"),
    lambda rows: rows[50].update(interruption=None),
])
def test_invalid_batch_cannot_publish(sandbox, batch, mutate):
    mutate(batch["cases"])
    with pytest.raises(ValueError):
        freeze.run("freeze", encode(batch))
    assert not freeze.MANIFEST.exists()


def test_invalid_input_never_echoes_private_text(sandbox, monkeypatch, capsys):
    raw = b'{"version":"v1","version":"private-marker"}'
    monkeypatch.setattr(sys, "argv", ["freeze", "freeze"])
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw)))
    assert freeze.main() == 1
    output = capsys.readouterr()
    assert "private-marker" not in output.out + output.err
    assert not freeze.MANIFEST.exists()


@pytest.mark.parametrize("bad_id", [
    "final", "../.holdout/final-v1.dpapi", "dev-001.json", "../dev-001", r"..\dev-001", r"C:\private", "dev-001:secret",
])
def test_reject_paths_before_filesystem_access(bad_id, monkeypatch):
    with monkeypatch.context() as guard:
        guard.setattr(Path, "lstat", lambda _: pytest.fail("unexpected filesystem access"))
        with pytest.raises(ValueError, match="development ID"):
            development.load_development(bad_id)


def test_only_development_inputs_without_labels_are_returned(sandbox):
    development.DEVELOPMENT.mkdir()
    path = development.DEVELOPMENT / "dev-001.json"
    record = dict(split="development", case_id="dev-001", question="Test", as_of="2020-01-01",
                  sources=[])
    path.write_bytes(encode(record))
    assert development.load_development("dev-001").question == "Test"
    for patch in (dict(split="final"), dict(reference="private-marker"), dict(case_id="dev-002")):
        path.write_bytes(encode(record | patch))
        with pytest.raises(ValueError) as exc:
            development.load_development("dev-001")
        assert "private-marker" not in str(exc.value)


def test_reject_hard_link_before_reading(sandbox, monkeypatch):
    development.DEVELOPMENT.mkdir()
    outside = sandbox / "synthetic.json"
    outside.write_bytes(b"private-marker")
    (development.DEVELOPMENT / "dev-001.json").hardlink_to(outside)
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("unexpected read"))
    with pytest.raises(ValueError, match="unshared"):
        development.load_development("dev-001")


def test_reject_linked_development_root_before_following_it(sandbox, monkeypatch):
    def fake_lstat(entry):
        assert entry == development.DEVELOPMENT
        return SimpleNamespace(
            st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
        )

    with monkeypatch.context() as guard:
        guard.setattr(Path, "lstat", fake_lstat)
        guard.setattr(Path, "read_bytes", lambda _: pytest.fail("unexpected read"))
        with pytest.raises(ValueError, match="Linked development paths"):
            development.load_development("dev-001")


def test_missing_development_input_never_falls_back_to_private_files(sandbox, monkeypatch):
    development.DEVELOPMENT.mkdir()
    private = sandbox / ".holdout"
    private.mkdir()
    (private / "final-v1.dpapi").write_bytes(b"synthetic")
    (private / "dev-001.json").write_bytes(b"synthetic")
    with monkeypatch.context() as guard:
        guard.setattr(Path, "read_bytes", lambda _: pytest.fail("unexpected fallback"))
        guard.setattr(Path, "glob", lambda *_: pytest.fail("unexpected search"))
        with pytest.raises(FileNotFoundError):
            development.load_development("dev-001")


def test_development_rejects_duplicate_split_fields(sandbox):
    development.DEVELOPMENT.mkdir()
    file = development.DEVELOPMENT / "dev-001.json"
    file.write_bytes(
        b'{"split":"final","split":"development","case_id":"dev-001",'
        b'"question":"Test","as_of":"2020-01-01","sources":[]}'
    )
    with pytest.raises(ValueError, match="Invalid benchmark input"):
        development.load_development("dev-001")


def test_missing_manifest_fails_closed(sandbox, batch):
    with pytest.raises(FileNotFoundError):
        freeze.run("verify", encode(batch))
    assert not freeze.MANIFEST.exists()


def test_public_check_never_needs_private_input(sandbox, batch, monkeypatch, capsys):
    freeze.run("freeze", encode(batch))
    monkeypatch.setattr(sys, "argv", ["freeze", "check-public"])
    monkeypatch.setattr(sys, "stdin", None)
    assert freeze.main() == 0
    assert "Private data was not checked" in capsys.readouterr().out


@pytest.mark.parametrize("patch", [
    {"version": "v2"}, {"total": 59}, {"counts": {"retrieval": 60}},
    {"private_sha256": "bad"}, {"protocol_sha256": "0" * 64},
    {"question": "private-marker"},
])
def test_public_check_rejects_inconsistent_or_leaky_manifest(sandbox, batch, patch):
    manifest = freeze.make_manifest(encode(batch))
    freeze.MANIFEST.write_bytes(encode(manifest | patch))
    with pytest.raises(ValueError):
        freeze.check_public()
