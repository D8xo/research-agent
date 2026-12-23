"""Exercise the public receipt reader with synthetic files in the workspace."""

import hashlib
import json
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from benchmarks import freeze

PROTOCOL = b"Example protocol\n\nA second line.\n"


@pytest.fixture
def receipt(monkeypatch):
    with TemporaryDirectory(dir=Path(__file__).parent) as folder:
        root = Path(folder)
        monkeypatch.setattr(freeze, "MANIFEST", root / "synthetic.json")
        monkeypatch.setattr(freeze, "RUBRIC", root / "synthetic.md")
        freeze.RUBRIC.write_bytes(PROTOCOL)
        public = {
            "version": "v1", "total": 60, "counts": freeze.COUNTS.copy(),
            "protocol_sha256": hashlib.sha256(PROTOCOL).hexdigest(),
            "private_sha256": "a" * 64,
        }
        freeze.MANIFEST.write_bytes(json.dumps(public).encode())
        yield public


@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b"\r"])
def test_public_reader_returns_validated_aggregates_without_modifying_files(receipt, ending):
    protocol = PROTOCOL.replace(b"\n", ending)
    freeze.RUBRIC.write_bytes(protocol)
    raw = freeze.MANIFEST.read_bytes()
    assert freeze.verified_public().model_dump() == receipt
    assert freeze.check_public() is None
    assert freeze.MANIFEST.read_bytes() == raw
    assert freeze.RUBRIC.read_bytes() == protocol


@pytest.mark.parametrize("key", ["total", "recovery"])
def test_duplicate_receipt_fields_are_rejected_even_when_last_value_is_valid(receipt, key):
    token = f'"{key}":'
    raw = json.dumps(receipt).replace(token, f'{token} "private-marker", {token}')
    freeze.MANIFEST.write_bytes(raw.encode())
    with pytest.raises(ValueError) as exc:
        freeze.verified_public()
    assert "private-marker" not in str(exc.value)


@pytest.mark.parametrize("name", ["MANIFEST", "RUBRIC"])
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory", "reparse", "oversize"])
def test_unsafe_files_are_rejected_before_opening(receipt, monkeypatch, name, kind):
    path = getattr(freeze, name)
    if kind == "hardlink":
        (path.parent / "linked").hardlink_to(path)
    if kind == "oversize":
        limit = 4096 if name == "MANIFEST" else 65536
        path.write_bytes(b" " * (limit + 1))
    original_stat, original_open = Path.lstat, Path.open

    def inspect(entry):
        if entry == path and kind in {"symlink", "directory", "reparse"}:
            mode = {
                "symlink": stat.S_IFLNK, "directory": stat.S_IFDIR, "reparse": stat.S_IFREG,
            }[kind]
            attributes = stat.FILE_ATTRIBUTE_REPARSE_POINT if kind == "reparse" else 0
            return SimpleNamespace(st_mode=mode, st_nlink=1, st_file_attributes=attributes)
        return original_stat(entry)

    def guarded_open(entry, *args, **kwargs):
        if entry == path:
            pytest.fail("Unsafe path opened")
        return original_open(entry, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "lstat", inspect)
        guard.setattr(Path, "open", guarded_open)
        with pytest.raises(ValueError):
            freeze.verified_public()


def test_linked_parent_rejected_before_inspecting_children(receipt, monkeypatch):
    def linked(entry):
        assert entry == freeze.MANIFEST.parent
        return SimpleNamespace(
            st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
        )

    with monkeypatch.context() as guard:
        guard.setattr(Path, "lstat", linked)
        with pytest.raises(ValueError, match="directory"):
            freeze.verified_public()


def test_receipt_boundary_is_inclusive_and_growth_is_rechecked(receipt, monkeypatch):
    freeze.MANIFEST.write_bytes(freeze.MANIFEST.read_bytes().ljust(4096))
    assert freeze.verified_public().model_dump() == receipt
    original = Path.open

    def grow(entry, *args, **kwargs):
        if entry == freeze.MANIFEST:
            with original(entry, "ab") as output:
                output.write(b" ")
        return original(entry, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", grow)
        with pytest.raises(ValueError, match="too large"):
            freeze.verified_public()


def test_replaced_file_is_rejected_before_reading(receipt, monkeypatch):
    original = Path.open
    copy = freeze.MANIFEST.parent / "same-content.json"
    copy.write_bytes(freeze.MANIFEST.read_bytes())

    def substitute(entry, *args, **kwargs):
        return original(copy if entry == freeze.MANIFEST else entry, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", substitute)
        with pytest.raises(ValueError, match="changed"):
            freeze.verified_public()
