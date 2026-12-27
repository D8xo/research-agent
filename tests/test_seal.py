"""Seal and verify placeholder sets in temporary folders, with throwaway passphrases."""

import getpass
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmarks import seal
from benchmarks.rubric import CATEGORIES
from test_final_set import MARKER, full_set

PASSPHRASE = "throwaway placeholder passphrase"
pytestmark = pytest.mark.skipif(
    not os.path.exists(seal.OPENSSL), reason="Sealing uses the system openssl on macOS."
)


@pytest.fixture
def box(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "benchmarks").mkdir(parents=True)
    private = tmp_path / "private"
    private.mkdir()
    monkeypatch.setattr(seal, "PROJECT", project)
    monkeypatch.setattr(seal, "ARCHIVE", project / ".holdout" / "final-v2.enc")
    monkeypatch.setattr(seal, "MANIFEST", project / "benchmarks" / "manifest-v2.json")
    monkeypatch.setattr(seal, "PROTOCOL", project / "benchmarks" / "protocol-v2.md")
    # Fewer rounds keep the tests quick. Production uses 600,000.
    monkeypatch.setattr(seal, "ITERATIONS", 1000)
    seal.PROTOCOL.write_bytes(b"Synthetic protocol.\n")
    answers = []
    monkeypatch.setattr(seal, "_prompt", lambda _: answers.pop(0))
    plaintext = private / "cases.json"
    plaintext.write_text(json.dumps(full_set()), encoding="utf-8")
    return SimpleNamespace(
        project=project, private=private, answers=answers, file=str(plaintext),
    )


def run(box, *args, answers=()):
    box.answers[:] = answers
    return seal.main(list(args))


def seal_ok(box):
    assert run(box, "seal", box.file, answers=[PASSPHRASE] * 2) == 0


def nothing_written():
    return not seal.ARCHIVE.parent.exists() and not seal.MANIFEST.exists()


def silent(capsys):
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert MARKER not in output and PASSPHRASE not in output
    return output


def test_round_trip_publishes_only_aggregates(box, capsys):
    seal_ok(box)
    assert "delete the plaintext files yourself" in silent(capsys)
    assert os.path.exists(box.file)
    sealed = seal.ARCHIVE.read_bytes()
    assert sealed.startswith(b"Salted__") and MARKER.encode() not in sealed
    assert stat.S_IMODE(seal.ARCHIVE.stat().st_mode) == 0o600
    public = json.loads(seal.MANIFEST.read_bytes())
    assert set(public) == {"version", "total", "counts", "private_sha256", "protocol_sha256"}
    assert public["version"] == "v2" and public["total"] == 60
    assert public["counts"] == dict.fromkeys(CATEGORIES, 10)
    assert public["protocol_sha256"] == hashlib.sha256(b"Synthetic protocol.\n").hexdigest()
    plain = seal.canonical(seal.check_parts([open(box.file, "rb").read()]).cases)
    assert public["private_sha256"] == hashlib.sha256(plain).hexdigest()
    for path in box.project.rglob("*"):
        assert path.is_dir() or MARKER.encode() not in path.read_bytes()
    # Line endings in the protocol do not change its digest.
    seal.PROTOCOL.write_bytes(b"Synthetic protocol.\r\n")
    assert run(box, "verify", answers=[PASSPHRASE]) == 0
    assert run(box, "check-public") == 0
    assert "verify OK" in silent(capsys)


def test_passphrase_stays_out_of_arguments_and_environment(box, monkeypatch):
    calls = []
    real = subprocess.run

    def spy(command, **kwargs):
        calls.append((command, kwargs))
        return real(command, **kwargs)

    monkeypatch.setattr(seal.subprocess, "run", spy)
    seal_ok(box)
    assert len(calls) == 2
    for command, kwargs in calls:
        assert PASSPHRASE not in " ".join(command) and kwargs["env"] == {}
        assert command[-1] == f"fd:{kwargs['pass_fds'][0]}"


@pytest.mark.parametrize("change", ["passphrase", "archive", "manifest", "protocol"])
def test_verify_fails_on_any_mismatch(box, capsys, change):
    seal_ok(box)
    passphrase = PASSPHRASE
    if change == "passphrase":
        passphrase = "another throwaway passphrase"
    elif change == "archive":
        raw = bytearray(seal.ARCHIVE.read_bytes())
        raw[40] ^= 1
        seal.ARCHIVE.write_bytes(raw)
    elif change == "manifest":
        public = json.loads(seal.MANIFEST.read_bytes()) | {"private_sha256": "0" * 64}
        seal.MANIFEST.write_text(json.dumps(public), encoding="utf-8")
    else:
        seal.PROTOCOL.write_bytes(b"changed\n")
    assert run(box, "verify", answers=[passphrase]) == 1
    assert "verify OK" not in silent(capsys)


def test_nothing_to_verify_is_reported_plainly(box, capsys):
    for command in ("check-public", "verify"):
        assert run(box, command) == 1
        assert "no v2 manifest yet" in silent(capsys)
    seal_ok(box)
    seal.ARCHIVE.unlink()
    assert run(box, "verify") == 1
    assert "archive is missing" in silent(capsys)


@pytest.mark.parametrize("patch", [
    {"version": "v1"}, {"total": 59}, {"counts": {"retrieval": 60}},
    {"private_sha256": "bad"}, {"question": "private-marker"},
])
def test_public_check_rejects_inconsistent_or_leaky_manifest(box, capsys, patch):
    seal_ok(box)
    public = json.loads(seal.MANIFEST.read_bytes()) | patch
    seal.MANIFEST.write_text(json.dumps(public), encoding="utf-8")
    assert run(box, "check-public") == 1
    silent(capsys)


@pytest.mark.parametrize("existing", ["ARCHIVE", "MANIFEST"])
def test_never_overwrites(box, capsys, existing):
    path = getattr(seal, existing)
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"keep")
    assert run(box, "seal", box.file) == 1
    assert path.read_bytes() == b"keep"
    assert "Refused" in silent(capsys)
    other = seal.MANIFEST if existing == "ARCHIVE" else seal.ARCHIVE
    assert not other.exists()


@pytest.mark.parametrize("command", ["check", "seal"])
@pytest.mark.parametrize("where", [
    "inside", "nested", "linked_folder", "symlink", "hardlink", "directory", "oversize", "absent",
])
def test_refuses_unsafe_input_files(box, monkeypatch, capsys, command, where):
    name = box.private / "other.json"
    if where in ("inside", "nested", "linked_folder"):
        folder = box.project / ("benchmarks" if where == "nested" else "")
        name = folder / "cases.json"
        shutil.copy(box.file, name)
        if where == "linked_folder":
            (box.private / "link").symlink_to(box.project)
            name = box.private / "link" / "cases.json"
    elif where == "symlink":
        name.symlink_to(box.file)
    elif where == "hardlink":
        name.hardlink_to(box.file)
    elif where == "directory":
        name.mkdir()
    elif where == "oversize":
        shutil.copy(box.file, name)
        monkeypatch.setattr(seal, "MAX_BYTES", 100)
    assert run(box, command, str(name)) == 1
    assert nothing_written()
    assert "file 1" in silent(capsys)


def test_check_accepts_a_partial_set_and_writes_nothing(box, capsys):
    partial = box.private / "part.json"
    partial.write_text(json.dumps(full_set()[:3]), encoding="utf-8")
    assert run(box, "check", str(partial)) == 0
    output = silent(capsys)
    assert "freshness: 3/10" in output and "Missing: freshness: 7 more" in output
    assert run(box, "seal", str(partial)) == 1
    assert nothing_written()
    assert "not ready" in silent(capsys)


def test_problems_block_sealing_without_echoing_content(box, capsys):
    rows = full_set()
    rows[0]["points"][0]["sources"] = [MARKER]
    path = box.private / "bad.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    for command in ("check", "seal"):
        assert run(box, command, str(path)) == 1
        assert "Problem: case final-001" in silent(capsys)
    assert nothing_written()


@pytest.mark.parametrize("answers", [
    ["short", "short"], [PASSPHRASE, PASSPHRASE + "x"], [PASSPHRASE + "\n"] * 2,
    ["x" * 600] * 2,
])
def test_bad_passphrases_write_nothing(box, capsys, answers):
    assert run(box, "seal", box.file, answers=answers) == 1
    assert nothing_written()
    silent(capsys)


@pytest.mark.parametrize("stage", ["decrypt", "digest", "manifest", "interrupt"])
def test_failure_leaves_no_partial_state(box, monkeypatch, capsys, stage):
    real_openssl, real_create = seal._openssl, seal._create

    def openssl(data, secret, *, decrypt):
        if decrypt and stage == "decrypt":
            raise OSError(MARKER)
        if decrypt and stage == "interrupt":
            raise KeyboardInterrupt
        result = real_openssl(data, secret, decrypt=decrypt)
        return result + b" " if decrypt and stage == "digest" else result

    def create(path, data):
        if path == seal.MANIFEST and stage == "manifest":
            raise OSError(MARKER)
        real_create(path, data)

    monkeypatch.setattr(seal, "_openssl", openssl)
    monkeypatch.setattr(seal, "_create", create)
    assert run(box, "seal", box.file, answers=[PASSPHRASE] * 2) == 1
    assert nothing_written()
    silent(capsys)


def test_failure_keeps_an_existing_custody_folder(box, monkeypatch):
    seal.ARCHIVE.parent.mkdir()
    other = seal.ARCHIVE.parent / "other"
    other.write_bytes(b"keep")
    monkeypatch.setattr(seal, "_openssl", lambda *_, decrypt: b"sealed")
    assert run(box, "seal", box.file, answers=[PASSPHRASE] * 2) == 1
    assert list(seal.ARCHIVE.parent.iterdir()) == [other]


def test_passphrase_requires_a_hidden_terminal(monkeypatch):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    monkeypatch.setattr(getpass, "getpass", lambda _: pytest.fail("Prompted without a terminal"))
    with pytest.raises(seal.SealError, match="terminal"):
        seal._prompt("?")
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))

    def echoing(_):
        import warnings

        warnings.warn("echo", getpass.GetPassWarning)
        pytest.fail("Continued with visible input")

    monkeypatch.setattr(getpass, "getpass", echoing)
    with pytest.raises(seal.SealError, match="hidden"):
        seal._prompt("?")
