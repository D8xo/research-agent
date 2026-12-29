"""Seal the v2 final set under an owner-held passphrase. Plaintext is never written to disk."""

import argparse
import getpass
import hashlib
import json
import os
import stat
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Literal

from . import freeze
from .development import validate_json
from .final_set import PER_CATEGORY, Report, canonical, check_parts
from .rubric import CATEGORIES

ROOT = Path(__file__).absolute().parent
PROJECT = ROOT.parent
ARCHIVE = PROJECT / ".holdout" / "final-v2.enc"
MANIFEST = ROOT / "manifest-v2.json"
PROTOCOL = ROOT / "protocol-v2.md"

OPENSSL = "/usr/bin/openssl"
ITERATIONS = 600_000
MIN_PASSPHRASE = 12
_MAX_PASSPHRASE_BYTES = 512
MAX_BYTES = freeze.MAX_BYTES
# Room for the salt header and block padding.
_MAX_ARCHIVE = MAX_BYTES + 1024


class SealError(Exception):
    """A failure whose message is safe to print."""


class Manifest(freeze.PublicManifest):
    version: Literal["v2"]


def _read_bounded(path: Path, limit: int, label: str) -> bytes:
    """Read one ordinary, unshared file without following a link."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SealError(f"{label}: expected an ordinary, unlinked file.")
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb") as stream:
        if not os.path.samestat(info, os.fstat(stream.fileno())):
            raise SealError(f"{label}: the file changed before it was opened.")
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise SealError(f"{label}: the file is too large.")
    return raw


def _read_inputs(files: list[str]) -> list[bytes]:
    parts = []
    total = 0
    for number, name in enumerate(files, 1):
        label = f"file {number}"
        path = Path(name).absolute()
        try:
            # Compare identities, so another spelling or a linked folder cannot slip inside.
            if any(os.path.samefile(parent, PROJECT) for parent in path.resolve().parents):
                raise SealError(f"{label}: plaintext must be kept outside the project folder.")
            raw = _read_bounded(path, MAX_BYTES, label)
        except OSError:
            raise SealError(f"{label}: cannot be read.") from None
        total += len(raw)
        if total > MAX_BYTES:
            raise SealError("The input files are too large together.")
        parts.append(raw)
    return parts


def _prompt(label: str) -> str:
    """Read a passphrase from a real terminal, never echoed."""
    if not sys.stdin.isatty():
        raise SealError("Run this command in a terminal so the passphrase stays hidden.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass(label)
        except (getpass.GetPassWarning, EOFError):
            raise SealError("Could not read a hidden passphrase from this terminal.") from None


def _encoded(passphrase: str) -> bytes:
    try:
        secret = passphrase.encode("utf-8")
    except UnicodeError:
        raise SealError("The passphrase contains unsupported characters.") from None
    if any(byte in secret for byte in b"\r\n\0") or len(secret) > _MAX_PASSPHRASE_BYTES:
        raise SealError("The passphrase is too long or contains unsupported characters.")
    return secret


def _openssl(data: bytes, secret: bytes, *, decrypt: bool) -> bytes:
    """Pass the passphrase over a private pipe, never in arguments or the environment."""
    read, write = os.pipe()
    try:
        try:
            # Short enough to fit the pipe buffer before the reader starts.
            os.write(write, secret + b"\n")
        finally:
            os.close(write)
        command = [
            OPENSSL, "enc", *(["-d"] if decrypt else []), "-aes-256-cbc", "-salt", "-pbkdf2",
            "-iter", str(ITERATIONS), "-md", "sha256", "-pass", f"fd:{read}",
        ]
        result = subprocess.run(
            command, input=data, capture_output=True, pass_fds=(read,), env={}, timeout=300,
        )
    finally:
        os.close(read)
    if result.returncode != 0:
        raise SealError(
            "Decryption failed. Check the passphrase." if decrypt else "Encryption failed."
        )
    return result.stdout


def _create(path: Path, data: bytes) -> None:
    """Create a new owner-only file. Remove it again if it cannot be completed."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink()
        raise


def _protocol_digest() -> str:
    text = freeze._public_text(PROTOCOL, freeze._MAX_PROTOCOL)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _describe(report: Report) -> list[str]:
    lines = [f"{name}: {report.counts[name]}/{PER_CATEGORY}" for name in CATEGORIES]
    lines.extend(f"Missing: {item}" for item in report.missing)
    lines.extend(f"Problem: {item}" for item in report.problems)
    return lines


def _legend(files: list[str]) -> str:
    """Say which file each number in a problem line refers to."""
    return "\n".join(f"file {n} = {Path(name).name}" for n, name in enumerate(files, 1))


def check(files: list[str]) -> int:
    report = check_parts(_read_inputs(files))
    print(_legend(files))
    print("\n".join(_describe(report)))
    if report.problems:
        print(f"{len(report.problems)} problem(s) found. Nothing was written.")
        return 1
    print("Complete set, ready to seal." if report.complete else "No problems so far.")
    return 0


def seal(files: list[str]) -> int:
    if os.path.lexists(MANIFEST):
        raise SealError("Refused: the v2 manifest already exists.")
    if os.path.lexists(ARCHIVE):
        raise SealError(
            "Refused: the v2 archive already exists. If an earlier attempt was interrupted "
            "before the manifest was written, remove the archive yourself and seal again."
        )
    report = check_parts(_read_inputs(files))
    if not report.complete:
        print(_legend(files))
        print("\n".join(_describe(report)))
        print("The set is not ready. Nothing was written.")
        return 1
    protocol = _protocol_digest()

    passphrase = _prompt(f"New passphrase (at least {MIN_PASSPHRASE} characters): ")
    if len(passphrase) < MIN_PASSPHRASE:
        raise SealError(f"Use at least {MIN_PASSPHRASE} characters.")
    secret = _encoded(passphrase)
    if _prompt("Repeat the passphrase: ") != passphrase:
        raise SealError("The passphrases do not match.")

    plaintext = canonical(report.cases)
    if len(plaintext) > MAX_BYTES:
        raise SealError("The merged set is too large.")
    digest = hashlib.sha256(plaintext).hexdigest()
    manifest = Manifest(
        version="v2", total=len(report.cases), counts=report.counts,
        private_sha256=digest, protocol_sha256=protocol,
    )
    public = json.dumps(manifest.model_dump(), indent=2, sort_keys=True) + "\n"
    sealed = _openssl(plaintext, secret, decrypt=False)

    folder = ARCHIVE.parent
    made_folder = not os.path.lexists(folder)
    if made_folder:
        folder.mkdir(mode=0o700)
    elif not stat.S_ISDIR(folder.lstat().st_mode):
        raise SealError("The custody folder must be an ordinary directory.")
    created = False
    try:
        _create(ARCHIVE, sealed)
        created = True
        restored = _openssl(
            _read_bounded(ARCHIVE, _MAX_ARCHIVE, "archive"), secret, decrypt=True
        )
        if hashlib.sha256(restored).hexdigest() != digest:
            raise SealError("The archive did not decrypt to the original set.")
        _create(MANIFEST, public.encode("utf-8"))
    except BaseException:
        # Remove only what this attempt made. The manifest is last and cleans up itself.
        if created:
            ARCHIVE.unlink()
        if made_folder:
            folder.rmdir()
        raise

    print(f"Sealed {manifest.total} cases into {ARCHIVE}")
    print(f"Public receipt written to {MANIFEST}")
    print("Keep the passphrase safe: the archive cannot be recovered without it.")
    print("Now delete the plaintext files yourself, including any other copies:")
    for name in files:
        print(f"  {Path(name).absolute()}")
    return 0


def _verified_public() -> Manifest:
    if not os.path.lexists(MANIFEST):
        raise SealError("There is no v2 manifest yet. Seal the set first.")
    raw = freeze._read_public(MANIFEST, freeze._MAX_RECEIPT)
    public = validate_json(Manifest, raw)
    if public.total != sum(freeze.COUNTS.values()) or public.counts != freeze.COUNTS:
        raise SealError("The manifest has incorrect workflow counts.")
    if public.protocol_sha256 != _protocol_digest():
        raise SealError("The protocol does not match the manifest.")
    return public


def check_public() -> int:
    _verified_public()
    print("Public v2 counts and protocol match. Private data was not checked.")
    return 0


def unlock() -> bytes:
    """Decrypt the sealed set in memory and check it against the public receipt."""
    public = _verified_public()
    if not os.path.lexists(ARCHIVE):
        raise SealError("The v2 archive is missing from the custody folder.")
    sealed = _read_bounded(ARCHIVE, _MAX_ARCHIVE, "archive")
    secret = _encoded(_prompt("Passphrase: "))
    restored = _openssl(sealed, secret, decrypt=True)
    if hashlib.sha256(restored).hexdigest() != public.private_sha256:
        raise SealError("Verification failed. Check the passphrase and the archive.")
    return restored


def verify() -> int:
    unlock()
    print("verify OK. The sealed set matches the manifest.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.seal", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("check", "validate part files and report counts and problems"),
        ("seal", "validate the full set, encrypt it and write the manifest"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("files", nargs="+", metavar="FILE")
    commands.add_parser("verify", help="decrypt in memory and compare with the manifest")
    commands.add_parser("check-public", help="check the manifest without private access")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            return check(args.files)
        if args.command == "seal":
            return seal(args.files)
        if args.command == "verify":
            return verify()
        return check_public()
    except SealError as error:
        print(error, file=sys.stderr)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
    except Exception as error:  # A traceback or message could contain case content.
        print(f"Command failed ({type(error).__name__}).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
