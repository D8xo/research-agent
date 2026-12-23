"""Exercise optional embedding setup using only miniature, synthetic assets."""

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import zstandard

from benchmarks import embedding_setup as setup
from research_agent import model_setup as shared


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive():
    body = io.BytesIO()
    with tarfile.open(mode="w", fileobj=body) as tar:
        for name, data in [
            ("llama-cli.exe", b"cpu"), ("llama-embedding.exe", b"embed"), ("extra.exe", b"extra"),
        ]:
            member = tarfile.TarInfo("Library/bin/" + name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as package:
        package.writestr("pkg-test.tar.zst", zstandard.compress(body.getvalue()))
    return blob.getvalue()


@pytest.fixture
def downloads(monkeypatch):
    package = archive()
    requests = []
    blobs = {
        ("registry.ollama.ai", f"/v2/library/all-minilm/blobs/sha256:{digest(data)}"): data
        for data in (b"license", b"weights")
    }
    blobs["conda.anaconda.org", "/conda-forge/win-64/test.conda"] = package

    class Connection:
        def __init__(self, host, **kwargs):
            self.host = host

        def request(self, method, path, **kwargs):
            assert method == "GET"
            requests.append((self.host, path))

        def getresponse(self):
            response = io.BytesIO(blobs[requests[-1]])
            response.status = 200
            return response

        def close(self):
            pass

    monkeypatch.setattr(shared, "HTTPSConnection", Connection)
    monkeypatch.setattr(shared, "os", SimpleNamespace(name="nt"))
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
        base = Path(directory) / "assets"
        runtime = base / "runtime"
        monkeypatch.setattr(shared, "_BASE", base)
        monkeypatch.setattr(shared, "MODEL", base / "unused.gguf")
        monkeypatch.setattr(shared, "RUNTIME", runtime)
        entry = ("test.conda", len(package), digest(package), ("llama-cli.exe",))
        monkeypatch.setattr(shared, "_PACKAGES", (entry,))
        hashes = json.dumps({"llama-cli.exe": digest(b"cpu")}).encode()
        monkeypatch.setattr(shared, "_RUNTIME_HASH", digest(hashes))
        monkeypatch.setattr(setup, "RUNTIME", runtime)
        monkeypatch.setattr(setup, "EXE", runtime / "llama-embedding.exe")
        monkeypatch.setattr(setup, "_EXE_HASH", digest(b"embed"))
        for name, data in (("MODEL", b"weights"), ("LICENSE", b"license")):
            monkeypatch.setattr(setup, name, base / getattr(setup, name).name)
            monkeypatch.setattr(setup, f"_{name}_SIZE", len(data))
            monkeypatch.setattr(setup, f"_{name}_HASH", digest(data))
        yield requests


def test_verification_and_default_runtime_do_not_opt_into_embeddings(downloads):
    with pytest.raises(FileNotFoundError):
        setup.verify_installation()
    assert downloads == [] and not setup.MODEL.parent.exists()
    shared._prepare_runtime(shared._prepare_folders())
    shared.verify_runtime()
    assert not setup.EXE.exists() and not setup.MODEL.exists()
    assert len(downloads) == 1 and downloads[0][0] == "conda.anaconda.org"


def test_verified_setup_reuses_assets_without_qwen_or_cached_archives(downloads, monkeypatch):
    setup.prepare()
    assert len(downloads) == 3
    assert setup.MODEL.read_bytes() == b"weights" and setup.LICENSE.read_bytes() == b"license"
    assert setup.EXE.read_bytes() == b"embed" and not (setup.RUNTIME / "extra.exe").exists()
    assert not shared.MODEL.exists()

    def forbidden(*args, **kwargs):
        pytest.fail("Repeat setup tried to fetch an asset or open the archive")

    monkeypatch.setattr(shared, "_fetch", forbidden)
    monkeypatch.setattr(shared, "_prepare_runtime", forbidden)
    setup.prepare()
    setup.verify_installation()


@pytest.mark.parametrize("asset", ["MODEL", "EXE", "LICENSE", "runtime"])
def test_tampered_file_is_never_replaced_or_redownloaded(downloads, asset):
    setup.prepare()
    path = setup.RUNTIME / "llama-cli.exe" if asset == "runtime" else getattr(setup, asset)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        setup.prepare()
    assert path.read_bytes() == b"changed" and len(downloads) == 3


def test_invalid_model_size_never_publishes_weights(downloads, monkeypatch):
    monkeypatch.setattr(setup, "_MODEL_SIZE", len(b"weights") - 1)
    with pytest.raises(ValueError):
        setup.prepare()
    assert not setup.MODEL.exists() and not setup.EXE.exists()


def test_unapproved_library_fails_before_connecting(downloads):
    with pytest.raises(ValueError, match="library"):
        shared._fetch(setup.MODEL, 1, digest(b"x"), weight=True, library="unknown")
    assert downloads == []
