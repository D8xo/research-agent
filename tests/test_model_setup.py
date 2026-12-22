"""Exercise local setup with tiny synthetic files and no external connections."""

import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import zstandard

from research_agent import model_setup as setup


@pytest.fixture
def folder():
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
        yield Path(directory)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Response(io.BytesIO):
    def __init__(self, data, status=200, location=""):
        super().__init__(data)
        self.status = status
        self.location = location

    def getheader(self, key, default=""):
        return self.location if key == "Location" else default


def connections(monkeypatch, *responses):
    opened = []

    class FakeConnection:
        def __init__(self, host, **kwargs):
            self.host = host

        def request(self, method, path, **kwargs):
            assert method == "GET"
            opened.append((self.host, path))

        def getresponse(self):
            return responses[len(opened) - 1]

        def close(self):
            pass

    monkeypatch.setattr(setup, "HTTPSConnection", FakeConnection)
    return opened


def test_fresh_setup_verifies_downloads_extracts_only_allowed_files_and_reuses_them(
    monkeypatch, folder
):
    body = io.BytesIO()
    with tarfile.open(mode="w", fileobj=body) as tar:
        for name in ("Library/bin/runner", "Library/bin/unneeded", "../escaped"):
            member = tarfile.TarInfo(name)
            member.size = 3
            tar.addfile(member, io.BytesIO(b"abc"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as package:
        package.writestr("pkg-test.tar.zst", zstandard.compress(body.getvalue()))
    archive = buf.getvalue()
    hosts = connections(
        monkeypatch, Response(b"", 307, "https://" + setup._STORAGE + "/model?signature=test"),
        Response(b"xyz"), Response(archive),
    )
    model = folder / "sample"
    runtime = folder / "runtime"
    runtime.mkdir()
    monkeypatch.setattr(setup, "MODEL", model)
    monkeypatch.setattr(setup, "_MODEL_HASH", digest(b"xyz"))
    monkeypatch.setattr(setup, "RUNTIME", runtime)
    files = ("runner",)
    monkeypatch.setattr(setup, "_PACKAGES", (("test", len(archive), digest(archive), files),))
    expected = digest(json.dumps({"runner": digest(b"abc")}, sort_keys=True).encode())
    monkeypatch.setattr(setup, "_RUNTIME_HASH", expected)

    for _ in range(2):
        setup._fetch(model, 3, digest(b"xyz"), weight=True)
        setup._fetch(folder / "test", len(archive), digest(archive))
        setup._extract(folder / "test", files)
        setup.verify_installation()

    assert [host for host, _ in hosts] == [
        "registry.ollama.ai", setup._STORAGE, "conda.anaconda.org",
    ]
    assert (runtime / "runner").read_bytes() == b"abc"
    assert not (runtime / "unneeded").exists() and not (folder / "escaped").exists()
    (runtime / "runner").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        setup.verify_installation()
    assert (runtime / "runner").read_bytes() == b"bad"


@pytest.mark.parametrize("reply", [
    Response(b"", 307, "https://unexpected.example/file"),
    Response(b"", 307, "http://" + setup._STORAGE + "/file"),
    Response(b"", 503), Response(b"xx"), Response(b"bad"), Response(b"xxxx"),
])
def test_unexpected_redirect_or_unverified_content_never_publishes_a_file(
    folder, monkeypatch, reply
):
    requests = connections(monkeypatch, reply)
    target = folder / "sample"
    with pytest.raises(ValueError):
        setup._fetch(target, 3, digest(b"xyz"), weight=True)
    assert not target.exists() and len(requests) == 1


def test_existing_changed_file_is_never_overwritten_or_downloaded(folder, monkeypatch):
    path = folder / "test"
    path.write_bytes(b"existing")
    requests = connections(monkeypatch)
    with pytest.raises(ValueError, match="Existing file"):
        setup._fetch(path, 3, digest(b"xyz"))
    assert not requests and path.read_bytes() == b"existing"
