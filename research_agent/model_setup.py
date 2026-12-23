"""Pinned Windows CPU runtime, shared setup helpers and opt-in Qwen assets."""

import hashlib
import json
import os
import stat
import tarfile
import zipfile
from http.client import HTTPSConnection
from pathlib import Path, PurePosixPath
from tempfile import TemporaryFile
from urllib.parse import urlsplit

_BASE = Path(__file__).resolve().parents[1] / ".venv" / "local-llm"
RUNTIME = _BASE / "runtime"
MODEL = _BASE / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
_MODEL_HASH = "c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515"
_LICENSE_HASH = "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"
_STORAGE = "dd20bb891979d25aebc8bec07b2b3bbc.r2.cloudflarestorage.com"
_RUNTIME_HASH = "6b6b403e90e7ba1fcb5cfb63a34f3b77c1b629e2add459432ffcdfc762d356f4"

# Exact conda-forge win-64 archives. Extract only the CLI and its CPU dependencies.
_PACKAGES = (
    (
        "llama.cpp-6191-cpu_mkl_h86dbefb_0.conda", 8599976,
        "c11e17e538e1fd6aeb7243f462cbb383722c4f3a20662a7eeeeae210e90f2fdc",
        (
            "ggml-base.dll",
            "ggml-blas.dll",
            "ggml-cpu.dll",
            "ggml.dll",
            "llama.dll",
            "llama-cli.exe",
        ),
    ),
    (
        "mkl-2024.2.2-h57928b3_16.conda", 103088799,
        "ce841e7c3898764154a9293c0f92283c1eb28cdacf7a164c94b632a6af675d91",
        (
            "mkl_rt.2.dll",
            "mkl_core.2.dll",
            "mkl_sequential.2.dll",
            "mkl_avx2.2.dll",
            "mkl_def.2.dll",
            "mkl_vml_avx2.2.dll",
            "mkl_vml_def.2.dll",
            "libimalloc.dll",
        ),
    ),
    (
        "vc14_runtime-14.44.35211-hb23f87c_46.conda", 751897,
        "b30991eb5d5142bb97f062f9d56b737f4b0d024b0623c5ae117ca985943ba0ef",
        (
            "msvcp140.dll",
            "msvcp140_1.dll",
            "msvcp140_2.dll",
            "vcruntime140.dll",
            "vcruntime140_1.dll",
        ),
    ),
    (
        "vcomp14-14.44.35211-h3823be8_46.conda", 122581,
        "b2a8600320d34c5c065c2aa4611fc6d12ba5dadb26e84e8c31f8c2161d7be4e5",
        (
            "vcomp140.dll",
        ),
    ),
)


def _digest(path: Path) -> str:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve() != path:
        raise ValueError("Expected an ordinary local file.")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_runtime() -> None:
    """Check the shared pinned CPU files independently of any model weights."""
    hashes = {
        name: _digest(RUNTIME / name) for _, _, _, files in _PACKAGES for name in files
    }
    actual = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if actual != _RUNTIME_HASH:
        raise ValueError("Local runtime checksum mismatch.")


def verify_installation() -> None:
    """Check Qwen and its CPU runtime before starting a generation process."""
    verify_runtime()
    if _digest(MODEL) != _MODEL_HASH:
        raise ValueError("Local model checksum mismatch.")


def _fetch(
    path: Path, size: int, digest: str, *, weight: bool = False, library: str = "qwen2.5"
) -> None:
    if library not in ("qwen2.5", "all-minilm"):
        raise ValueError("Unexpected model library.")
    if path.exists():
        if _digest(path) != digest:
            raise ValueError("Existing file failed verification. No file was replaced.")
        return
    if weight:
        host = "registry.ollama.ai"
        url = f"/v2/library/{library}/blobs/sha256:{digest}"
    else:
        host = "conda.anaconda.org"
        url = f"/conda-forge/win-64/{path.name}"

    # No automatic redirects. Ollama serves blobs through its object store.
    headers = {"User-Agent": "research-agent-local-setup/1.0"}
    connection = HTTPSConnection(host, timeout=60)
    try:
        connection.request("GET", url, headers=headers)
        response = connection.getresponse()
        if weight and response.status == 307:
            target = urlsplit(response.getheader("Location", ""))
            if target.scheme != "https" or target.netloc != _STORAGE:
                raise ValueError("Unexpected model storage host.")
            connection.close()
            connection = HTTPSConnection(_STORAGE, timeout=60)
            connection.request("GET", target.path + "?" + target.query, headers=headers)
            response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Download failed with HTTP status {response.status}.")
        with TemporaryFile(dir=path.parent) as temp:
            checksum = hashlib.sha256()
            while chunk := response.read(1024 * 1024):
                if temp.tell() + len(chunk) > size:
                    raise ValueError("Download exceeds the pinned size.")
                temp.write(chunk)
                checksum.update(chunk)
            if temp.tell() != size or checksum.hexdigest() != digest:
                raise ValueError("Download failed verification.")
            temp.seek(0)
            with path.open("xb") as output:
                while chunk := temp.read(1024 * 1024):
                    output.write(chunk)
    finally:
        connection.close()


def _extract(archive: Path, files: tuple[str, ...]) -> None:
    import zstandard

    wanted = {"Library/bin/" + name: name for name in files}
    with zipfile.ZipFile(archive) as package:
        for part in package.namelist():
            if not part.endswith(".tar.zst"):
                continue
            with (
                package.open(part) as source,
                zstandard.ZstdDecompressor().stream_reader(source) as stream,
                tarfile.open(fileobj=stream, mode="r|") as entries,
            ):
                for entry in entries:
                    if not entry.isfile():
                        continue
                    if entry.name in wanted:
                        filename = wanted.pop(entry.name)
                    elif entry.name.startswith("info/licenses/"):
                        filename = archive.name.split("-")[0] + "-" + PurePosixPath(entry.name).name
                    else:
                        continue
                    target = RUNTIME / filename
                    if target.parent != RUNTIME or target.resolve() != target:
                        raise ValueError("Unexpected installation path.")
                    if not target.exists():
                        with target.open("xb") as output:
                            output.write(entries.extractfile(entry).read())
    if wanted:
        raise ValueError("Runtime archive is missing required files.")


def _prepare_folders() -> Path:
    if os.name != "nt" or not _BASE.parent.is_dir():
        raise RuntimeError("Use the project's Windows x64 environment.")
    archives = _BASE / "archives"
    for folder in (_BASE, archives, RUNTIME):
        if folder.resolve() != folder:
            raise ValueError("Expected ordinary workspace folders.")
        folder.mkdir(exist_ok=True)
    return archives


def _prepare_runtime(archives: Path, *, embeddings: bool = False) -> None:
    for name, size, digest, files in _PACKAGES:
        path = archives / name
        _fetch(path, size, digest)
        if embeddings and "llama-cli.exe" in files:
            files = (*files, "llama-embedding.exe")
        _extract(path, files)


def prepare() -> None:
    archives = _prepare_folders()
    _fetch(_BASE / "QWEN-LICENSE.txt", 11343, _LICENSE_HASH, weight=True)
    _fetch(MODEL, 397807936, _MODEL_HASH, weight=True)
    _prepare_runtime(archives)
    verify_installation()


if __name__ == "__main__":
    prepare()
    print("Local model and CPU runtime verified.")
