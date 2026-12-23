"""Opt-in Windows CPU setup for the development-only all-minilm:22m comparison."""

from research_agent import model_setup

RUNTIME = model_setup.RUNTIME
EXE = RUNTIME / "llama-embedding.exe"
MODEL = RUNTIME.parent / "all-minilm-22m.gguf"
LICENSE = RUNTIME.parent / "ALL-MINILM-LICENSE.txt"

_EXE_HASH = "33b07e8c7fe7d79b9543a6bc260ad60f9dbeea68ca971ba8b18c107aa56dd868"
_MODEL_SIZE = 45_949_216
_MODEL_HASH = "797b70c4edf85907fe0a49eb85811256f65fa0f7bf52166b147fd16be2be4662"
_LICENSE_SIZE = 11_357
_LICENSE_HASH = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"


def verify_installation() -> None:
    """Check all required assets locally without loading a model or downloading files."""
    model_setup.verify_runtime()
    for path, expected in ((EXE, _EXE_HASH), (MODEL, _MODEL_HASH), (LICENSE, _LICENSE_HASH)):
        if model_setup._digest(path) != expected:
            raise ValueError("Local embedding asset checksum mismatch.")


def prepare() -> None:
    """Reuse a verified installation even if the original archives are no longer cached."""
    archives = model_setup._prepare_folders()
    try:
        verify_installation()
        return
    except FileNotFoundError:
        pass

    model_setup._fetch(LICENSE, _LICENSE_SIZE, _LICENSE_HASH, weight=True, library="all-minilm")
    model_setup._fetch(MODEL, _MODEL_SIZE, _MODEL_HASH, weight=True, library="all-minilm")
    model_setup._prepare_runtime(archives, embeddings=True)
    verify_installation()


if __name__ == "__main__":
    prepare()
    print("MiniLM embedding model, license and CPU runtime verified.")
