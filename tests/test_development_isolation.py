"""Both development loaders reject unknown IDs and unsafe paths before reading."""

import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import development, rubric

LOADERS = (development.load_development, rubric.load_rubric)


def test_loaders_share_the_twenty_reviewed_slots():
    assert rubric.CASE_IDS is development.CASE_IDS
    assert development.CASE_IDS == tuple(f"dev-{n:03d}" for n in range(1, 21))


@pytest.mark.parametrize("load", LOADERS)
def test_unreviewed_ids_fail_before_comparison_formatting_or_file_access(monkeypatch, load):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected path access or ID method call")

    class Redirected(str):
        __eq__ = forbidden
        __format__ = forbidden

    with monkeypatch.context() as patch:
        patch.setattr(Path, "lstat", forbidden)
        patch.setattr(Path, "open", forbidden)
        for bad_id in (
            Redirected("dev-001"), "dev-000", "dev-021", "dev-999", "../dev-001",
            r"..\dev-020", "dev-001.json", "dev-001 ", "DEV-001", None, b"dev-001",
        ):
            with pytest.raises(ValueError, match="development ID"):
                load(bad_id)


@pytest.mark.parametrize("load", LOADERS)
@pytest.mark.parametrize("problem", [
    "non_directory", "linked_directory", "linked_file", "reparse_file", "shared", "non_file",
])
def test_unsafe_metadata_stops_at_the_first_invalid_entry(monkeypatch, load, problem):
    root = Path("synthetic")
    filename = "dev-001.json" if load is development.load_development else "freshness.json"
    checked = []

    def inspect(path):
        checked.append(path)
        if path == root:
            mode = stat.S_IFREG if problem == "non_directory" else stat.S_IFDIR
            linked = problem == "linked_directory"
        else:
            modes = {"linked_file": stat.S_IFLNK, "non_file": stat.S_IFDIR}
            mode = modes.get(problem, stat.S_IFREG)
            linked = problem == "reparse_file"
        return SimpleNamespace(
            st_mode=mode, st_nlink=2 if problem == "shared" else 1,
            st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT if linked else 0,
        )

    with monkeypatch.context() as patch:
        patch.setattr(development, "DEVELOPMENT", root)
        patch.setattr(rubric, "KEYS", root)
        patch.setattr(Path, "lstat", inspect)
        patch.setattr(Path, "open", lambda *_: pytest.fail("Unexpected data read"))
        with pytest.raises(ValueError):
            load("dev-001")
    assert checked == ([root] if problem.endswith("directory") else [root, root / filename])
