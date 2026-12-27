import json
import re

import pytest

from benchmarks import make_final, seal
from tests.test_final_set import MARKER, full_set
from tests.test_seal import PASSPHRASE, box  # noqa: F401


def part_for(prompt):
    category = re.findall(r"Write only the `(\w+)` part now", prompt)[-1]
    return [row for row in full_set() if row["category"] == category]


def test_parts_are_written_sealed_and_removed_without_printing_content(box, capsys):
    folders = []

    def ask(prompt, folder):
        folders.append(folder)
        assert box.project not in folder.parents
        return f"```json\n{json.dumps(part_for(prompt))}\n```"

    box.answers[:] = [PASSPHRASE] * 2
    assert make_final.make(ask) == 0
    assert seal.ARCHIVE.exists() and seal.MANIFEST.exists()
    assert not folders[0].exists()
    output = capsys.readouterr().out
    assert MARKER not in output and PASSPHRASE not in output


def test_a_bad_part_is_repaired_from_content_free_problems(box):
    prompts = []

    def ask(prompt, folder):
        prompts.append(prompt)
        rows = part_for(prompt)
        if "checker reported" not in prompt and rows[0]["category"] == "insufficient":
            for row in rows:  # Every case abstains, which breaks the required mix.
                row["outcome"] = "abstain"
                row["points"][0]["sources"] = [row["sources"][0]["source_id"]]
        return json.dumps(rows)

    box.answers[:] = [PASSPHRASE] * 2
    assert make_final.make(ask) == 0
    assert any("at least 3 clarify" in prompt for prompt in prompts)


def test_failure_seals_nothing_and_removes_the_drafts(box, capsys):
    folders = []

    def ask(prompt, folder):
        folders.append(folder)
        return f"{MARKER} is not an array"

    with pytest.raises(seal.SealError):
        make_final.make(ask)
    assert not seal.MANIFEST.exists() and not folders[0].exists()
    assert MARKER not in capsys.readouterr().out


def test_it_refuses_to_run_without_a_terminal(capsys, monkeypatch):
    monkeypatch.setattr(make_final.sys, "argv", ["make_final"])
    monkeypatch.setattr(make_final.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(make_final, "make", lambda: pytest.fail("Unexpected run"))
    assert make_final.main() == 2
    assert "Terminal" in capsys.readouterr().err
