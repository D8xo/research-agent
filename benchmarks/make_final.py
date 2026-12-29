"""Have a blank Claude session write the v2 final set, then seal it. The owner runs this.

The curator session gets no tools, no project files and no saved history. Case content is
never printed, and the readable files are removed when the script ends.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from . import seal
from .final_set import PER_CATEGORY, check_parts, mix_problems
from .rubric import CATEGORIES, FINAL_IDS

BRIEF = seal.ROOT / "curator-v2.md"
ATTEMPTS = 4
_TIMEOUT_SECONDS = 1200
_SYSTEM = (
    "You write sealed test data as raw JSON. Reply with one JSON array and nothing else: "
    "no prose, no Markdown fence. You cannot create files."
)
type Ask = Callable[[str, Path], str]


def ask_claude(
    prompt: str, folder: Path, system: str = _SYSTEM, *,
    model: str | None = None, effort: str | None = None,
) -> str:
    """One blank, unsaved session. The prompt goes over stdin, never in arguments."""
    command = [
        "claude", "-p", "--safe-mode", "--tools", "", "--strict-mcp-config",
        "--no-session-persistence", "--system-prompt", system,
        *(["--model", model] if model else []),
        *(["--effort", effort] if effort else []),
    ]
    try:
        result = subprocess.run(
            command, input=prompt, capture_output=True, text=True, cwd=folder,
            timeout=_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise seal.SealError("The claude command could not finish.") from None
    if result.returncode != 0:
        raise seal.SealError(
            f"The claude command failed (exit {result.returncode}). "
            "Check that `claude -p hello` works, then run this again."
        )
    return result.stdout


def _array(reply: str) -> str | None:
    start, end = reply.find("["), reply.rfind("]")
    if start < 0 or end < start:
        return None
    text = reply[start:end + 1]
    try:
        return text if type(json.loads(text)) is list else None
    except (ValueError, RecursionError):
        return None


def _problems(parts: list[str], category: str) -> list[str]:
    """Problems that rewriting this category's part can fix."""
    report = check_parts([part.encode("utf-8") for part in parts])
    first = CATEGORIES.index(category) * PER_CATEGORY
    ids = FINAL_IDS[first:first + PER_CATEGORY]
    found = [
        line for line in report.problems
        if line.startswith((f"{category}:", f"file {len(parts)}"))
        or re.match(r"case (final-\d{3})", line) and line.split()[1].rstrip(":") in ids
    ]
    if report.counts[category] != PER_CATEGORY:
        found.append(f"{category}: exactly {PER_CATEGORY} cases are required.")
    else:
        # The set-wide check only runs once all sixty exist. Apply this part's mix now.
        found.extend(
            line for line in mix_problems(report.cases)
            if line.startswith(f"{category}:") and line not in found
        )
    return found


def _used(parts: list[str]) -> str:
    """Names already taken by earlier parts, so a later part does not repeat them."""
    rows = [row for part in parts for row in json.loads(part) if type(row) is dict]
    return "\n".join(
        f"- {row.get('source_family')} | {row.get('template')} | {row.get('question')}"
        for row in rows
    )


def _task(brief: str, category: str, earlier: list[str]) -> str:
    first = CATEGORIES.index(category) * PER_CATEGORY
    lines = [
        brief,
        "\n---\nAn automated program is running this brief, so there is no owner to wait for.",
        f"Write only the `{category}` part now: case IDs {FINAL_IDS[first]} to "
        f"{FINAL_IDS[first + PER_CATEGORY - 1]}. Reply with the JSON array only.",
    ]
    if earlier:
        lines.append("Do not repeat any of these, already used by earlier parts:")
        lines.append(_used(earlier))
    return "\n".join(lines)


def write_part(
    ask: Ask, folder: Path, brief: str, category: str, earlier: list[str],
    say: Callable[[str], None] = print,
) -> str:
    """Draft, self-review and repair one category until it passes the checker."""
    task = _task(brief, category, earlier)
    draft = _array(ask(task, folder))
    if draft is not None:
        say(f"  {category}: reviewing")
        reviewed = _array(ask(
            f"{task}\n\nHere is a draft. Apply the self-review in section 11 and reply with "
            f"the whole corrected array only.\n\n{draft}", folder,
        ))
        draft = reviewed or draft
    for _ in range(ATTEMPTS):
        found = ["the reply was not a JSON array."] if draft is None else _problems(
            [*earlier, draft], category
        )
        if not found:
            return draft
        say(f"  {category}: fixing {len(found)} problem(s)")
        report = "\n".join(found)
        draft = _array(ask(
            f"{task}\n\nThe checker reported these problems. Reply with the whole corrected "
            f"array only.\n{report}\n\nPrevious attempt:\n{draft or '(none)'}", folder,
        )) or draft
    raise seal.SealError(f"The {category} part still fails the checker. Run this again.")


def make(ask: Ask = ask_claude) -> int:
    for path in (seal.MANIFEST, seal.ARCHIVE):
        if os.path.lexists(path):
            raise seal.SealError("A v2 set is already sealed here. Nothing was changed.")
    brief = BRIEF.read_text(encoding="utf-8")
    folder = Path(tempfile.mkdtemp(prefix="curator-"))
    try:
        parts, files = [], []
        for number, category in enumerate(CATEGORIES, 1):
            print(f"Part {number} of {len(CATEGORIES)}: {category}: writing", flush=True)
            parts.append(write_part(ask, folder, brief, category, parts))
            path = folder / f"part-{category}.json"
            path.write_text(parts[-1], encoding="utf-8")
            files.append(str(path))
        print("\nAll 60 cases pass the checker. Now choose your passphrase.")
        print("Save it in a password manager. Without it the set is lost.\n")
        for attempt in range(3):
            try:
                return seal.seal(files)
            except seal.SealError as error:
                if attempt == 2:
                    raise
                print(error)
        return 1
    finally:
        # Only this script created the folder, so it removes it on success and failure.
        shutil.rmtree(folder, ignore_errors=True)
        print("The readable copy has been deleted.")


def main() -> int:
    if len(sys.argv) > 1:
        print("Run this without arguments.", file=sys.stderr)
        return 2
    if not sys.stdin.isatty():
        print("Run this yourself in your own Terminal app, not through an assistant.",
              file=sys.stderr)
        return 2
    try:
        return make()
    except seal.SealError as error:
        print(error, file=sys.stderr)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
    except Exception as error:  # A traceback could print case content.
        print(f"Command failed ({type(error).__name__}).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
