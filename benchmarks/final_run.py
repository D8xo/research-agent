"""The locked final evaluation. The owner runs `run` and `grade` in their own terminal.

    .venv/bin/python -B -m benchmarks.final_run freeze   record the settings, before any access
    .venv/bin/python -B -m benchmarks.final_run run      all 60 cases in all three configurations
    .venv/bin/python -B -m benchmarks.final_run grade    blinded wording review and the report

`run` and `grade` ask for the passphrase. Everything containing case content stays in
`private/` inside a folder outside the project. Only the report holds aggregates alone.
`grade --rehearsal FILE` grades a development rehearsal instead, to test the grading.
"""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from functools import partial
from pathlib import Path

from research_agent import local_model
from research_agent.local_model import Generate, ModelUnavailable, OllamaModel

from . import rehearsal, seal
from .development import DevelopmentInput, load_development
from .final_set import FinalSet, as_pair
from .make_final import ask_claude
from .observations import Trial
from .paired import ARMS, Result, compare
from .rehearsal_restart import restart
from .review import Ask, ReviewFailed, append_lines, read_lines, review
from .rubric import Rubric, load_rubric

ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / "frozen-v2.json"
FOLDER = Path.home() / "research-agent-final"
REVIEWER = "claude-opus-5-6"
# Set here so the owner's own Claude Code settings cannot change the grading.
REVIEWER_EFFORT = "high"
_FREE_BYTES = 1 << 30
_BROKEN_IN_A_ROW = 3
# Faults of this machine, not of a configuration. Such a run is discarded and repeated.
_MACHINE_FAULTS = frozenset({
    "OSError", "MemoryError", "PermissionError", "OperationalError", "DatabaseError",
})
type Pairs = Sequence[tuple[DevelopmentInput, Rubric]]


class Refused(ValueError):
    """A precondition failed. Messages never include case content."""


def current_configuration() -> dict:
    return rehearsal.configuration(local_model.model_digest(), local_model.server_version())


def freeze() -> int:
    if FROZEN.exists():
        raise Refused("The settings are already frozen. Delete the file only before any run.")
    config = current_configuration()
    if config["environment"]["low_power_mode"] == "on":
        raise Refused("Turn Low Power Mode off before freezing.")
    frozen = {
        "configuration": config, "sha256": rehearsal._sha(config),
        "sealed_set_sha256": seal._verified_public().private_sha256,
        "reviewer": {"model": REVIEWER, "effort": REVIEWER_EFFORT},
    }
    with FROZEN.open("x", encoding="utf-8") as handle:
        json.dump(frozen, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Frozen configuration {frozen['sha256']}. Commit {FROZEN.name} before the run.")
    return 0


def frozen_record() -> dict:
    if not FROZEN.exists():
        raise Refused("Nothing is frozen yet. Run the freeze command first.")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if rehearsal._sha(frozen["configuration"]) != frozen["sha256"]:
        raise Refused("The frozen settings file was altered.")
    return frozen


def frozen_configuration() -> dict:
    """The committed settings, only if this machine and code still match them."""
    config, now = frozen_record()["configuration"], current_configuration()
    if now != config:
        changed = sorted(k for k in config.keys() | now.keys() if config.get(k) != now.get(k))
        raise Refused(f"These settings changed since the freeze: {', '.join(changed)}.")
    return config


def sealed_pairs() -> Pairs:
    """Decrypt in memory. The overlap checks are not rerun, as development may have changed."""
    cases = FinalSet.model_validate_json(seal.unlock(), strict=True).cases
    return [as_pair(case) for case in cases]


def check_unchanged(config: dict) -> None:
    """Discard a run that changed code, a new model server or Low Power Mode could shape."""
    if rehearsal.code_digest() != config["code_sha256"]:
        raise Refused("The code changed during the run. Restore it, then run again.")
    if rehearsal._low_power() == "on":
        raise Refused("Low Power Mode is on. Plug in, turn it off, then run again.")
    if (
        local_model.server_version() != config["ollama"]
        or local_model.model_digest() != config["model_digest"]
    ):
        raise Refused("Ollama or the model changed during the run. Restore it, then run again.")


def check_ready(config: dict, folder: Path) -> None:
    """What must hold before a run starts. A finished run is never dropped for disk space."""
    check_unchanged(config)
    if shutil.disk_usage(folder).free < _FREE_BYTES:
        raise Refused("Less than 1 GB of disk space is free. Free some, then run again.")


def _private(folder: Path) -> Path:
    folder = folder.expanduser().resolve()
    project = ROOT.parent
    if any(path.exists() and os.path.samefile(path, project) for path in (folder, *folder.parents)):
        raise Refused("Results contain case content and must stay outside the project.")
    for path in (folder, folder / "private", folder / "private" / "tmp"):
        path.mkdir(mode=0o700, exist_ok=True)
    return folder / "private"


@contextmanager
def _locked(folder: Path) -> Iterator[None]:
    """Two commands writing the same files would spoil the evaluation."""
    with (folder / "lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused("Another run or grade command is already using this folder.") from None
        yield


def run(
    pairs: Pairs, generate: Generate, config: dict, folder: Path, *,
    reset: Callable = lambda: None, resume: Callable = restart,
    ready: Callable[[], None] = lambda: None, unchanged: Callable[[], None] = lambda: None,
    say: Callable[[str], None] = print,
) -> int:
    """Run every case and configuration that has no saved trial. Saved ones never rerun."""
    results = folder / "results.jsonl"
    saved = read_lines(results)
    digest = rehearsal._sha(config)
    if saved and saved[0].get("sha256") != digest:
        raise Refused("The saved results belong to other settings.")
    done = {
        (row["trial"]["case_id"], row["arm"]) for row in saved if row.get("type") == "trial"
    }
    total = len(pairs) * len(ARMS)
    if not saved:
        append_lines(results, [{"type": "configuration", "configuration": config, "sha256": digest}])
    elif len(done) < total:
        append_lines(results, [{"type": "resume", "date": date.today().isoformat()}])
    broken = 0
    for number, (case, key) in enumerate(pairs):
        offset = number % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            if (case.case_id, arm) in done:
                continue
            ready()
            try:
                reset()
            except ValueError:
                raise Refused(
                    "The model could not be reloaded. Restart Ollama, then run again."
                ) from None
            result, detail = rehearsal.run_trial(
                case, key.interruption, arm, generate, config, resume=resume
            )
            unchanged()  # A run made while conditions changed is discarded, not saved.
            if detail["harness_error"] in _MACHINE_FAULTS:
                raise Refused(
                    f"This Mac reported a fault ({detail['harness_error']}). "
                    "The run was not saved. Check disk space, then run again."
                )
            append_lines(results, [{
                "type": "trial", "arm": arm, "conditions": result.conditions,
                "dispatch_complete": result.dispatch_complete,
                "memory_lost": result.memory_lost,
                "trial": result.trial.model_dump(mode="json"), "detail": detail,
            }])
            done.add((case.case_id, arm))
            say(f"{len(done)} of {total} runs saved")
            broken = broken + 1 if detail["harness_error"] else 0
            if broken == _BROKEN_IN_A_ROW:
                raise Refused(
                    f"{broken} runs in a row broke. Check Ollama and disk space, then run again."
                )
    return 0


def _results(rows: list[dict]) -> list[Result]:
    return [
        Result(
            row["arm"], row["conditions"],
            Trial.model_validate_json(json.dumps(row["trial"]), strict=True),
            dispatch_complete=row["dispatch_complete"], memory_lost=row["memory_lost"],
        )
        for row in rows if row.get("type") == "trial"
    ]


def grade(
    pairs: Pairs, rows: list[dict], folder: Path, ask: Ask, *,
    say: Callable[[str], None] = print,
) -> dict:
    """Review unmatched claims blind, then score. Only aggregates leave this function."""
    config, digest = rows[0]["configuration"], rows[0].get("sha256")
    digest = digest or rehearsal._sha(config)
    results = _results(rows)
    trials: dict[str, list[Trial]] = {}
    for result in results:
        trials.setdefault(result.trial.case_id, []).append(result.trial)
    schedules = {case.case_id: key.interruption for case, key in pairs}

    def fingerprint(case, _):
        return rehearsal.conditions(case, schedules[case.case_id], config)

    # Refuse an incomplete or mismatched set of runs before spending any review on it.
    compare(pairs, results, fingerprint=fingerprint)
    with tempfile.TemporaryDirectory(prefix="review-") as empty:
        decisions = review(pairs, trials, folder / "decisions.jsonl", ask, Path(empty), say)
    paired = compare(pairs, results, fingerprint=fingerprint, reviews=decisions)
    details = {
        (row["trial"]["case_id"], row["arm"]): row.get("detail") or row["measurement"]
        for row in rows if row.get("type") == "trial"
    }
    inputs = {case.case_id: (case, key) for case, key in pairs}
    for arm in ARMS:
        measured = [
            rehearsal.measure(
                *inputs[r.trial.case_id], r, details[r.trial.case_id, arm],
                decisions.get(r.trial.case_id),
            )
            for r in results if r.arm == arm
        ]
        summary = paired["arms"][arm]
        summary["refused_actions"] = sum(row["refused_actions"] for row in measured)
        summary["harness_errors"] = sum(row["harness_error"] is not None for row in measured)
        summary["survived_interruption"] = rehearsal.totals(measured)["survived_interruption"]
    reviewed = [d for case in decisions.values() for d in case.values()]
    return {
        "version": "v2", "date": date.today().isoformat(), "cases": len(pairs),
        "runs": len(results), "configuration_sha256": digest,
        "model": config["model"], "model_digest": config["model_digest"],
        # Grading may run later than the runs. Any code change in between is disclosed.
        "grading_code_sha256": (code := rehearsal.code_digest()),
        "code_changed_since_runs": code != config["code_sha256"],
        "evaluation_restarts": sum(row.get("type") == "resume" for row in rows),
        "review": {
            "reviewer": f"a blank {REVIEWER} session at {REVIEWER_EFFORT} effort, "
            "blind to configuration",
            "claims_reviewed": len(reviewed),
            "unsupported": sum(d.unsupported for d in reviewed),
        },
        "cost": "unavailable: no billed API was used by the agent",
        "arms": paired["arms"], "paired": paired["paired"], "notes": list(rehearsal.NOTES[:3]),
    }


def _write_report(folder: Path, report: dict) -> None:
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (folder / "report.json").write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved to {folder / 'report.json'}. It holds totals only, so it can be shared.")


def _reviewer() -> Ask:
    return partial(ask_claude, model=REVIEWER, effort=REVIEWER_EFFORT)


def _grade_rehearsal(path: Path) -> int:
    rows = read_lines(path)
    ids = sorted({row["trial"]["case_id"] for row in rows if row.get("type") == "trial"})
    pairs = [(load_development(i), load_rubric(i)) for i in ids]
    folder = path.resolve().parent
    _write_report(folder, grade(pairs, rows, folder, _reviewer()))
    return 0


def _run_command(folder: Path) -> int:
    config = frozen_configuration()
    private = _private(folder)
    # Restart checkpoints hold case text, so they stay in the private folder.
    tempfile.tempdir = str(private / "tmp")
    with _locked(private):
        ready = partial(check_ready, config, private)
        ready()
        if os.path.exists("/usr/bin/caffeinate"):
            # Keeps the Mac from idle sleeping until this process ends.
            subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        return run(
            sealed_pairs(), OllamaModel(), config, private,
            reset=local_model.reset_model, ready=ready,
            unchanged=partial(check_unchanged, config),
        )


def _grade_command(folder: Path) -> int:
    """Grading needs neither Ollama nor an unchanged machine, only the saved runs."""
    frozen = frozen_record()
    private = _private(folder)
    with _locked(private):
        rows = read_lines(private / "results.jsonl")
        if not rows or rows[0].get("sha256") != frozen["sha256"]:
            raise Refused("There are no results for the frozen settings in this folder.")
        expected = seal._verified_public().total * len(ARMS)
        saved = sum(row.get("type") == "trial" for row in rows)
        if saved != expected:
            raise Refused(f"Only {saved} of {expected} runs are saved. Use `run` again first.")
        if seal._verified_public().private_sha256 != frozen["sealed_set_sha256"]:
            raise Refused("The sealed set is not the one that was frozen.")
        report = grade(sealed_pairs(), rows, private, _reviewer())
        report["sealed_set_sha256"] = frozen["sealed_set_sha256"]
        _write_report(private.parent, report)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("freeze", "run", "grade"))
    parser.add_argument("--folder", type=Path, default=FOLDER, help="Private results folder")
    parser.add_argument("--rehearsal", type=Path, help="With grade: a rehearsal results file")
    args = parser.parse_args(argv)
    if args.rehearsal and args.command != "grade":
        print("--rehearsal only applies to grade.", file=sys.stderr)
        return 2
    private = args.command != "freeze" and not args.rehearsal
    if private and not sys.stdin.isatty():
        print("Run this yourself in your own Terminal app, not through an assistant.",
              file=sys.stderr)
        return 2
    try:
        if args.command == "freeze":
            return freeze()
        if args.rehearsal:
            return _grade_rehearsal(args.rehearsal)
        return (_run_command if args.command == "run" else _grade_command)(args.folder)
    except (Refused, ReviewFailed, seal.SealError, ModelUnavailable) as error:
        print(error, file=sys.stderr)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.", file=sys.stderr)
    except Exception as error:  # A traceback could print case content.
        print(f"Command failed ({type(error).__name__}). Saved runs are kept.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
