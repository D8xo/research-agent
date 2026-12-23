"""Run the offline workshop demo and inspect saved runs from PowerShell."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .limits import MAX_TOOL_ATTEMPTS
from .persistence import SqliteRuns
from .state import ResearchState


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default errors can echo raw questions, IDs and file paths.
        self.exit(2, f"Invalid arguments. Run {self.prog} --help for usage.\n")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="python -m research_agent", allow_abbrev=False,
        description="Research the fictional workshop cost using local data only.",
    )
    parser.add_argument("--db", type=Path, default=Path("research-runs.sqlite3"),
                        help="Local SQLite file (default: research-runs.sqlite3)")
    parser.add_argument("--json", action="store_true", help="Print one JSON object")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Start a new run", allow_abbrev=False)
    run.add_argument("question", help="Complete workshop question in quotes")
    run.add_argument(
        "--pause-after", type=int, choices=range(1, MAX_TOOL_ATTEMPTS + 1), metavar="N",
        help=f"Pause after N saved tool attempts (1 to {MAX_TOOL_ATTEMPTS})",
    )
    for name, help_text in (
        ("resume", "Continue a saved run"),
        ("trace", "Inspect saved redacted steps without running any tools"),
        ("clarify", "Provide a complete question for a waiting run"),
    ):
        command = commands.add_parser(name, help=help_text, allow_abbrev=False)
        command.add_argument("run_id")
        if name == "clarify":
            command.add_argument("question")
    return parser


def _show_trace(state: ResearchState, as_json: bool) -> None:
    if as_json:
        print(json.dumps({k: state[k] for k in ("run_id", "status", "trace")}, allow_nan=False))
        return
    print(f"Run {state['run_id']}  {state['status']}")
    if not state["trace"]:
        print("No recorded steps.")
        return
    print("Step  Node           Outcome       Next           Attempt    Time (ms)")
    for event in state["trace"]:
        print(
            f"{event['step']:>4}  {event['node']:<13}  {event['outcome']:<12}  "
            f"{event['next_node'] or '-':<13}  {event['attempt'] or '-':>7}  "
            f"{event['duration_seconds'] * 1000:>11.3f}"
        )


def _show_result(state: ResearchState, as_json: bool) -> None:
    action = state["next_action"]
    prompt = action["question"] if action and action["kind"] == "clarify" else None
    attempts = len(state["tool_history"])
    if as_json:
        print(json.dumps({
            "run_id": state["run_id"], "status": state["status"],
            "step_count": state["step_count"], "tool_attempts": attempts,
            "final_answer": state["final_answer"], "stop_reason": state["stop_reason"],
            "clarification": prompt,
        }, allow_nan=False))
        return
    steps = state["step_count"]
    print(
        f"{state['status']}  |  {steps} step{'s' if steps != 1 else ''}  |  "
        f"{attempts} tool attempt{'s' if attempts != 1 else ''}"
    )
    if state["status"] == "running":
        print(f"Paused. Continue with resume {state['run_id']} using the same database.")
    elif prompt:
        print(prompt)
        print(f'Use clarify {state["run_id"]} "your complete question".')
    elif message := state["final_answer"] or state["stop_reason"]:
        print(message)


def main(argv: list[str] | None = None) -> int:
    """Return a process exit code without printing raw exceptions or saved state."""
    saved_id = None
    try:
        args = _parser().parse_args(argv)
        if hasattr(args, "question") and not args.question.strip():
            print("Provide a nonempty question.", file=sys.stderr)
            return 2
        if args.command != "run" and (not args.db.is_file() or not args.db.stat().st_size):
            print("Select an existing research database with --db.", file=sys.stderr)
            return 2

        with SqliteRuns(args.db, create=args.command == "run") as runs:
            if args.command == "run":
                saved_id = runs.prepare(args.question)
                if not args.json:
                    print(f"Run {saved_id}", flush=True)
                state = runs.resume(saved_id, pause_after=args.pause_after)
            elif args.command == "trace":
                _show_trace(runs.load(args.run_id), args.json)
                return 0
            elif args.command == "clarify":
                state = runs.clarify(args.run_id, args.question)
            else:
                state = runs.resume(args.run_id)

        if not args.json and saved_id is None:
            print(f"Run {state['run_id']}")
        _show_result(state, args.json)
        return 1 if state["status"] == "failed" else 0
    except SystemExit as exc:
        return int(exc.code)  # argparse help or usage
    except KeyboardInterrupt:
        code, message = 130, "Interrupted."
    except KeyError:
        code, message = 2, "Run not found. Check the ID and database."
    except ValueError:
        code, message = 2, "Check the database, run ID and whether this command applies."
    except (OSError, sqlite3.Error, RuntimeError):
        code, message = 1, "Could not complete the command. Check the local database."

    if saved_id is not None:
        message += f" Use resume {saved_id} with the same database."
    print(message, file=sys.stderr)
    return code
