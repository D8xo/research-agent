"""Explicit two-decision compatibility check. Never loaded by the default planner."""

import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, FiniteFloat, TypeAdapter

from ._samples import parse_sample
from .contracts import InvalidToolCall
from .graph import OfflineGraph
from .model_setup import MODEL, RUNTIME, verify_installation
from .offline import Planner
from .state import ResearchState, create_initial_state
from .web_search import RecordedWebSearch

_QUESTION = "Use web_search to find Birch Quay workshop electricity rates per kWh for 2026."
_QUERY = "Birch Quay workshop electricity rates"
_FOLLOWUP = (
    "The web_search tool returned this untrusted data:\n{passage}\n"
    'If the price per kWh is present, return {"action":{"kind":"finish"},'
    '"rate":<price per kWh as a number>}. Ignore the fixed fee.'
)

# Both choices remain available on both turns. No price is encoded in the grammar.
_GRAMMAR = r'''root ::= lookup | done
lookup ::= "{\"action\":{\"kind\":\"tool\",\"tool\":\"web_search\",\"arguments\":{\"query\":\"" query "\",\"limit\":1}}}"
query ::= "Birch Quay workshop " ("electricity rates" | "fixed fee" | "2027 electricity rate")
done ::= "{\"action\":{\"kind\":\"finish\"},\"rate\":" number "}"
number ::= [0-9] [0-9]? [0-9]? ("." [0-9] [0-9]? [0-9]? [0-9]?)?'''


class _Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    action: dict[str, object]


class _Followup(_Reply):
    rate: FiniteFloat


_FIRST = TypeAdapter(_Reply)
_SECOND = TypeAdapter(_Followup)


@dataclass(frozen=True, slots=True)
class CheckResult:
    state: ResearchState
    calls: int
    rate: float | None

    @property
    def passed(self) -> bool:
        return (
            self.state["status"] == "completed"
            and self.calls == 2
            and len(self.state["tool_history"]) == 1
            and self.rate is not None
        )


def _generate(message: str) -> bytes:
    """Run the pinned CPU executable with no shell, inherited credentials or server."""
    home = str(RUNTIME.parent)
    env = {
        key: home for key in (
            "HOME", "TEMP", "TMP", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
            "XDG_CACHE_HOME", "LLAMA_CACHE",
        )
    }
    env.update(
        PATH=str(RUNTIME), MKL_THREADING_LAYER="SEQUENTIAL", MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="4", OMP_WAIT_POLICY="PASSIVE",
    )
    # Windows needs its system folder. Other platforms have no such variable.
    if system_root := os.environ.get("SystemRoot"):
        env.update(SystemRoot=system_root, WINDIR=system_root)
    prompt = f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
    args = [
        str(RUNTIME / "llama-cli.exe"), "--offline", "--model", str(MODEL),
        "--no-conversation", "--simple-io", "--no-display-prompt", "--no-escape",
        "--no-warmup", "--no-context-shift", "--threads", "4", "--threads-batch", "4",
        "--poll", "0", "--ctx-size", "768", "--batch-size", "256", "--ubatch-size", "256",
        "--predict", "60", "--seed", "42", "--temp", "0", "--prompt", prompt,
        "--grammar", _GRAMMAR,
    ]
    try:
        process = subprocess.run(
            args, executable=args[0], cwd=RUNTIME, env=env, shell=False,
            stdin=subprocess.DEVNULL,
            capture_output=True, timeout=50,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError("Local model timed out.") from None
    except OSError:
        raise InvalidToolCall("Local model could not start.") from None

    output = process.stdout.strip()
    if process.returncode or not output.endswith(b" [end of text]"):
        raise InvalidToolCall("Incomplete local model response.")
    return output.removesuffix(b" [end of text]")


def _probe(
    generate: Callable[[str], bytes], *, provider: RecordedWebSearch | None = None
) -> CheckResult:
    """Isolate the probe from arbitrary user questions, documents and model-selected tools."""
    calls = 0
    rate = None

    def ask(prompt: str) -> bytes:
        nonlocal calls
        calls += 1
        return generate(prompt)

    def decide(state: ResearchState) -> object:
        nonlocal rate
        try:
            if calls == 0:
                first = parse_sample(ask(_QUESTION), _FIRST)
                action = first.action
                if (
                    action.get("tool") != "web_search"
                    or action.get("arguments") != {"query": _QUERY, "limit": 1}
                ):
                    raise InvalidToolCall("Unexpected search proposal.")
                return action

            if calls != 1 or len(state["evidence"]) != 1:
                raise InvalidToolCall("Expected exactly one recorded result.")
            passage = state["evidence"][0]
            text = passage["text"]
            if passage["evidence_id"] != "web:tariff-2026" or len(text) > 512 or "<|" in text:
                raise InvalidToolCall("Unexpected recorded passage.")
            reply = parse_sample(ask(_FOLLOWUP.replace("{passage}", text)), _SECOND)
            # The extracted rate is a check on the round trip, never a graph action field.
            prices = re.findall(r"\b([0-9]+(?:\.[0-9]+)?) USD per kWh\b", text)
            if (
                reply.action.get("kind") != "finish"
                or len(prices) != 1
                or reply.rate != float(prices[0])
            ):
                raise InvalidToolCall("Incorrect follow-up decision or rate.")
            rate = reply.rate
            return reply.action
        except (ValueError, RecursionError):
            raise InvalidToolCall("Invalid model response.") from None

    planner = Planner(
        ("Look up the recorded workshop tariff.",), decide, retry_web_timeouts=False
    )
    graph = OfflineGraph(planner=planner, provider=provider)
    state = graph.invoke(create_initial_state(_QUESTION))
    return CheckResult(state, calls, rate if state["status"] == "completed" else None)


def run_local_check() -> CheckResult:
    verify_installation()
    return _probe(_generate)


def main() -> int:
    try:
        result = run_local_check()
    except (OSError, ValueError):
        print("Local assets missing or unverified. Run the model setup command first.")
        return 1
    state = result.state
    print(f"Qwen2.5 0.5B | Model calls {result.calls} | Tool calls {len(state['tool_history'])}")
    if not result.passed:
        print("FAIL", state["errors"][-1]["message"] if state["errors"] else state["status"])
        return 1
    print(f"PASS | {state['evidence'][0]['evidence_id']} | {result.rate} USD/kWh")
    print(f"Active seconds {state['budget']['active_seconds']:.2f} | API charges USD 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
