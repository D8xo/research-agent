"""The three-configuration rehearsal, with a scripted model and real process restarts."""

import json
from functools import partial

import pytest

from benchmarks import rehearsal, rehearsal_restart
from benchmarks.case_resources import case_resources
from benchmarks.development import CASE_IDS, load_development
from benchmarks.final_set import FinalInput, check_parts
from benchmarks.rubric import Interruption, load_rubric
from research_agent import create_initial_state, local_model
from research_agent.graph import OfflineGraph
from tests.test_final_set import full_set

RESUME = partial(rehearsal_restart.restart, command=("-m", "tests.test_rehearsal"))


def scripted(messages, schema, timeout):
    """A stand-in that knows the keys. It holds no memory, so a new process agrees."""
    question = next(m["content"] for m in messages if m["role"] == "user").split("\n")[0]
    known = next((
        (load_development(i), load_rubric(i)) for i in CASE_IDS
        if question == f"Question: {load_development(i).question}"
    ), None)
    if known is None:
        return _unknown_case(question.removeprefix("Question: "), schema)
    case, key = known
    if "needs_calculation" in schema.get("properties", {}):
        return json.dumps({"local_query": case.question, "web_query": case.question,
                           "needs_calculation": key.calculation is not None})
    offered = {
        c["properties"]["tool"]["const"] for c in schema["anyOf"] if "tool" in c["properties"]
    }
    closing = any("outcome" in c["properties"] for c in schema["anyOf"])
    if offered and offered <= {"vector_search", "web_search"} and not closing:
        name = sorted(offered)[0]
        return json.dumps({"kind": "tool", "tool": name, "arguments": {"query": case.question}})
    text = "\n".join(m["content"] for m in messages)
    if key.calculation and "Result: " not in text:
        return json.dumps({
            "kind": "tool", "tool": "calculate", "arguments": key.calculation.arguments,
        })
    lines = text.splitlines()
    sources = {source.source_id: source for source in case.sources}
    claims = [{"text": point.text, "citations": [
        next(
            line.split("]")[0][1:] for i, line in enumerate(lines)
            if line.startswith("[E") and json.dumps(sources[sid].text) in lines[i + 2]
        ) for sid in point.sources
    ]} for point in key.points]
    return json.dumps({"kind": "finish", "outcome": key.outcome, "claims": claims})


def _unknown_case(question, schema):
    """For synthetic cases: search whatever is offered first, then abstain."""
    offered = sorted(
        c["properties"]["tool"]["const"] for c in schema["anyOf"] if "tool" in c["properties"]
    )
    closing = any("outcome" in c["properties"] for c in schema["anyOf"])
    if offered and not closing:
        return json.dumps({"kind": "tool", "tool": offered[0], "arguments": {"query": question}})
    return json.dumps({"kind": "finish", "outcome": "abstain",
                       "claims": [{"text": "Unknown.", "citations": []}]})


@pytest.fixture(scope="module")
def recovery():
    ids = ["dev-018", "dev-019", "dev-020"]
    config = rehearsal.configuration("test-digest")
    resets = []
    report = rehearsal.rehearse(
        ids, scripted, config, resume=RESUME, reset=lambda: resets.append(1)
    )
    return report, resets


def trial(report, case_id, arm):
    return next(
        row for row in report["trials"]
        if row["arm"] == arm and row["trial"]["case_id"] == case_id
    )


def test_only_the_checkpointed_configuration_survives_a_stop(recovery):
    report, resets = recovery
    assert len(resets) == 9
    summary = report["summary"]
    assert summary["persistent"]["survived_interruption"] == "3/3", report["measurements"]
    assert summary["persistent"]["strict_scorer_passes"] == "3/3"
    for arm in ("fixed", "adaptive"):
        assert summary[arm]["survived_interruption"] == "1/3"  # The timeout only.
        for case_id in ("dev-019", "dev-020"):
            row = trial(report, case_id, arm)
            assert row["memory_lost"] and row["trial"]["outcome"] == "failed"
    assert all(s["duplicate_calls"] == 0 and s["harness_errors"] == 0 for s in summary.values())
    assert report["paired"]["paired"]["fixed_vs_persistent"]["overall"]["right_only"] == 2


def test_every_configuration_meets_the_same_schedule(recovery):
    report, _ = recovery
    for arm in rehearsal.ARMS:
        first = trial(report, "dev-018", arm)["trial"]
        web = [a for a in first["attempts"] if a["action"]["tool"] == "web_search"]
        assert [a["outcome"] for a in web[:2]] == ["timeout", "succeeded"]
        assert first["fault"] == {**first["fault"], "tool_attempt": 1}
    for case_id in ("dev-019", "dev-020"):
        fault = trial(report, case_id, "persistent")["trial"]["fault"]
        assert fault["original_pid"] != fault["resumed_pid"]


def test_single_pass_fixes_its_queries_and_never_searches_twice():
    case = load_development("dev-004")
    tools = case_resources(case)
    replies = [
        "not a plan",
        {"local_query": "charts", "web_query": "oversized charts", "needs_calculation": False},
        "not an action",
        {"kind": "finish", "outcome": "abstain",
         "claims": [{"text": "Unknown.", "citations": []}]},
    ]
    sent = []

    def generate(messages, schema, timeout):
        sent.append((messages, schema))
        reply = replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply)

    graph = OfflineGraph(
        planner=local_model.single_pass_planner(case.as_of, generate),
        registry=tools.registry, provider=tools.provider,
    )
    state = graph.invoke(create_initial_state(case.question))
    assert state["status"] == "completed", state["stop_reason"]
    assert [r["action"]["arguments"]["query"] for r in state["tool_history"]] == [
        "charts", "oversized charts",
    ]
    # The plan is made from the question and date alone. Only the end is open.
    assert [len(messages) for messages, _ in sent[:2]] == [2, 2]
    offered = [c["properties"]["kind"]["const"] for c in sent[-1][1]["anyOf"]]
    assert set(offered) <= {"finish", "clarify"}


def test_single_pass_calculates_only_when_the_plan_said_so():
    case = load_development("dev-011")
    config = rehearsal.configuration("test-digest")
    result, _ = rehearsal.run_trial(case, None, "fixed", scripted, config)
    assert [a.action["tool"] for a in result.trial.attempts] == [
        "vector_search", "web_search", "calculate",
    ]
    assert result.trial.outcome == "answer"


def test_a_crashed_restart_stays_in_the_results():
    case, key = load_development("dev-019"), load_rubric("dev-019")
    broken = partial(rehearsal_restart.restart, command=("-c", "raise SystemExit(1)"))
    config = rehearsal.configuration("test-digest")
    result, detail = rehearsal.run_trial(
        case, key.interruption, "persistent", scripted, config, resume=broken
    )
    assert detail["harness_error"] == "The restarted process exited 1: no message"
    assert result.trial.outcome == "failed" and not result.dispatch_complete
    assert not rehearsal.measure(case, key, result, detail)["survived_interruption"]


def test_a_missing_model_stops_the_rehearsal_instead_of_scoring_it():
    def generate(*_):
        raise local_model.ModelUnavailable("gone")

    with pytest.raises(local_model.ModelUnavailable):
        rehearsal.run_trial(
            load_development("dev-001"), None, "adaptive", generate,
            rehearsal.configuration("test-digest"),
        )


def test_the_configuration_binds_the_model_prompts_and_code():
    first, second = rehearsal.configuration("a"), rehearsal.configuration("b")
    case = load_development("dev-001")
    assert first["code_sha256"] == second["code_sha256"]
    assert rehearsal.conditions(case, None, first) != rehearsal.conditions(case, None, second)


def test_only_new_files_and_development_cases_are_accepted(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(local_model, "model_digest", lambda: pytest.fail("Contacted the server"))
    assert rehearsal.main(["final-001"]) == 2
    existing = tmp_path / "report.jsonl"
    existing.write_text("keep")
    assert rehearsal.main(["--out", str(existing), "dev-001"]) == 2
    assert rehearsal.main(["--out", str(tmp_path / "missing" / "r.jsonl"), "dev-001"]) == 2
    assert existing.read_text() == "keep"


def test_each_trial_is_on_disk_before_a_later_failure(tmp_path, monkeypatch):
    calls = []

    def model(messages, schema, timeout):
        calls.append(1)
        if len(calls) > 9:
            raise local_model.ModelUnavailable("gone")
        return scripted(messages, schema, timeout)

    monkeypatch.setattr(local_model, "model_digest", lambda: "test-digest")
    monkeypatch.setattr(local_model, "server_version", lambda: "test")
    monkeypatch.setattr(local_model, "reset_model", lambda: None)
    monkeypatch.setattr(rehearsal, "OllamaModel", lambda: model)
    out = tmp_path / "results.jsonl"
    assert rehearsal.main(["--out", str(out), "dev-001", "dev-002"]) == 1
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert [line["type"] for line in lines][:2] == ["configuration", "trial"]
    assert all(line["conditions"] for line in lines[1:])


def test_an_unexpected_error_fails_only_its_own_run():
    def model(*_):
        raise AttributeError("surprise")

    config = rehearsal.configuration("test-digest")
    result, detail = rehearsal.run_trial(
        load_development("dev-001"), None, "adaptive", model, config
    )
    assert result.trial.outcome == "failed" and detail["harness_error"] == "AttributeError"


@pytest.mark.parametrize("event", ["after_result_save", "after_checkpoint"])
def test_a_final_format_case_restarts(event):
    rows = check_parts([json.dumps(full_set()).encode()]).cases
    row = rows[0].model_dump(mode="json")
    case = FinalInput.model_validate_json(json.dumps(
        {name: row[name] for name in ("case_id", "question", "as_of", "sources")}
        | {"split": "final"}
    ), strict=True)
    schedule = Interruption(event=event, tool_attempt=1)
    config = rehearsal.configuration("test-digest")
    result, detail = rehearsal.run_trial(
        case, schedule, "persistent", scripted, config, resume=RESUME
    )
    assert detail["harness_error"] is None, detail
    assert result.trial.outcome == "abstain" and result.trial.fault.event == event


if __name__ == "__main__":
    raise SystemExit(rehearsal_restart.main(scripted))
