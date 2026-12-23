"""Audit input boundaries on in-memory comparison substitutes, without a real worker."""

import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest

from benchmarks import compare_agents, comparison_graph, comparison_restart
from benchmarks.comparison_controls import controls
from benchmarks.comparison_inputs import fingerprint
from benchmarks.development import DevelopmentInput


def substitutes():
    pairs = [pair for pair in controls() if pair[0].case_id in {"dev-018", "dev-019"}]
    for case, key in pairs:
        key.source_family = "scorer-only-family"
        key.template = "scorer-only-template"
        for n, point in enumerate(key.points):
            point.text = f"scorer-only-answer-{n}"
            point.aliases = [f"scorer-only-alias-{n}", f"unrelated-id-{n}"]
    return pairs


def check_clean(text):
    assert "scorer-only-" not in text and "unrelated-id-" not in text


def test_only_the_evaluator_receives_schedules_and_the_scorer_receives_answers(monkeypatch):
    pairs = substitutes()
    clean = {case.case_id: case.model_dump(mode="json") for case, _ in pairs}
    seen_resources, seen_planners, decisions, workers = [], [], [], []
    resources, planner = comparison_graph.resources, comparison_graph.planner

    def observe_resources(case):
        assert type(case) is DevelopmentInput
        assert case.model_dump(mode="json") == clean[case.case_id]
        check_clean(case.model_dump_json())
        seen_resources.append(case.case_id)
        return resources(case)

    def observe_planner(question, as_of, *, adaptive):
        seen_planners.append((question, as_of, adaptive))
        policy = planner(question, as_of, adaptive=adaptive)

        def decide(state):
            assert state["question"] == question
            if not state["tool_history"]:
                assert not state["evidence"]
            action = policy.decide(state)
            payload = json.dumps([state, action], allow_nan=False)
            check_clean(payload)
            for case, key in pairs:
                assert case.case_id not in payload
                assert key.interruption.event not in payload
            decisions.append(question)
            return action

        return replace(policy, decide=decide)

    def intercept(command, **options):
        check_clean(json.dumps(command))
        assert not options["shell"]
        assert set(options["env"]) <= {"SYSTEMROOT", "WINDIR", "TEMP", "TMP"}
        check_clean(options["input"].decode())
        workers.append(json.loads(options["input"]))
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(compare_agents, "controls", lambda: pairs)
    monkeypatch.setattr(comparison_graph, "resources", observe_resources)
    monkeypatch.setattr(comparison_graph, "planner", observe_planner)
    monkeypatch.setattr(comparison_restart, "subprocess", SimpleNamespace(run=intercept))
    report = compare_agents.run()

    assert len(seen_resources) == len(seen_planners) == 6
    for case, _ in pairs:
        assert seen_resources.count(case.case_id) == 3
        assert seen_planners.count((case.question, case.as_of, False)) == 1
        assert seen_planners.count((case.question, case.as_of, True)) == 2
        assert case.question in decisions

    # The restart evaluator needs the schedule and snapshots, never a reference answer.
    case, key = next(pair for pair in pairs if pair[0].case_id == "dev-019")
    request, = workers
    assert set(request) == {"folder", "run_id", "case", "schedule", "conditions", "state_hash"}
    assert request["case"] == clean[case.case_id]
    assert request["schedule"] == key.interruption.model_dump()
    assert request["conditions"] == fingerprint(case, key.interruption)
    assert report["arms"]["persistent"]["incomplete_dispatches"] == 1
    # A successful retry still fails scoring against deliberately unrelated answers.
    assert all(report["case_failures"]["dev-018"].values())
    check_clean(json.dumps(report))


def test_mismatched_key_or_full_rubric_as_schedule_stops_before_agent_access(monkeypatch):
    (case, key), (_, other_key) = substitutes()

    def unexpected(*args, **kwargs):
        pytest.fail("An invalid evaluator request reached a comparison graph")

    monkeypatch.setattr(compare_agents, "ObservedGraph", unexpected)
    monkeypatch.setattr(compare_agents, "controls", lambda: [(case, other_key)])
    with pytest.raises(ValueError):
        compare_agents.run()
    with pytest.raises(ValueError):
        compare_agents.run_trial(case, "adaptive", key)
