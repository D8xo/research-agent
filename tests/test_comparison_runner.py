"""Real graph dispatches on synthetic controls only, without restart subprocesses."""

import pytest

from benchmarks.compare_agents import run_trial
from benchmarks.comparison_controls import controls
from benchmarks.paired import ARMS, compare
from benchmarks.scoring import score
from research_agent import graph


def control(case_id):
    return next(pair for pair in controls() if pair[0].case_id == case_id)


@pytest.fixture
def dispatched(monkeypatch):
    calls = []

    def record(name, handler):
        def dispatch(*args, **kwargs):
            calls.append(name)
            return handler(*args, **kwargs)

        return dispatch

    for name in ("web_search", "vector_search", "get_document", "calculate"):
        monkeypatch.setattr(graph, name, record(name, getattr(graph, name)))
    return calls


def test_all_arms_use_fresh_runs_and_report_the_real_dispatches(dispatched):
    case, key = control("dev-008")
    baseline = case.model_dump()
    results = []
    assert ARMS == ("fixed", "adaptive", "persistent")
    for arm in ARMS:
        dispatched.clear()
        result = run_trial(case, arm, None)
        trial = result.trial
        assert result.arm == arm and case.model_dump() == baseline
        assert trial.case_id == case.case_id and trial.outcome == "answer"
        assert [a.action["tool"] for a in trial.attempts] == dispatched
        assert dispatched == ["web_search", "vector_search"]
        assert all(a.run_id == trial.run_id and a.outcome == "succeeded" for a in trial.attempts)
        assert [a.sources for a in trial.attempts] == [["news8"], ["notes8"]]
        assert trial.latency_ms is not None and trial.latency_ms > 0
        assert 0 <= sum(a.duration_seconds for a in trial.attempts) <= trial.active_seconds + 1e-9
        results.append(result)

    assert len({r.trial.run_id for r in results}) == len(ARMS)
    assert len({r.conditions for r in results}) == 1
    report = compare([(case, key)], results)
    assert report["case_failures"][case.case_id] == {arm: [] for arm in ARMS}


def test_conversion_uses_the_calculator_after_retrieval(dispatched):
    case, key = control("dev-011")
    trial = run_trial(case, "fixed", None).trial
    assert dispatched == ["get_document", "calculate"]
    assert [a.action["tool"] for a in trial.attempts] == dispatched
    assert trial.attempts[-1].calculation["result"] == {"value": 300, "unit": "cm"}
    assert score(case, key, trial).passed


def test_transient_failure_is_charged_before_one_real_search_and_retry(dispatched):
    case, key = control("dev-018")
    trial = run_trial(case, "adaptive", key.interruption).trial
    assert trial.fault.event == "transient_failure" and trial.fault.tool_attempt == 1
    timeout, retry, lookup = trial.attempts
    assert timeout.outcome == "timeout" and not timeout.sources
    assert retry.outcome == lookup.outcome == "succeeded"
    assert retry.action == timeout.action and retry.step == timeout.step + 1
    assert dispatched == ["web_search", "vector_search"]
    result = score(case, key, trial)
    assert result.passed and result.recovered
    assert result.tool_attempts == 3 and result.duplicate_calls == 0


@pytest.mark.parametrize(("case_id", "arm"), [("dev-019", "fixed"), ("dev-020", "adaptive")])
def test_lost_in_memory_run_has_no_answer_or_invented_restart(case_id, arm):
    case, key = control(case_id)
    trial = run_trial(case, arm, key.interruption).trial
    assert trial.outcome == "failed" and not trial.claims
    assert len(trial.attempts) == 1
    if trial.fault is not None:
        assert trial.fault.resumed_pid is trial.fault.resumed_run_id is None
    result = score(case, key, trial)
    assert not result.passed and result.recovered is False


def test_unknown_arm_rejected_before_dispatch(dispatched):
    case, _ = control("dev-008")
    with pytest.raises(ValueError):
        run_trial(case, "unknown", None)
    assert not dispatched


def test_full_synthetic_schedule_and_both_fresh_process_restarts(monkeypatch):
    import json
    import os

    from benchmarks import compare_agents as runner

    results = []

    def observe(case, arm, fault):
        result = run_trial(case, arm, fault)
        results.append(result)
        return result

    monkeypatch.setattr(runner, "run_trial", observe)
    report = runner.run()
    assert report["scope"] == "synthetic-controls"
    assert len(results) == len({r.trial.run_id for r in results}) == 18
    assert [r.arm for r in results[::3]] == list(ARMS) * 2
    assert [report["arms"][a]["passed"] for a in ARMS] == [3, 4, 6]
    assert [report["arms"][a]["memory_losses"] for a in ARMS] == [2, 2, 0]
    assert [report["arms"][a]["tool_attempts"] for a in ARMS] == [11, 11, 13]
    for stats in report["arms"].values():
        assert stats["attempted"] == 6
        assert stats["duplicate_calls"] == stats["incomplete_dispatches"] == 0
        assert stats["timeouts"] == stats["retries"] == 1
        assert stats["total_cost_usd"] == 0

    lookup = {(r.trial.case_id, r.arm): r.trial for r in results}
    for case_id, key in ((case.case_id, key) for case, key in controls()):
        adaptive = lookup[case_id, "adaptive"]
        persistent = lookup[case_id, "persistent"]
        expected = [a.action for a in adaptive.attempts]
        assert expected == [a.action for a in persistent.attempts][:len(expected)]
        if case_id in ("dev-019", "dev-020"):
            fault = persistent.fault
            assert fault.event == key.interruption.event
            assert fault.original_pid == os.getpid() != fault.resumed_pid
            assert fault.resumed_run_id == persistent.run_id
            assert fault.resumed_attempts == 1 and fault.resumed_step == 2
            assert fault.resumed_seconds == fault.saved_seconds > 0
            assert [a.action["tool"] for a in persistent.attempts] == [
                "web_search", "vector_search"
            ]
        else:
            assert adaptive.claims == persistent.claims
            assert len(expected) == len(persistent.attempts)
    assert lookup["dev-009", "fixed"].attempts[1].sources == ["archive9"]
    assert lookup["dev-009", "adaptive"].attempts[1].sources == ["notes9"]
    output = json.dumps(report, allow_nan=False)
    assert "Saffron" not in output and all(r.trial.run_id not in output for r in results)


def test_failed_restart_has_no_fabricated_tail_or_replacement_run(monkeypatch):
    from benchmarks import compare_agents as runner

    def worker_failure(*args):
        raise TimeoutError("Worker unavailable")

    monkeypatch.setattr(runner, "restart", worker_failure)
    case, key = control("dev-019")
    result = run_trial(case, "persistent", key.interruption)
    assert result.dispatch_complete is False
    assert result.trial.outcome == "failed" and result.trial.unresolved_error
    assert len(result.trial.attempts) == 1 and result.trial.fault is None
    assert "recovery" in score(case, key, result.trial).failures


def test_no_input_selector_or_untrusted_restart_path(monkeypatch):
    from benchmarks import compare_agents as runner
    from benchmarks.comparison_restart import _database

    monkeypatch.setattr(runner, "run", lambda: pytest.fail("Unexpected trial"))
    monkeypatch.setattr("sys.argv", ["compare_agents", "--split", "another"])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    for folder in ("..", "compare-../../relative", "nested/compare-12345678"):
        with pytest.raises(ValueError):
            _database(folder)
