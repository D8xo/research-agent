"""The locked evaluation and its blinded grading, on synthetic cases only."""

import json
from functools import partial

import pytest

from benchmarks import final_run, make_final, rehearsal, rehearsal_restart, review, seal
from benchmarks.final_set import as_pair, check_parts
from benchmarks.observations import Claim, Trial
from benchmarks.reference import reference_trial
from benchmarks.rubric import CATEGORIES
from benchmarks.scoring import Review, claim_key, score
from tests.test_final_set import MARKER, full_set
from tests.test_rehearsal import scripted
from tests.test_seal import PASSPHRASE, box, seal_ok  # noqa: F401

RESUME = partial(rehearsal_restart.restart, command=("-m", "tests.test_rehearsal"))


def pairs():
    cases = check_parts([json.dumps(full_set()).encode()]).cases
    # One per category, plus a recovery case with a process stop.
    wanted = [f"final-{n * 10 + 1:03d}" for n in range(len(CATEGORIES))] + ["final-052"]
    return [as_pair(case) for case in cases if case.case_id in wanted]


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    folder = tmp_path_factory.mktemp("final")
    config = rehearsal.configuration("test-digest")
    said = []
    final_run.run(pairs(), scripted, config, folder, resume=RESUME, say=said.append)
    return folder, config, said


def saved(folder):
    return [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]


def grader(seen):
    """Says every claim is supported and covers nothing."""
    def ask(prompt, folder, system):
        seen.append(prompt)
        material = json.loads(prompt[prompt.index("\n{\n"):])
        return json.dumps([{
            "claim": row["claim"], "covers": [], "extra_sources": [],
            "unsupported": False, "no_fact": False,
        } for row in material["claims"]])

    return ask


def test_every_run_is_saved_once_and_never_rerun(finished):
    folder, config, said = finished
    rows = saved(folder)
    assert sum(r["type"] == "trial" for r in rows) == 21 == len(said)
    assert MARKER not in " ".join(said)

    def refuse(*_):
        raise AssertionError("A saved run was repeated.")

    before = saved(folder)
    final_run.run(pairs(), refuse, config, folder, say=said.append)
    assert saved(folder) == before  # A finished evaluation records no restart.
    with pytest.raises(final_run.Refused, match="other settings"):
        final_run.run(pairs(), refuse, rehearsal.configuration("other"), folder)


def test_an_interrupted_evaluation_continues_where_it_stopped(tmp_path):
    config = rehearsal.configuration("test-digest")
    calls = []

    def stops(*args):
        calls.append(1)
        if len(calls) > 7:
            raise KeyboardInterrupt
        return scripted(*args)

    with pytest.raises(KeyboardInterrupt):
        final_run.run(pairs()[:2], stops, config, tmp_path, say=lambda _: None)
    before = [r for r in saved(tmp_path) if r["type"] == "trial"]
    assert 0 < len(before) < 6
    with (tmp_path / "results.jsonl").open("a") as handle:
        handle.write('{"type": "trial", "cut off')
    final_run.run(pairs()[:2], scripted, config, tmp_path, say=lambda _: None)
    after = [r for r in saved(tmp_path) if r["type"] == "trial"]
    assert len(after) == 6 and after[:len(before)] == before


def test_grading_is_blind_and_the_report_holds_totals_only(finished, tmp_path):
    folder = finished[0]
    seen = []
    report = final_run.grade(pairs(), saved(folder), tmp_path, grader(seen), say=lambda _: None)
    text = json.dumps(report)
    assert MARKER not in text and "final-0" not in text
    assert report["runs"] == 21 and set(report["arms"]) == set(rehearsal.ARMS)
    assert report["review"]["claims_reviewed"] > 0 and seen
    for prompt in seen:
        material = prompt[prompt.index("\n{\n"):]
        for word in ("fixed", "adaptive", "persistent", "run_id", "latency"):
            assert word not in material
    # Decisions are kept, so grading again asks nothing.
    again = final_run.grade(pairs(), saved(folder), tmp_path, grader(seen := []), say=print)
    assert not seen and again["arms"] == report["arms"]


def test_the_grader_does_not_depend_on_the_owners_settings(tmp_path, monkeypatch):
    commands = []

    def fake(command, **_):
        commands.append(command)
        return type("Done", (), {"returncode": 0, "stdout": "[]"})

    monkeypatch.setattr(make_final.subprocess, "run", fake)
    final_run._reviewer()("prompt", tmp_path, review.SYSTEM)
    command = commands[0]
    assert "--safe-mode" in command
    assert command[command.index("--model") + 1] == final_run.REVIEWER
    assert command[command.index("--effort") + 1] == final_run.REVIEWER_EFFORT


def test_grading_refuses_missing_runs_before_any_review(finished, tmp_path):
    rows = saved(finished[0])
    rows.remove(next(r for r in rows if r["type"] == "trial"))
    with pytest.raises(ValueError, match="exactly one trial"):
        final_run.grade(pairs(), rows, tmp_path, lambda *_: pytest.fail("Reviewed"))


def test_the_sealed_set_opens_only_with_the_passphrase(box):
    seal_ok(box)
    box.answers[:] = [PASSPHRASE]
    opened = final_run.sealed_pairs()
    assert len(opened) == 60 and opened[0][0].split == "final"
    box.answers[:] = ["a wrong passphrase"]
    with pytest.raises(seal.SealError):
        final_run.sealed_pairs()


def test_settings_must_match_the_freeze(tmp_path, monkeypatch, capsys):
    config = rehearsal.configuration("frozen-digest")
    config["environment"]["low_power_mode"] = "off"
    monkeypatch.setattr(final_run, "FROZEN", tmp_path / "frozen.json")
    monkeypatch.setattr(final_run, "current_configuration", lambda: config)
    with pytest.raises(final_run.Refused, match="freeze"):
        final_run.frozen_configuration()
    assert final_run.freeze() == 0
    assert final_run.frozen_configuration() == config
    with pytest.raises(final_run.Refused, match="already"):
        final_run.freeze()
    changed = config | {"model_digest": "another"}
    monkeypatch.setattr(final_run, "current_configuration", lambda: changed)
    with pytest.raises(final_run.Refused, match="model_digest"):
        final_run.frozen_configuration()


@pytest.mark.parametrize("command", ["run", "grade"])
def test_private_commands_need_the_owners_terminal(command, monkeypatch, capsys):
    monkeypatch.setattr(final_run.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(final_run, "sealed_pairs", lambda: pytest.fail("Opened"))
    assert final_run.main([command]) == 2
    assert "Terminal" in capsys.readouterr().err


def test_results_cannot_be_written_inside_the_project():
    with pytest.raises(final_run.Refused, match="outside"):
        final_run._private(final_run.ROOT.parent / "results")


# Scoring with review decisions.

def calculation_pair():
    return pairs()[list(CATEGORIES).index("calculation")]


def trial_for(case, key, claims):
    return Trial.model_validate(
        reference_trial(case, key).model_dump() | {"claims": [c.model_dump() for c in claims]}
    )


def reviewed(case, key, text, cites, **decision):
    claim = Claim(text=text, citations=cites)
    return score(case, key, trial_for(case, key, [claim]), {
        claim_key(text, cites): Review(**decision),
    })


def test_a_reviewed_claim_can_cover_a_point_in_other_words():
    case, key = calculation_pair()
    source, value = key.points[0].sources[0], f"{key.calculation.value:g}"
    text = f"It comes to {value} cm."
    covers = frozenset({0})
    assert reviewed(case, key, text, [source], covers=covers).passed
    assert "unreviewed_claim" in score(
        case, key, trial_for(case, key, [Claim(text=text, citations=[source])])
    ).failures
    assert "missing_point" in reviewed(case, key, text, [source]).failures
    assert "unsupported_claim" in reviewed(
        case, key, text, [source], covers=covers, unsupported=True
    ).failures
    assert "calculation" in reviewed(
        case, key, "It is longer than before.", [source], covers=covers
    ).failures
    other = next(s.source_id for s in case.sources if s.source_id != source)
    collected_both = [source, other]
    assert "citation" in reviewed(case, key, text, collected_both, covers=covers).failures


def test_the_calculators_own_unit_counts_as_reporting_the_number():
    case, key = calculation_pair()
    target = key.calculation.model_copy(update={"value": key.calculation.value / 100, "unit": "m"})
    meters = key.model_copy(update={"calculation": target})
    source, result = key.points[0].sources[0], f"{key.calculation.value:g}"
    claim = Claim(text=f"It comes to {result} cm.", citations=[source])
    failures = score(case, meters, trial_for(case, key, [claim]), {
        claim_key(claim.text, claim.citations): Review(covers=frozenset({0})),
    }).failures
    assert "calculation" not in failures, failures


def test_a_statement_without_facts_is_ignored():
    case, key = calculation_pair()
    good = Claim(text=key.points[0].text, citations=key.points[0].sources)
    greeting = Claim(text="Happy to help.", citations=[])
    result = score(case, key, trial_for(case, key, [good, greeting]), {
        claim_key(greeting.text, []): Review(no_fact=True),
    })
    assert result.passed, result.failures


@pytest.mark.parametrize("reply", [
    "[]", "not json", '[{"claim": 1}]',
    '[{"claim":2,"covers":[],"extra_sources":[],"unsupported":false,"no_fact":false}]',
    '[{"claim":1,"covers":[9],"extra_sources":[],"unsupported":false,"no_fact":false}]',
    '[{"claim":1,"covers":[],"extra_sources":["zz"],"unsupported":false,"no_fact":false}]',
])
def test_a_malformed_decision_is_not_accepted(reply):
    _, key = calculation_pair()
    with pytest.raises(ValueError):
        review.parse(reply, key, [("a claim", ("s1",))])


def test_grading_works_after_the_machine_or_code_changed(finished, tmp_path, monkeypatch):
    folder, config, _ = finished
    monkeypatch.setattr(final_run.local_model, "_request", lambda *_: pytest.fail("Ollama"))
    monkeypatch.setattr(rehearsal, "code_digest", lambda: "edited")
    report = final_run.grade(pairs(), saved(folder), tmp_path, grader([]), say=lambda _: None)
    assert report["code_changed_since_runs"] and report["grading_code_sha256"] == "edited"


def test_a_crash_while_saving_never_blocks_later_commands(tmp_path):
    path = tmp_path / "decisions.jsonl"
    review.append_lines(path, [{"text": "caf\u00e9"}])
    good = path.read_bytes()
    path.write_bytes(good + '{"text": "caf\u00e9'.encode()[:-1])
    assert review.read_lines(path) == [{"text": "caf\u00e9"}]
    assert path.read_bytes() == good


def test_a_run_made_while_conditions_changed_is_not_saved(tmp_path):
    calls = []

    def unchanged():
        calls.append(1)
        if len(calls) == 2:
            raise final_run.Refused("changed")

    config = rehearsal.configuration("test-digest")
    with pytest.raises(final_run.Refused):
        final_run.run(
            pairs()[:1], scripted, config, tmp_path, unchanged=unchanged, say=lambda _: None
        )
    assert sum(r["type"] == "trial" for r in saved(tmp_path)) == 1


def test_a_fault_of_this_machine_is_not_saved_as_a_result(tmp_path, monkeypatch):
    real = rehearsal.run_trial

    def full_disk(*args, **kwargs):
        result, detail = real(*args, **kwargs)
        return result, detail | {"harness_error": "OperationalError"}

    monkeypatch.setattr(rehearsal, "run_trial", full_disk)
    config = rehearsal.configuration("test-digest")
    with pytest.raises(final_run.Refused, match="not saved"):
        final_run.run(pairs()[:1], scripted, config, tmp_path, say=lambda _: None)
    assert not [r for r in saved(tmp_path) if r["type"] == "trial"]


@pytest.mark.parametrize(("change", "message"), [
    ({"code_sha256": "other"}, "code changed"),
    ({"ollama": "other"}, "Ollama or the model"),
    ({"model_digest": "other"}, "Ollama or the model"),
    ({}, None),
])
def test_conditions_are_checked(change, message, tmp_path, monkeypatch):
    free = [final_run._FREE_BYTES * 2]
    monkeypatch.setattr(rehearsal, "_low_power", lambda: "off")
    monkeypatch.setattr(final_run.local_model, "server_version", lambda: "unrecorded")
    monkeypatch.setattr(final_run.local_model, "model_digest", lambda: "test-digest")
    monkeypatch.setattr(
        final_run.shutil, "disk_usage", lambda _: type("Disk", (), {"free": free[0]})
    )
    config = rehearsal.configuration("test-digest") | change
    if message:
        with pytest.raises(final_run.Refused, match=message):
            final_run.check_ready(config, tmp_path)
        return
    final_run.check_ready(config, tmp_path)
    free[0] = 0
    final_run.check_unchanged(config)  # A finished run is kept.
    with pytest.raises(final_run.Refused, match="disk"):
        final_run.check_ready(config, tmp_path)
    monkeypatch.setattr(rehearsal, "_low_power", lambda: "on")
    with pytest.raises(final_run.Refused, match="Low Power"):
        final_run.check_unchanged(config)


def test_only_one_command_may_use_the_folder(tmp_path):
    private = final_run._private(tmp_path / "results")
    with final_run._locked(private):
        with pytest.raises(final_run.Refused, match="already"):
            with final_run._locked(private):
                pass


@pytest.mark.parametrize("flags", [{"no_fact": True}, {"no_fact": False}])
def test_a_reworded_clarifying_question_counts(flags):
    case, key = pairs()[list(CATEGORIES).index("insufficient")]
    text = "Which one do you mean?"
    reply = json.dumps([{
        "claim": 1, "covers": [1], "extra_sources": [], "unsupported": False, **flags,
    }])
    decisions = review.parse(reply, key, [claim_key(text, [])])
    result = score(case, key, trial_for(case, key, [Claim(text=text, citations=[])]), decisions)
    assert result.passed, result.failures
    assert result.material_claims == 0


def test_a_missing_citation_scores_the_same_in_any_wording():
    case, key = calculation_pair()
    value = f"{key.calculation.value:g}"
    exact = score(case, key, trial_for(case, key, [Claim(text=key.points[0].text, citations=[])]))
    reworded = reviewed(case, key, f"It is {value} cm.", [], covers=frozenset({0}))
    assert exact.failures == ("citation",) and reworded.failures == ("citation",)
    assert exact.correct_numbers == reworded.correct_numbers == 1
