"""The v2 case format, using obviously synthetic placeholders only."""

import json
from pathlib import Path

import pytest

from benchmarks import final_set
from benchmarks.development import load_development
from benchmarks.final_set import FinalInput, as_pair, canonical, check_parts
from benchmarks.reference import reference_trial
from benchmarks.rubric import CATEGORIES, load_rubric, validate_rubric
from benchmarks.scoring import score

MARKER = "private-marker"


def source(sid, kind):
    label = f"x{sid}"  # A source ID may not appear in the fields the agent reads.
    locator = f"https://placeholder.example/{label}" if kind == "web" else f"{label}#notes"
    return {
        "source_id": sid, "kind": kind, "title": f"{MARKER} title {label}", "locator": locator,
        "text": f"{MARKER} placeholder passage {label}.",
        "published_on": "2020-01-01", "captured_on": "2020-01-02",
    }


def point(sid, tag):
    return {
        "text": f"{MARKER} claim {tag}",
        "aliases": [f"{MARKER} alias {tag}", f"{MARKER} other wording {tag}"],
        "sources": [sid] if sid else [],
    }


def case(category, n=4, *, event="transient_failure"):
    """Build placeholder case n (1 to 10) of a category, with distinct wording."""
    number = CATEGORIES.index(category) * 10 + n
    tag = f"zz{number}"
    web, local = f"w{tag}", f"l{tag}"
    sources = [source(local, "local"), source(web, "web")]
    points = [point(web, tag)]
    outcome, calculation, interruption = "answer", None, None
    if category == "retrieval":
        points = [point(local, tag)]
    elif category == "synthesis":
        points = [point(local, f"{tag}a"), point(web, f"{tag}b")]
    elif category == "calculation":
        sources[1]["text"] = f"{MARKER} placeholder passage x{web} states {number} m."
        # The brief asks for calculation points to state the result in digits.
        points[0]["text"] += f" is {number * 100} cm"
        calculation = {
            "arguments": {"input": {"value": number, "unit": "m"}, "target": "cm"},
            "value": number * 100, "unit": "cm", "absolute_tolerance": 0.01,
        }
    elif category == "insufficient" and n % 2:
        outcome, points = "clarify", [point(None, tag)]
    elif category == "insufficient":
        outcome, points = "abstain", [point(local, tag)]
    elif category == "recovery":
        # The local source is cited first to exercise web-only timeouts.
        points = [point(local, f"{tag}a"), point(web, f"{tag}b")]
        interruption = {
            "event": event, "tool_attempt": 1 if event == "transient_failure" else 2,
        }
    return {
        "case_id": f"final-{number:03d}", "category": category,
        "source_family": f"{MARKER}-family-{tag}", "template": f"{MARKER}-template-{tag}",
        "question": f"{MARKER} {tag}?", "as_of": "2020-01-03", "sources": sources,
        "outcome": outcome, "points": points, "calculation": calculation,
        "interruption": interruption,
    }


def full_set():
    events = ("transient_failure", "after_result_save", "after_checkpoint")
    return [
        case(category, n, event=events[n % 3])
        for category in CATEGORIES for n in range(1, 11)
    ]


def part(rows):
    return json.dumps(rows).encode()


def whole(rows):
    return part({"version": "v2", "split": "final", "cases": rows})


def problems_for(rows):
    report = check_parts([part(rows)])
    assert MARKER not in " ".join(report.problems + report.missing)
    return report.problems


def test_full_set_passes_in_either_part_format():
    rows = full_set()
    report = check_parts([whole(rows[:25]), part(rows[25:])])
    assert report.complete, report.problems
    assert report.counts == dict.fromkeys(CATEGORIES, 10)
    again = check_parts([part(rows[::-1])])
    assert canonical(again.cases) == canonical(report.cases)
    assert check_parts([canonical(report.cases)]).complete


def test_incomplete_set_reports_shortfalls_without_problems():
    report = check_parts([part(full_set()[:8])])
    assert not report.problems and not report.complete
    assert "freshness: 2 more needed." in report.missing
    assert len(report.missing) == 6


@pytest.mark.parametrize(("category", "event"), [
    *((category, "transient_failure") for category in CATEGORIES),
    ("recovery", "after_result_save"), ("recovery", "after_checkpoint"),
])
def test_every_category_is_gradeable_by_the_development_scorer(category, event):
    report = check_parts([part([case(category, 7, event=event)])])
    assert not report.problems
    agent_input, key = as_pair(report.cases[0])
    assert type(agent_input) is FinalInput and agent_input.split == "final"
    assert not {"points", "outcome", "calculation"} & set(agent_input.model_dump())
    result = score(agent_input, key, reference_trial(agent_input, key))
    assert result.passed, result.failures
    assert result.category == category
    assert result.recovered is (True if category == "recovery" else None)


def test_final_timeout_may_follow_another_tool():
    agent_input, key = as_pair(check_parts([part([case("recovery")])]).cases[0])
    trial = reference_trial(agent_input, key)
    timeout, retry, local = trial.attempts
    assert local.action["tool"] == "vector_search"
    local.step, timeout.step, retry.step = 2, 4, 5
    trial.attempts = [local, timeout, retry]
    assert score(agent_input, key, trial).passed

    # A fault on a later web search is still a missed injection.
    early = timeout.model_copy(update={"outcome": "succeeded", "step": 2}, deep=True)
    early.action["arguments"]["query"] = "another query"
    early.sources = list(retry.sources)
    local.step, timeout.step, retry.step, trial.steps = 4, 6, 7, 8
    trial.attempts = [early, local, timeout, retry]
    assert "recovery" in score(agent_input, key, trial).failures


@pytest.mark.parametrize("kind", ["web", "local"])
def test_single_kind_cases_load(kind):
    category = "freshness" if kind == "web" else "retrieval"
    row = case(category)
    cited = row["points"][0]["sources"][0]
    row["sources"] = [source(cited, kind), source("other", kind)]
    assert not problems_for([row])


def test_final_and_development_ids_never_cross():
    agent_input, key = as_pair(check_parts([part([case("freshness", 1)])]).cases[0])
    validate_rubric(agent_input, key)
    for changed in (
        agent_input.model_copy(update={"split": "development"}),
        agent_input.model_copy(update={"case_id": "dev-001"}),
        agent_input.model_copy(update={"case_id": "final-061"}),
    ):
        with pytest.raises(ValueError):
            validate_rubric(changed, key.model_copy(update={"case_id": changed.case_id}))
    dev, dev_key = load_development("dev-001"), load_rubric("dev-001")
    with pytest.raises(ValueError):
        validate_rubric(dev.model_copy(update={"split": "final"}), dev_key)
    with pytest.raises(ValueError):
        validate_rubric(dev, dev_key.model_copy(update={"category": "recovery"}))


def second(row):
    return row["sources"][1]


def cite(row, index, **interruption):
    row["points"] = [point(row["sources"][index]["source_id"], "x")]
    if interruption:
        row["interruption"] = interruption


def stop(event, tool_attempt):
    return {"event": event, "tool_attempt": tool_attempt}


@pytest.mark.parametrize(("category", "mutate", "rule"), [
    ("freshness", lambda r: r.update(case_id="final-014"), "outside the range"),
    ("freshness", lambda r: r.update(question=f"{MARKER}\n?"), "question must be printable"),
    ("freshness", lambda r: r.update(question=MARKER * 50), "at most 500"),
    ("freshness", lambda r: second(r).update(source_id=f"{MARKER} !"), "identifier"),
    ("freshness", lambda r: second(r).update(source_id=r["sources"][0]["source_id"]),
     "Duplicate source ID"),
    ("freshness", lambda r: second(r).update(title=r["sources"][0]["title"].upper()),
     "title repeats"),
    ("freshness", lambda r: second(r).update(title=MARKER * 40), "at most 500"),
    ("freshness", lambda r: second(r).update(text=f"{MARKER}\n{MARKER}"), "single printable"),
    ("freshness", lambda r: second(r).update(locator=MARKER), "form https"),
    ("freshness", lambda r: second(r).update(locator=f"http://{MARKER}.example/a"), "form https"),
    ("freshness", lambda r: second(r).update(locator=f"https://{MARKER}.com/a"), "form https"),
    ("retrieval", lambda r: r["sources"][0].update(locator=f"D#{MARKER} x"), "form DOC#section"),
    ("retrieval", lambda r: r["sources"][0].update(locator="D#a#b"), "form DOC#section"),
    ("retrieval", lambda r: r["sources"][0].update(published_on=None), "requires published_on"),
    ("retrieval", lambda r: r["sources"].append(
        source("other", "local") | {"locator": r["sources"][0]["locator"]}), "locator repeats"),
    ("freshness", lambda r: r["sources"].pop(0), "2 to 5 sources"),
    ("freshness", lambda r: r["sources"].extend(
        source(f"s{n}", "web") for n in range(4)), "2 to 5 sources"),
    ("freshness", lambda r: r.update(
        points=[point(second(r)["source_id"], f"p{n}") for n in range(4)]), "1 to 3 points"),
    ("freshness", lambda r: r["points"][0].update(aliases=[f"{MARKER}\n."]),
     "point and alias"),
    ("freshness", lambda r: r.update(as_of="2019-01-01"), "source dates"),
    ("freshness", lambda r: second(r).update(published_on=None), "dated public"),
    ("retrieval", lambda r: cite(r, 1), "local passage"),
    ("synthesis", lambda r: r["points"].pop(), "multiple sources"),
    ("synthesis", lambda r: r["points"][1].update(aliases=[r["points"][0]["text"].upper()]),
     "Ambiguous"),
    ("freshness", lambda r: r["points"][0].update(sources=[MARKER]), "source reference"),
    ("freshness", lambda r: r["points"][0].update(sources=[]), "requires evidence"),
    ("freshness", lambda r: r.update(outcome="abstain"), "disposition"),
    ("freshness", lambda r: r.update(calculation=case("calculation")["calculation"]),
     "Only calculation cases"),
    ("freshness", lambda r: r.update(interruption=stop("after_checkpoint", 1)),
     "Only recovery cases"),
    ("calculation", lambda r: r.update(calculation=None), "calculation target"),
    ("calculation", lambda r: r["calculation"].update(value=1), "tolerance"),
    ("calculation", lambda r: r["calculation"].update(unit="kg"), "reference calculation"),
    ("recovery", lambda r: r.update(interruption=None), "interruption"),
    ("recovery", lambda r: r["interruption"].update(tool_attempt=2), "tool_attempt 1"),
    ("recovery", lambda r: cite(r, 0), "web source cited"),
    ("recovery", lambda r: r.update(interruption=stop("after_checkpoint", 3)), "1 or 2"),
    ("recovery", lambda r: cite(r, 1, **stop("after_checkpoint", 2)), "cited local source"),
    ("recovery", lambda r: cite(r, 0, **stop("after_result_save", 2)), "cited local source"),
])
def test_rule_violations_name_the_case_and_never_echo_it(category, mutate, rule):
    row = case(category)
    mutate(row)
    found = problems_for([row])
    assert any(rule in problem for problem in found), found
    assert all(problem.startswith(f"case {row['case_id']}: ") for problem in found), found


def test_a_single_call_stop_needs_only_one_cited_source():
    row = case("recovery")
    cite(row, 0, **stop("after_checkpoint", 1))
    assert not problems_for([row])


@pytest.mark.parametrize(("mutate", "location"), [
    (lambda r: r.pop("calculation"), "calculation: missing"),
    (lambda r: r.pop("interruption"), "interruption: missing"),
    (lambda r: r.update({MARKER: 1}), "<unknown field>: extra_forbidden"),
    (lambda r: r.update(category=MARKER), "category: literal_error"),
    (lambda r: r.update(points=[]), "points: too_short"),
    (lambda r: r["points"][0].update(sources=MARKER), "points.0.sources: list_type"),
    (lambda r: r["sources"][0].pop("published_on"), "sources.0.published_on: missing"),
    (lambda r: r.update(as_of=MARKER), "as_of: date"),
])
def test_schema_problems_give_location_and_type_only(mutate, location):
    row = case("freshness")
    mutate(row)
    found = problems_for([row])
    assert any(p.startswith(f"case final-004: {location}") for p in found), found


@pytest.mark.parametrize("case_id", [MARKER, "final-000", "final-061", "dev-001", None])
def test_unknown_case_id_is_located_by_position(case_id):
    found = problems_for([case("freshness") | {"case_id": case_id}])
    assert found and all(p.startswith("file 1, entry 1: case_id") for p in found)
    assert not case_id or all(case_id not in p for p in found)


@pytest.mark.parametrize("raw", [
    b'{"version":"v2","version":"private-marker"}',
    b'[{"private-marker":1,"private-marker":2}]',
    b'[private-marker', b'\xff private-marker', b'"private-marker"',
    b'{"version":"v1","split":"final","cases":[]}',
    b'[' * 100_000,
])
def test_unreadable_files_are_reported_without_content(raw):
    report = check_parts([raw])
    assert report.problems[0].startswith("file 1: ")
    assert MARKER not in " ".join(report.problems)


def test_set_wide_uniqueness_and_category_limit():
    rows = full_set()
    rows[1]["case_id"] = rows[0]["case_id"]
    rows[3]["question"] = rows[2]["question"].upper()
    rows[5]["source_family"] = rows[4]["source_family"]
    rows[7]["template"] = rows[6]["template"].upper()
    rows[9]["sources"][0]["source_id"] = rows[8]["sources"][0]["source_id"]
    found = problems_for(rows)
    for expected in (
        "case final-001: the case_id appears more than once.",
        "case final-004: the question repeats case final-003.",
        "case final-006: the source_family repeats case final-005.",
        "case final-008: the template repeats case final-007.",
        "case final-010: Source 1: source_id repeats case final-009.",
    ):
        assert expected in found
    extra = full_set()
    extra[10]["category"] = "freshness"
    found = problems_for(extra)
    assert "freshness: 11 cases, exactly 10 are required." in found


def test_complete_set_requires_a_mix_of_outcomes_and_interruptions():
    rows = full_set()
    for row in rows:
        if row["category"] == "insufficient":
            row.update(outcome="abstain", points=[point(row["sources"][0]["source_id"], "x")])
        if row["category"] == "recovery":
            row["interruption"] = stop("after_checkpoint", 1)
    assert problems_for(rows) == [
        "insufficient: at least 3 clarify cases are required.",
        "recovery: at least 3 after_result_save cases are required.",
        "recovery: at least 3 transient_failure cases are required.",
    ]
    # An incomplete set is not judged on its mix.
    assert not problems_for(rows[:-1])


def test_the_curator_brief_example_passes():
    brief = (Path(final_set.__file__).parent / "curator-v2.md").read_text(encoding="utf-8")
    example = brief.split("## 10. One complete example")[1].split("```json")[1].split("```")[0]
    report = check_parts([f"[{example}]".encode()])
    assert not report.problems, report.problems
    agent_input, key = as_pair(report.cases[0])
    assert score(agent_input, key, reference_trial(agent_input, key)).passed


@pytest.mark.parametrize(("field", "rule"), [
    ("question", "question reuses"), ("near_question", "question is a near duplicate"),
    ("text", "text reuses"), ("near_text", "nearly duplicates"), ("demo", "text reuses"),
    ("source_family", "source_family reuses"), ("template", "template reuses"),
])
def test_development_and_demo_material_cannot_return(field, rule):
    dev, key = load_development("dev-001"), load_rubric("dev-001")
    row = case("freshness")
    passage = dev.sources[0].text
    if field == "question":
        row["question"] = f"  {dev.question.upper()} "
    elif field == "near_question":
        row["question"] = f"{dev.question} zzz"
    elif field == "text":
        second(row)["text"] = passage.upper()
    elif field == "near_text":
        second(row)["text"] = f"{passage} zzz"
    elif field == "demo":
        documents = json.loads((final_set._DEMO / "sample_documents.json").read_bytes())
        second(row)["text"] = documents[0]["sections"][0]["text"]
    else:
        row[field] = getattr(key, field).upper()
    report = check_parts([part([row])])
    assert any(rule in problem for problem in report.problems), report.problems
    for text in (dev.question, passage, getattr(key, "template")):
        assert text not in " ".join(report.problems)


def test_unexpected_checker_errors_hide_content(monkeypatch):
    def explode(*_):
        raise RuntimeError(MARKER)

    monkeypatch.setattr(final_set, "_case_problems", explode)
    assert problems_for([case("freshness", 1)]) == [
        "case final-001: could not be checked (RuntimeError)."
    ]


@pytest.mark.parametrize(("category", "mutate", "rule"), [
    ("freshness", lambda row: row["points"][0].update(aliases=[f"{MARKER} only"]),
     "2 to 4 aliases"),
    ("insufficient", lambda row: row["points"][0].update(sources=[row["sources"][0]["source_id"]]),
     "one point with no sources"),
    ("calculation", lambda row: row["calculation"].update(absolute_tolerance=0),
     "greater than zero"),
    ("calculation", lambda row: row["sources"][1].update(text=f"{MARKER} has no figure."),
     "operand must appear"),
])
def test_answer_rules_from_the_brief_are_enforced(category, mutate, rule):
    row = case(category, 7)
    mutate(row)
    assert any(rule in problem for problem in problems_for([row]))


def test_the_demo_question_cannot_return():
    row = case("freshness")
    row["question"] = final_set._DEMO_QUESTION
    assert any("development material" in problem for problem in problems_for([row]))


@pytest.mark.parametrize("field", ["title", "text"])
def test_a_source_id_cannot_appear_where_the_agent_reads(field):
    row = case("freshness")
    row["sources"][0][field] += f" {row['sources'][0]['source_id']}"
    assert any("source_id must not appear" in problem for problem in problems_for([row]))
