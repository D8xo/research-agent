"""Matched offline inputs built only from in-memory synthetic records."""

from datetime import date

import pytest

from benchmarks.comparison_inputs import fingerprint, resources, settings
from benchmarks.development import DevelopmentInput, Snapshot
from benchmarks.rubric import Interruption
from research_agent import limits
from research_agent.documents import get_document
from research_agent.web_search import MissingRecording, web_search


def scenario(web_count=1):
    local = Snapshot(
        source_id="manual", kind="local", title="Instructions", locator="manual#DETAILS",
        text="Measure the crate.", published_on=None, captured_on=date(2026, 2, 8),
    )
    web = [
        Snapshot(
            source_id=f"web-{i}", kind="web", title=f"Notice {i}",
            locator=f"https://example.test/notice/{i}", text=f"Crate {i} is ready.",
            published_on=date(2026, 2, 7) if i else None, captured_on=date(2026, 2, 9),
        )
        for i in range(web_count)
    ]
    other = local.model_copy(update={
        "source_id": "label", "locator": "shelf", "text": "Use the top shelf.",
        "published_on": date(2026, 2, 5),
    })
    return DevelopmentInput(
        split="development", case_id="dev-900", question="Which crates are ready?",
        as_of=date(2026, 2, 10), sources=[local, *web, other],
    )


def search(provider, query, limit=5):
    return web_search({
        "kind": "tool", "tool": "web_search", "arguments": {"query": query, "limit": limit},
    }, provider=provider)


def test_resources_are_fresh_exact_and_local_to_the_case():
    case = scenario()
    first, web = resources(case)
    second, other = resources(case)
    assert first is not second and first.documents["manual"] is not second.documents["manual"]
    assert web is not other
    assert first.access == {"manual": {"details"}, "label": {"passage"}}
    assert first.documents["manual"].published_at == date(2026, 2, 8)
    assert first.documents["label"].published_at == date(2026, 2, 5)
    lookup = {
        "kind": "tool", "tool": "get_document",
        "arguments": {"document_id": "manual", "section_id": "details"},
    }
    assert get_document(lookup, registry=first)[0]["text"] == "Measure the crate."
    case.sources[0].text = "Changed after loading"
    case.sources[1].text = "New notice"
    assert get_document(lookup, registry=second)[0]["text"] == "Measure the crate."
    assert search(web, case.question)[0]["text"] == "Crate 0 is ready."
    assert search(other, case.question)[0]["text"] == "Crate 0 is ready."


def test_recorded_window_preserves_order_dates_and_query():
    case = scenario(6)
    case.sources[1:7] = reversed(case.sources[1:7])
    _, provider = resources(case)
    rows = search(provider, case.question)
    assert [row["evidence_id"] for row in rows] == [f"web:web-{i}" for i in (5, 4, 3, 2, 1)]
    assert rows[0]["published_at"] == "2026-02-07"
    assert rows[0]["retrieved_at"] == "2026-02-09T00:00:00Z"
    assert rows[0]["source"] == "https://example.test/notice/5"
    assert search(provider, case.question, limit=1) == rows[:1]
    with pytest.raises(MissingRecording):
        search(provider, case.question.lower())


def test_no_web_evidence_is_an_empty_response_without_a_demo_fallback():
    case = scenario(0)
    _, provider = resources(case)
    assert search(provider, case.question) == []
    with pytest.raises(MissingRecording):
        search(provider, "Birch Quay workshop electricity rates")


@pytest.mark.parametrize("change", ["future", "late", "duplicate", "missing", "split"])
def test_invalid_or_mutated_snapshot_sets_are_not_eligible(change):
    case = scenario()
    if change == "future":
        case.sources[1].captured_on = date(2026, 2, 11)
    elif change == "late":
        case.sources[0].published_on = date(2026, 2, 9)
    elif change == "duplicate":
        case.sources[1].source_id = case.sources[0].source_id
    elif change == "missing":
        case.sources = [case.sources[1]]
    else:
        case = case.model_copy(update={"split": "other"})
    with pytest.raises(ValueError):
        resources(case)
    with pytest.raises(ValueError):
        fingerprint(case, None)


def test_fingerprint_preserves_order_content_schedule_and_settings(monkeypatch):
    case = scenario(2)
    fault = Interruption(event="after_checkpoint", tool_attempt=1)
    baseline = fingerprint(case, fault)
    assert len(baseline) == 64
    restored = DevelopmentInput.model_validate_json(case.model_dump_json())
    assert baseline == fingerprint(restored, fault)
    assert baseline != fingerprint(case, None)
    assert baseline != fingerprint(case, fault.model_copy(update={"tool_attempt": 2}))
    assert baseline != fingerprint(case, fault.model_copy(update={"event": "after_result_save"}))
    changed = case.model_copy(deep=True)
    changed.sources.reverse()
    assert baseline != fingerprint(changed, fault)
    changed.sources.reverse()
    changed.sources[0].text = "Altered snapshot"
    assert baseline != fingerprint(changed, fault)
    assert baseline != fingerprint(case.model_copy(update={"as_of": date(2026, 2, 11)}), fault)
    assert baseline != fingerprint(case.model_copy(update={"question": "What else?"}), fault)
    settings()["tools"].clear()
    assert baseline == fingerprint(case, fault)
    monkeypatch.setattr(limits, "MAX_RETRIES", limits.MAX_RETRIES + 1)
    assert baseline != fingerprint(case, fault)


def test_metadata_uses_runtime_limits_and_a_fixed_offline_policy():
    policy = settings()
    assert policy["limits"] == {
        "steps": limits.MAX_STEPS, "tool_attempts": limits.MAX_TOOL_ATTEMPTS,
        "retries": limits.MAX_RETRIES, "no_progress": limits.MAX_NO_PROGRESS,
        "active_seconds": limits.MAX_ACTIVE_SECONDS,
        "web_timeout_seconds": limits.WEB_TIMEOUT_SECONDS,
    }
    assert set(policy["tools"]) == {"web_search", "vector_search", "get_document", "calculate"}
    assert policy["retrieval"] == "tfidf-cosine"
    assert policy["trials"] == 1 and policy["model"] == "deterministic-offline"
    assert policy["scoring"] == "development-v1"
