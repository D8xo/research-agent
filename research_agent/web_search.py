"""Search captured pages offline. URLs and passages are data only."""

from datetime import date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    HttpUrl,
    TypeAdapter,
    model_validator,
)
from sklearn.metrics.pairwise import cosine_similarity

from ._samples import Text, Title, parse_sample, read_sample
from .contracts import Identifier, InvalidToolCall, SearchArgs, WebSearch, validate_tool_action
from .limits import WEB_TIMEOUT_SECONDS
from .state import Evidence
from .vector_search import fit_tfidf

_SAMPLE = Path(__file__).with_name("sample_web_search.json")


class MissingRecording(LookupError):
    """No captured response exists for this query, even an empty one."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class _Source(_Record):
    source_id: Identifier
    # Retain the original URL, excluding credentials and ambiguous separators.
    url: str = Field(pattern=r"^https?://[^/?#@\s\\]+(?:[/?#][^\s\\]*)?$")
    title: Title
    text: Text
    published_at: date | None
    retrieved_at: str = Field(
        pattern=r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$"
    )

    @model_validator(mode="after")
    def check_metadata(self) -> Self:
        host = HttpUrl(self.url).host
        if not self.url.isprintable() or not host or host.startswith(".") or ".." in host:
            raise ValueError("Invalid source URL.")
        captured = datetime.fromisoformat(self.retrieved_at)
        if self.published_at is not None and self.published_at > captured.date():
            raise ValueError("Publication date is after capture.")
        return self

    def evidence(self) -> Evidence:
        return Evidence(
            evidence_id=f"web:{self.source_id}",
            source=self.url,
            title=self.title,
            section=None,
            text=self.text,
            published_at=self.published_at.isoformat() if self.published_at else None,
            retrieved_at=self.retrieved_at,
        )


class _Response(_Record):
    query: str
    elapsed_seconds: FiniteFloat = Field(ge=0)
    source_ids: tuple[Identifier, ...] = Field(max_length=5)


class _Recordings(_Record):
    sources: tuple[_Source, ...] = Field(max_length=4096)
    responses: tuple[_Response, ...] = Field(min_length=1, max_length=4096)


_RECORDINGS = TypeAdapter(_Recordings)
_PAGES = TypeAdapter(Annotated[tuple[_Source, ...], Field(max_length=4096)])


class RecordedWebSearch:
    """A read-only set of captured responses selected by the application."""

    def __init__(self, data: bytes):
        try:
            records = parse_sample(data, _RECORDINGS)
            sources = {source.source_id: source for source in records.sources}
            if len(sources) != len(records.sources):
                raise ValueError("Duplicate web source ID.")

            responses = {}
            for response in records.responses:
                query = SearchArgs(query=response.query).query
                if query in responses:
                    raise ValueError("Duplicate recorded query.")
                ids = set(response.source_ids)
                if len(ids) != len(response.source_ids) or not ids.issubset(sources):
                    raise ValueError("Duplicate or unknown web source ID.")
                responses[query] = response
        except (ValueError, RecursionError):
            raise ValueError("Invalid web search recordings.") from None

        self._sources = MappingProxyType(sources)
        self._responses = MappingProxyType(responses)

    def supports(self, args: SearchArgs, passage: Evidence) -> bool:
        """Check a citation against the captured result window without replaying the search."""
        response = self._responses.get(args.query)
        if response is None:
            return False
        return any(
            self._sources[source_id].evidence() == passage
            for source_id in response.source_ids[:args.limit]
        )

    def matches_response(self, args: SearchArgs, rows: list[Evidence]) -> bool:
        """Require the entire requested window, including potentially conflicting records."""
        response = self._responses.get(args.query)
        if response is None:
            return False
        return rows == [
            self._sources[source_id].evidence()
            for source_id in response.source_ids[:args.limit]
        ]

    def _search(self, args: SearchArgs, timeout_seconds: float) -> list[Evidence]:
        response = self._responses.get(args.query)
        if response is None:
            raise MissingRecording("No recorded response for this query.")
        # Match run_step's deadline boundary without sleeping or changing the clock.
        if response.elapsed_seconds >= timeout_seconds:
            raise TimeoutError("Recorded web search timed out.")
        return [
            self._sources[source_id].evidence()
            for source_id in response.source_ids[:args.limit]
        ]


class RankedWebSearch:
    """Answer any valid query from fixed captured pages, most relevant first.

    Every page is a result for every query, up to the limit. Pages that share no
    words with the query follow the matching ones. Ties go by source ID.
    """

    def __init__(self, data: bytes):
        try:
            records = parse_sample(data, _PAGES)
            sources = {source.source_id: source for source in records}
            if len(sources) != len(records):
                raise ValueError("Duplicate web source ID.")
        except (ValueError, RecursionError):
            raise ValueError("Invalid web sources.") from None

        # The order the caller supplied must not influence the ranking.
        self._sources = tuple(sources[key] for key in sorted(sources))
        self._vectorizer, self._matrix = fit_tfidf(
            [f"{source.title} {source.text}" for source in self._sources]
        )

    def _window(self, args: SearchArgs) -> list[Evidence]:
        order = range(len(self._sources))
        if self._matrix is not None:
            query = self._vectorizer.transform([args.query])
            scores = cosine_similarity(query, self._matrix)[0]
            # The sort is stable. Rounding keeps equal matches tied despite float noise.
            order = sorted(order, key=lambda row: -round(float(scores[row]), 12))
        return [self._sources[row].evidence() for row in order[:args.limit]]

    def supports(self, args: SearchArgs, passage: Evidence) -> bool:
        """Check a citation against the result window for its query."""
        return passage in self._window(args)

    def matches_response(self, args: SearchArgs, rows: list[Evidence]) -> bool:
        """Require the entire requested window, in ranked order."""
        return rows == self._window(args)

    def _search(self, args: SearchArgs, timeout_seconds: float) -> list[Evidence]:
        # Local ranking takes no simulated time. The harness injects timeouts.
        return self._window(args)


def load_sample_web_search() -> RecordedWebSearch:
    """Load the bundled fictional recordings once, before running a search."""
    return RecordedWebSearch(read_sample(_SAMPLE))


def web_search(
    action: object,
    *,
    provider: RecordedWebSearch | RankedWebSearch,
    timeout_seconds: float = WEB_TIMEOUT_SECONDS,
) -> list[Evidence]:
    """Run a validated query under the caller's remaining search budget."""
    request = validate_tool_action(action)
    if not isinstance(request, WebSearch):
        raise InvalidToolCall("Expected a web_search request.")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not 0 < timeout_seconds <= WEB_TIMEOUT_SECONDS
    ):
        raise InvalidToolCall("Invalid web search timeout.")
    return provider._search(request.arguments, timeout_seconds)
