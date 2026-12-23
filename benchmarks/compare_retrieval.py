"""Run only the fixed development retrieval comparison, with no online fallback."""

import argparse
import hashlib
import json
from time import perf_counter

from research_agent.documents import DocumentRegistry

from . import embedding_setup
from .minilm import MiniLM
from .retrieval_cases import Trial, load_trials
from .retrieval_metrics import Sample, compare
from .retrievers import Lexical, Semantic


def _measure(registry: DocumentRegistry, question: str, encoder: MiniLM | None) -> Sample:
    if encoder is not None:
        encoder.peak_bytes = 0
    start = perf_counter()
    index = Lexical(registry) if encoder is None else Semantic(registry, encoder)
    build_ms = (perf_counter() - start) * 1000
    hits = index.search(question)
    if any(source not in registry.documents for source in hits):
        raise ValueError("Retrieved a passage outside the approved snapshot.")
    times = []
    for _ in range(3):
        start = perf_counter()
        result = index.search(question)
        times.append((perf_counter() - start) * 1000)
        if result != hits:
            raise ValueError("Unstable ranking. No change to the default retriever.")
    return Sample(
        hits, build_ms, tuple(times), index.index_bytes,
        0 if encoder is None else encoder.peak_bytes,
    )


def _fingerprint(trials: tuple[Trial, ...]) -> str:
    """Identify the exact ordered inputs and scoring labels without logging text."""
    values = [
        [t.case_id, t.question, sorted(t.required),
         [doc.model_dump(mode="json") for doc in t.registry.documents.values()]]
        for t in trials
    ]
    data = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def run() -> dict:
    trials = load_trials()
    if len(trials) != 12 or len({t.case_id for t in trials}) != 12:
        raise ValueError("Expected the 12 distinct reviewed local-evidence questions.")
    encoder = MiniLM()
    sizes = {
        path.name: path.stat().st_size
        for path in (embedding_setup.MODEL, embedding_setup.LICENSE, embedding_setup.EXE)
    }
    lexical, semantic = {}, {}
    for i, trial in enumerate(trials):
        arms = ((lexical, None), (semantic, encoder))
        for output, model in (arms if i % 2 == 0 else reversed(arms)):
            output[trial.case_id] = _measure(trial.registry, trial.question, model)

    report = compare(
        {t.case_id: t.required for t in trials}, lexical, semantic, extra_bytes=sum(sizes.values())
    )
    report["development_sha256"] = _fingerprint(trials)
    report["additional_files"] = sizes
    report["rankings"] = {
        t.case_id: {
            "passages": len(t.registry.documents),
            "tfidf": lexical[t.case_id].hits,
            "minilm": semantic[t.case_id].hits,
        }
        for t in trials
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        report = run()
    except FileNotFoundError:
        parser.exit(1, "Missing local assets. Run python -m benchmarks.embedding_setup first.\n")
    except (OSError, RuntimeError, ValueError):
        parser.exit(1, "Comparison failed. Check development inputs, rankings and pinned CPU assets.\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
