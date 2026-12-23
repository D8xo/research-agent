# Local retrieval comparison

## Decision rule set before running either ranking

Keep TF-IDF unless **all** of these conditions hold for the pinned MiniLM candidate.

- Improve mean recall at rank 1 by at least 10 percentage points and fully support at least two more questions at rank 1, net. One question alone can swing this small sample by about eight points.
- Lose no previously fully supported question at rank 3 and preserve or improve mean recall at rank 3. A better first result should still leave the agent enough evidence to inspect.
- Stay within 500 ms at the 95th percentile for one query and 5 seconds for the slowest index build. These are local interactive budgets for this small collection.
- Use at most 1 MiB of numeric index buffers, 512 MiB of peak additional encoder process working set and 100 MiB of extra installed files over the existing CPU runtime. Require no paid service.

Failures, missing measurements or unstable rankings do not justify switching. This is a development decision for one implementation. It cannot establish general superiority or estimate final benchmark performance.

## Paired protocol

Use only the 20 fixed development inputs and their reviewed keys. Pool all 20 local passages, including distractors. For each question include only passages captured on or before its as-of date. Rebuild both indexes from that same ordered snapshot. Each source is one section with its original title and text and the lowercased section name after the locator's #. Both arms encode the production search text (title, section name with underscores expanded, passage). Use the complete original question without rewriting. Never pass keys, aliases, labels, interruption schedules or relevance information to either retriever.

Count only questions where a rubric point requires a local source. This gives 12 questions, including two that need local evidence to justify abstaining. Each currently needs one local source. The other eight have no local target. The required set is the union of local source IDs cited by all points for the question. Use positive cosine scores, breaking ties by source ID then section ID. Return up to three hits. Score the first hit and the top three from this same list, without padding.

For each cutoff, average the fraction of required local sources retrieved per question. Count a question as supported only when **all** required local sources appear. Record paired improvements, ties and losses. Support here measures the availability of local evidence. Five questions also require web evidence. No answer generation, factual correctness, citation verification or agent configuration is being scored.

Compare the production TF-IDF index with Ollama all-minilm:22m on the pinned llama.cpp 6191 Windows CPU runtime. Use mean pooling, normalized vectors and four CPU threads for MiniLM. Encode each snapshot as a batch and each query alone. Use a fresh offline encoder process per call, including startup and loading in the timings. No result cache or persistent server. Exclude one-time setup, asset verification, data loading, labels and scoring from the timers.

Alternate which method runs first by question. Time one build, one untimed warm-up query and three timed queries per method per question. Require the same IDs in order on all four queries. Report median and nearest-rank p95 over the 36 timed queries per method and median and maximum over the 12 builds. Report maximum numeric vector buffer bytes per index, peak encoder child process working set and installed file bytes separately. Numeric buffers exclude Python objects and the vocabulary. Neither arm saves an index to disk. No final data or settings are selected from final results.

## Development result on 2026-12-23

**Keep TF-IDF.** MiniLM put the right passage first for one more question, an 8.3 percentage point gain. That fell short of both first-result thresholds. Both methods provided all required local evidence within three hits. MiniLM also exceeded the query latency limit.

| Measurement | TF-IDF | MiniLM |
|---|---:|---:|
| Mean recall at 1 | 83.3% | 91.7% |
| Questions fully supported at 1 | 10/12 | 11/12 |
| Mean recall at 3 | 100% | 100% |
| Questions fully supported at 3 | 12/12 | 12/12 |
| Median query | 2.97 ms | 755.34 ms |
| 95th percentile query | 8.18 ms | 2,754.46 ms |
| Median build | 5.88 ms | 1,455.83 ms |
| Slowest build | 32.78 ms | 4,599.45 ms |
| Largest numeric index | 14,432 bytes | 30,720 bytes |
| Peak separate encoder working set | No child process | 74,399,744 bytes |
| Extra installed files over the prepared CPU runtime | 0 bytes | 47,195,005 bytes |
| Saved index size | 0 bytes | 0 bytes |
| API charges | $0 | $0 |

The 12 pools contained 4 to 20 passages. MiniLM improved one first result, tied on 11 and lost none. All 12 tied at three hits. In `dev-005` MiniLM ranked the auditorium policy above the backstage policy for an object left among the seats. In `dev-004` both methods placed the correct storage instructions second. In the other ten cases both placed the required passage first. With one required local source per query, recall and the fraction fully supported are equal here.

The table uses the run in which both methods created evidence records before returning IDs. An earlier run timed only ID selection after ranking for MiniLM. Every ranked ID and the decision matched across runs. Timing varied substantially. Earlier query p95 was 6.26 ms for TF-IDF and 966.52 ms for MiniLM. These numbers include MiniLM process startup on this Windows machine. They do not indicate the cost of a continuously loaded model. The memory figures measure vector storage and the encoder child separately, excluding the common Python process. Power consumption and the cost of operating a resident service were not measured.

### Reproduce the comparison

Use the pinned Windows x64 environment from the [project setup](../README.md#set-up-on-windows). The first command prepares missing assets. Only setup can download files. The second command runs offline and prints the measurements, ranked IDs and decision as JSON.

```powershell
.\.venv\Scripts\python.exe -B -m benchmarks.embedding_setup
.\.venv\Scripts\python.exe -B -m benchmarks.compare_retrieval
```

TF-IDF uses the existing scikit-learn dependency. MiniLM uses 384-dimensional vectors. Setup downloads the pinned GGUF and license from the Ollama registry and extracts the embedding executable from the pinned llama.cpp archive. It reuses the project's local CPU runtime and needs neither Qwen weights nor an Ollama server. If starting without the CPU assets, allow an additional 112,563,253 bytes of cached conda-forge archives and 212,343,640 bytes of extracted runtime binaries, plus licenses and temporary space. Keep these files under `.venv\local-llm`. No credentials are required.

The input fingerprint covers the ordered questions, document snapshots and required local IDs. Compare it before interpreting a repeat. The expected SHA-256 is `a6e98c3ab9266c32905a5ec2a351392db7a1485382a7ee24ca4eb621e6f96ea4`. Asset hashes are pinned in [embedding_setup.py](embedding_setup.py) and [model_setup.py](../research_agent/model_setup.py). No sealed cases, keys or manifest are needed.
