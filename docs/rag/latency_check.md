# RAG-05: retrieval demonstration and first latency check

Weeks 8–9 checkpoint (Milestone 2, Sections 3.4–3.9 and 6): a reproducible run of the real retrieval path and
a first timing of each stage. This is a measurement, not RAG tuning: no thresholds are chosen, and the complete
`retrieve_similar_cases` contract (top-15 evidence, neighbor verdict distribution, disagreement, confidence and
retry) is later RAG work.

## What runs

For each query:

1. **Query embedding** (RAG-01): `Embedder.embed_queries`, lowercased, capped at 1,024 tokens, with the
   Section 3.4 instruction prefix.
2. **Dense search** (RAG-03): `retrieve_dense` asks the verified RAG-02 Chroma collection for the top 30
   (`dense_top_k`) by cosine distance and loads each case from the case store.
3. **Reranking** (new, `rag/reranker.py`): Qwen3-Reranker-0.6B scores all 30 (query, post) pairs with the
   Section 3.5 instruction. The post side is `title + "\n" + text`, the same text RAG-01 embeds. The score is
   `sigmoid(logit_yes - logit_no)`, a relevance probability in [0, 1]. Candidates are ordered by score; ties keep
   the dense order. The printed example shows the first 15 (`rerank_top_k`).

| Setting | Value (`rag` in `configs/default.yaml`) |
| --- | --- |
| Embedding model | `Qwen/Qwen3-Embedding-0.6B` @ `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, 1,024 dimensions, fp16 on GPU |
| Reranker | `Qwen/Qwen3-Reranker-0.6B` @ `e61197ed45024b0ed8a2d74b80b4d909f1255473` (same commit as the RAG-04 verifier experiment), fp16 on GPU |
| Reranker instruction | `Given a description of an interpersonal conflict, judge whether the candidate describes a similar conflict` |
| Reranker max length / batch size | 2,048 tokens / 8 pairs. Posts in this dataset are at most about 724 tokens (RAG-01), so pairs are not truncated |
| Dense candidates reranked | 30 per query |

**Query input.** `neutralize_narrative` does not exist yet, so the query is a development post itself:
`title + "\n" + text`, already cleaned and lowercased by DATA-05. Development posts are never in the index
(RAG-02 excludes them), so a query cannot retrieve itself. A neutralized narrative will be shorter, so these
timings are an upper bound for query embedding and reranking.

**Sample.** Development partition only, sampled with the project seed (42) from sorted post IDs. The first 3
sampled queries are a warm-up (run end to end, not measured); the next 50 are measured. The script checks that no
sampled ID is in the Golden candidate pool. Nothing is tuned on the results.

**Timing.** `time.perf_counter` around each stage. Both models return their outputs on the CPU, so GPU work is
finished when the timer stops. `dense_search` is the retrieval time without the embedding call: the Chroma query,
result checks and 30 case-store lookups. `total` is the whole call, from the query string to the reranked list.

## Checked before timing

The script stops before any timing if one of these fails:

- `open_index` verifies the DATA-05 export (strict), the split manifest, the case store, every stored vector and
  the build ID against the current configuration.
- The index embedding manifest (model, revision, 1,024 dimensions, query/document format) must equal the query
  embedder's manifest, and both the manifest and the Chroma collection must use cosine distance.
- The report records the build ID, indexed cases per verdict, embedding model and revision, dimensions, dataset
  and revision, split manifest ID and strategy, metric, and the index purpose.

## RAG-04 readiness

PR #36 added semantic near-duplicate detection, but the full-corpus semantic scan is **not finalized**: cosine
0.95 missed 6 of 49 reviewed duplicates and the threshold still needs independent validation
(`docs/data/semantic_deduplication.md`). `data-combined-v2` was prepared without the semantic scan
(`semantic_near_duplicate_scan: not_run`), so the index used here is a **preliminary development index**,
not final and not evaluation-safe. The report states this in `readiness`; the script never marks an index
evaluation-safe. The timings do not depend on this, but retrieval results may still contain near-duplicates.

## How to run

Colab (T4): open `notebooks/rag_latency_check.ipynb` and run all cells. It prepares `data-combined-v2` and builds
the index if missing (about 20 minutes for 20,000 posts on a T4), then runs the check.

Local, with a GPU and the export already in `artifacts/data-combined-v2`:

```sh
uv sync --group index --group rag
uv run python scripts/build_index.py --prepared-dir artifacts/data-combined-v2
uv run python scripts/rag_latency_check.py \
  --prepared-dir artifacts/data-combined-v2 \
  --output-dir artifacts/rag-05/latency-t4 \
  --sample-size 50 --warmup 3 --examples 3
```

Use the same `--seed` / `--max-per-top-verdict` as the index build if you changed them. `--device cpu` works but
is not the measured setting.

Outputs (Git-ignored, IDs and scores only, no story text):

- `latency_report.json`: environment and hardware, model settings, verified index settings, readiness, warm-up
  policy, sample size, load times, median/p95/min/max per stage, failures, GPU memory.
- `per_query.jsonl`: for every measured query, the timings, the 30 dense results (post ID, cosine distance,
  top verdict, consensus label) and the reranked order (post ID, score, dense rank). Failed queries keep the
  error type and message.

## Results

_Not run yet. Fill in from `latency_report.json` after the Colab run; do not estimate values._

| Measurement | Result |
| --- | --- |
| Hardware / runtime | |
| Index | build ID, indexed cases, `semantic_near_duplicate_scan` |
| Model load (embedding / reranker) / index open and verify | |
| GPU memory after loading both models / peak during queries | |
| Sample / warm-up / failures | 50 development queries / 3 / |

| Stage | Median (s) | p95 (s) |
| --- | --- | --- |
| Query embedding | | |
| Dense search (Chroma + case store) | | |
| Reranking (30 pairs) | | |
| Total retrieval + rerank | | |

### Example

One development query (post ID only), top 5 after reranking:

| Rank | Post ID | Reranker score | Dense rank | Cosine distance | Top verdict |
| --- | --- | --- | --- | --- | --- |
| | | | | | |

**Observations:** _to fill after the run (for example, how much reranking changes the dense order, and how the
total compares with the "few seconds" budget of Section 3.8)._

## Tests

```sh
uv run pytest tests/unit/test_rag_reranker.py
uv run ruff check .
```

Stubs only (no model or GPU): reranker ordering, ties, `top_k`, pair format and score validation; per-stage
timing with a fake clock; median/p95; seeded query sampling; index setting checks; readiness.

## Limitations

- First latency check only: one GPU type, one sample size, no concurrency.
- Queries are development posts, not neutralized narratives; real queries will be shorter.
- Retrieval relevance is not evaluated here (Section 3.9 development annotation is Week 10).
- The ~30-second end-to-end goal is a target to evaluate; this check covers retrieval and reranking only.
- The index is preliminary until the RAG-04 semantic scan is validated and completed.
