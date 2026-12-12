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
| Reranker input cap / max length / batch size | Query and post each capped like RAG-01 (first 700 + last 324 tokens) before scoring; max length 2,304 tokens, which fits two capped texts plus the instruction template, so CrossEncoder never cuts a pair; 8 pairs per batch |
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

The RAG-04 decision is now final (PR #63): cosine-only semantic deduplication at 0.95, a completed full-corpus
scan, and a leakage-guarded RAG-02 index of 11,925 posts built with the verified semantic selection audit. The
report's `readiness` field marks an index **evaluation-safe only** when its export has
`semantic_near_duplicate_scan: completed` and the index was built and opened with that audit
(`index_purpose: evaluation_guarded`). Any other index is reported as a preliminary development index.

The measured run below used the earlier preliminary index from `data-combined-v2`
(`semantic_near_duplicate_scan: not_run`, 11,934 posts), so its report says `evaluation_safe: false`. The timings
do not depend on this; for later RAG work, use the guarded index (command below).

Opening any real on-disk index needs the RAG-02 checksum fix (PR #64): merge it first, then rebase this branch.

## How to run

Colab (T4): open `notebooks/rag_latency_check.ipynb` and run all cells. It prepares `data-combined-v2` and builds
the index if missing (about 20 minutes for 20,000 posts on a T4), then runs the check.

Local, with a GPU and the export already in `artifacts/data-combined-v2`:

```sh
uv sync --group index --group rag
# --no-sync keeps the index and rag groups (plain `uv run` re-syncs to the default groups)
uv run --no-sync python scripts/build_index.py --prepared-dir artifacts/data-combined-v2
uv run --no-sync python scripts/rag_latency_check.py \
  --prepared-dir artifacts/data-combined-v2 \
  --output-dir artifacts/rag-05/latency-t4 \
  --sample-size 50 --warmup 3 --examples 3
```

With the leakage-guarded index, pass the semantic export and its audit (the same ones used to build it):

```sh
uv run --no-sync python scripts/rag_latency_check.py \
  --prepared-dir artifacts/data-semantic \
  --semantic-audit artifacts/golden-semantic/semantic_selection_audit.json \
  --output-dir artifacts/rag-05/latency-guarded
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

Run on 2026-12-10 with `notebooks/rag_latency_check.ipynb` (50 measured queries, 3 warm-up, seed 42).

| Measurement | Result |
| --- | --- |
| Hardware / runtime | Google Colab, NVIDIA Tesla T4 (14.9 GB), 2 CPUs; Python 3.13.18, torch 2.14.1+cu130, transformers 5.24.1, sentence-transformers 6.3.0, chromadb 1.5.9 |
| Index | Preliminary RAG-02 build `fa4e452d…`, 11,934 posts (NTA 5,000, YTA 5,000, NAH 1,120, ESH 814), split manifest `5506faef…` (`combined_stratified`), cosine; `semantic_near_duplicate_scan: not_run` |
| Model load (embedding / reranker) | 11.0 s / 13.6 s (one-time, at startup) |
| Index open and full verification | 21.4 s (one-time, at startup) |
| GPU memory after loading both models | 2.27 GB allocated (about 1.1 GB per model in fp16) |
| GPU memory peak during queries | 2.63 GB allocated / 3.41 GB reserved |
| Sample / warm-up / failures | 50 development queries / 3 / 0 |

| Stage | Median (s) | p95 (s) | Min (s) | Max (s) |
| --- | --- | --- | --- | --- |
| Query embedding | 0.059 | 0.079 | 0.044 | 0.082 |
| Dense search (Chroma + case store) | 0.011 | 0.014 | 0.010 | 0.017 |
| Reranking (30 pairs) | 3.758 | 5.058 | 2.161 | 5.421 |
| **Total retrieval + rerank** | **3.827** | **5.145** | 2.218 | 5.514 |

### Example

Development query `ebmzdu` (post ID only), top 5 after reranking:

| Rank | Post ID | Reranker score | Dense rank | Cosine distance | Top verdict | Consensus |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `ulrzx7` | 0.9904 | 29 | 0.3331 | ESH | DISPUTED |
| 2 | `whu2tv` | 0.9674 | 18 | 0.3233 | YTA | YTA |
| 3 | `s6bqba` | 0.9124 | 5 | 0.3062 | NTA | DISPUTED |
| 4 | `ywwa6l` | 0.9047 | 7 | 0.3100 | YTA | YTA |
| 5 | `km94bt` | 0.8872 | 12 | 0.3189 | NTA | DISPUTED |

The full dense and reranked lists for all 50 queries are in `per_query.jsonl` (Git-ignored).

**Observations:**

- Retrieval with reranking takes 3.8 s median and 5.1 s at p95, within the "few seconds" planned in Section 3.8.
  At p95 it uses about 17% of the ~30 s end-to-end target, which remains to be evaluated with the full agent.
- Reranking is about 98% of the time. Query embedding (59 ms) and Chroma search with case lookup (11 ms) are
  negligible at this index size. Queries here are full posts; shorter neutralized narratives should make
  reranking faster.
- Both models fit together in about 2.3 GB of GPU memory (peak 3.4 GB reserved), consistent with the ~1.2 GB
  per model in Section 3.8, leaving room for the generator and the classifier on a T4.
- Startup costs (about 25 s to load the models, 21 s to open and verify the index) are paid once per process,
  so the MCP server should load them once and keep them open.
- Reranking changes the dense order a lot: in the three printed examples, the reranker's first choice was dense
  rank 1, 1 and 29. Score levels also vary by query: one query's best score was 0.27, below the initial 0.5
  retry threshold, while another had 15 posts above 0.93. These are observations only; relevance and the
  threshold are evaluated on annotated development data in Week 10.
- A leakage-guarded RAG-02 index (11,925 posts) was published after this run; these timings use the
  preliminary build. Latency should be very similar, but the guarded index is the one to use from now on.

## Tests

```sh
uv run --group index pytest tests/unit/test_rag_reranker.py tests/unit/test_rag_latency_script.py
uv run ruff check .
```

Stubs only (no model or GPU): reranker ordering, ties, `top_k`, pair format, token cap and score validation;
config validation; model loading with fake `torch` / `sentence_transformers` (device and dtype choice); per-stage
timing with a fake clock, including an empty index; median/p95; seeded query sampling; index setting checks;
readiness; and the CLI checks (sample size, non-empty output folder, Golden overlap, `--semantic-audit`
forwarding, GPU memory only on CUDA).

## Limitations

- First latency check only: one GPU type, one sample size, no concurrency.
- Queries are development posts, not neutralized narratives; real queries will be shorter.
- Retrieval relevance is not evaluated here (Section 3.9 development annotation is Week 10).
- The ~30-second end-to-end goal is a target to evaluate; this check covers retrieval and reranking only.
- The measured index was the preliminary one; later measurements should use the leakage-guarded index.
