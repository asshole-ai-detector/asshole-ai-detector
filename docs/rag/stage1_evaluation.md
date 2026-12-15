# RAG-06: Runtime Retrieval Pipeline and Stage 1 Development Evaluation

Milestone 2 Sections 3.5 and 3.9: implements the full schema-validated `retrieve_similar_cases` runtime pipeline and the Stage 1 development-set evaluation workflow. All tuning happens strictly on the AITA development partition (never on the Golden Dataset).

## Runtime pipeline (`src/asshole_ai_detector/rag/retrieval.py`)

`RetrievalService` / `retrieve_similar_cases` executes:

1. **Query preparation & dense retrieval**: lowercased query capped at 1,024 tokens (700 head + 324 tail) with the query-only instruction prefix, dense top-$k$ cosine search (default 30) in ChromaDB, and case-store resolution.
2. **Cross-encoder reranking**: `Qwen/Qwen3-Reranker-0.6B` scores each `(query, title + "\n" + text)` pair into $[0, 1]$ and keeps the top `rerank_top_k` (default 15).
3. **Neighbor statistics & confidence**:
   - Relevance-weighted four-verdict `neighbor_verdict_distribution` (`NTA`, `YTA`, `ESH`, `NAH`), `disputed_share`, and normalized 4-class Shannon entropy (`retrieval_disagreement`).
   - `retrieval_confidence` is the mean reranker score of the **top-5 reranked neighbors** (not the displayed verdict-balanced subset).
4. **Verdict-balanced evidence selection**: up to 5 evidence cases, up to 3 comments per case (one per distinct verdict, truncated to $\le 60$ words, IDs `post_id#rank`).
5. **Single deterministic retry**: when no candidates are returned or `best_reranker_score < reranker_threshold` (initially `0.5`) on a non-empty index, `build_retry_query` builds a deterministic query from `relationship`, `trigger`, and `actions` (no LLM call) and retries at most once, keeping whichever attempt scores higher so retrying never degrades evidence quality.

Offline index ingestion remains strictly in `rag/index.py` and is never exposed at runtime.

## Evaluation-safe index enforcement

Both `scripts/run_rag_stage1_dev.py` and `scripts/score_rag_stage1_eval.py` enforce `require_evaluation_safe(readiness)`:

- `run_rag_stage1_dev.py` opens and verifies the RAG-02 index and checks `readiness["evaluation_safe"]` **before** loading the embedding/reranker models or running any retrieval.
- If the prepared export has not completed the RAG-04 semantic scan (`semantic_near_duplicate_scan != "completed"`) or the index was not built and opened with `--semantic-audit` (`index_purpose != "evaluation_guarded"`), both scripts fail fast with a `ValueError`.
- Sampled development story IDs are also verified to be excluded from the held-out Golden pool and absent from the ChromaDB index.

## Stage 1 dev run (automated diagnostics)

Run on the leakage-guarded RAG-02 index (`build_id=becba8ae…`, `11,925` indexed cases: `NTA 5,000`, `YTA 5,000`, `NAH 1,112`, `ESH 813`; RAG-04 semantic scan `completed`, audit `3c3c8ba4…`, `evaluation_safe=true`, `golden_data_used=false`, `seed=42`, `50` stratified dev stories: `10` per `NTA`/`YTA`/`ESH`/`NAH`/`DISPUTED`, `281.72 s`).

| Candidate config | Consensus verdict agreement (40 stories) | `retrieval_disagreement` ROC-AUC (disputed vs consensus mean) | `disputed_share` ROC-AUC | Preliminary `disagreement_threshold` (Youden's J) |
| --- | --- | --- | --- | --- |
| `dense20_rerank10_ev5` | `0.450` (18/40) | `0.6075` (`0.812` vs `0.761`) | `0.4487` | `0.90` |
| `dense30_rerank15_ev5` | `0.425` (17/40) | `0.5850` (`0.797` vs `0.759`) | `0.4612` | `0.90` |
| `dense50_rerank15_ev5` | `0.400` (16/40) | `0.6075` (`0.809` vs `0.776`) | `0.4012` | `0.90` |

### Two-annotator relevance results (pending)

The blinded packet (`338` deduplicated, shuffled `(query, candidate)` pairs across the three candidate configs) has been exported outside Git (`artifacts/stage1-dev/`). Independent two-annotator labeling (`relevant`, `partially_relevant`, `not_relevant`) is currently in progress.

Once both annotators lock their CSVs, score them with:

```sh
uv run python scripts/score_rag_stage1_eval.py \
  --run-dir artifacts/stage1-dev/stage1-dev \
  --annotator-a path/to/annotator_a.csv \
  --annotator-b path/to/annotator_b.csv
```

Before closing RAG-06 and freezing thresholds in `configs/default.yaml`, record the final `stage1_eval_report.json` results here:
- Percentage agreement and Cohen's $\kappa$ (3-class, strict, lenient)
- Strict and lenient Precision@5 per candidate config
- Selected retrieval configuration and frozen `rerank_retry_threshold` / `disagreement_threshold`

## Retry threshold evaluation: limitation and full-workflow validation

### Limitation of the single-pass threshold sweep

`recommend_rerank_retry_threshold()` sweeps candidate thresholds against **initial single-pass reranker scores** and human relevance labels, reporting pair-level separation (Youden's J / F1) and `query_retry_trigger_rate` (fraction of queries with `best_reranker_score < threshold`).

This sweep is a **preliminary diagnostic only**:
- It does **not** execute the deterministic retry pass (`build_retry_query(relationship, trigger, actions)`).
- It does **not** measure whether triggered retries actually improve `best_reranker_score`, `retrieval_confidence`, or evidence relevance, nor how often the retry is discarded by the non-degradation rule.
- Raw AITA development posts run prior to `neutralize_narrative` do not yet carry structured `relationship` / `trigger` / `actions` fields, so Stage 1 single-pass runs cannot directly observe retry behavior on raw posts.

### Validating the selected threshold against the full retry workflow

Before freezing `rerank_retry_threshold` in `configs/default.yaml`, validate the sweep-selected candidate threshold(s) (alongside the initial `0.5` baseline) end-to-end using `evaluate_retry_workflow()` in `src/asshole_ai_detector/rag/evaluation.py` on development stories with structured `relationship` / `trigger` / `actions` fields (e.g., produced by `neutralize_narrative` on the development partition):

- Runs the real `retrieve_similar_cases` pipeline both without retry (baseline) and with retry enabled at each candidate threshold.
- Reports IDs and aggregate metrics only (never raw story text):
  - `retry_triggered_count` / `retry_trigger_rate`
  - `retry_improved_count` / `retry_improved_rate_among_triggered`
  - `retry_kept_initial_count` and `degraded_count` (verifying zero degradation)
  - `evidence_changed_count`
  - `mean_best_score_delta_all` / `mean_best_score_delta_triggered`
  - `mean_confidence_delta_all` / `mean_confidence_delta_triggered`
