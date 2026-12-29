# RAG-06: Runtime Retrieval Pipeline and Stage 1 Development Evaluation

Milestone 2 Sections 3.5 and 3.9: implements the full schema-validated `retrieve_similar_cases` runtime pipeline and the Stage 1 development-set evaluation workflow. All tuning happens strictly on the AITA development partition (never on the Golden Dataset).

## Runtime pipeline (`src/asshole_ai_detector/rag/retrieval.py`)

`RetrievalService` / `retrieve_similar_cases` executes:

1. **Query preparation & dense retrieval**: lowercased query capped at 1,024 tokens (700 head + 324 tail) with the query-only instruction prefix, dense top-$k$ cosine search (initial `30`, dev-selected `20` in `configs/default.yaml`) in ChromaDB, and case-store resolution.
2. **Cross-encoder reranking**: `Qwen/Qwen3-Reranker-0.6B` scores each `(query, title + "\n" + text)` pair into $[0, 1]$ and keeps the top `rerank_top_k` (initial `15`, dev-selected `10` in `configs/default.yaml`).
3. **Neighbor statistics & confidence**:
   - Relevance-weighted four-verdict `neighbor_verdict_distribution` (`NTA`, `YTA`, `ESH`, `NAH`), `disputed_share`, and normalized 4-class Shannon entropy (`retrieval_disagreement`).
   - `retrieval_confidence` is the mean reranker score of the **top-5 reranked neighbors** (not the displayed verdict-balanced subset).
4. **Verdict-balanced evidence selection**: up to 5 evidence cases, up to 3 comments per case (one per distinct verdict, truncated to $\le 60$ words, IDs `post_id#rank`).
5. **Single deterministic retry**: when no candidates are returned or `best_reranker_score < reranker_threshold` (initially `0.5`) on a non-empty index, `build_retry_query` builds a deterministic query from `relationship`, `trigger`, and `actions` (no LLM call) and retries at most once, keeping whichever attempt scores higher (breaking ties in favor of the retry) so retrying never degrades evidence quality.

Omitted or partially specified `parameters` on both mapping requests and typed `RetrieveSimilarCasesInput` requests inherit configured defaults (`20/10/5`) from `RetrievalConfig` (`configs/default.yaml`) rather than falling back to the initial `30/15/5` schema defaults.

Offline index ingestion remains strictly in `rag/index.py` and is never exposed at runtime.

## Evaluation-safe index and scoring integrity enforcement

Both `scripts/run_rag_stage1_dev.py` and `scripts/score_rag_stage1_eval.py` enforce `require_evaluation_safe(readiness)`:

- `run_rag_stage1_dev.py` opens and verifies the RAG-02 index and checks `readiness["evaluation_safe"]` **before** loading the embedding/reranker models or running any retrieval.
- If the prepared export has not completed the RAG-04 semantic scan (`semantic_near_duplicate_scan != "completed"`) or the index was not built and opened with `--semantic-audit` (`index_purpose != "evaluation_guarded"`), both scripts fail fast with a `ValueError`.
- Sampled development story IDs are also verified to be excluded from the held-out Golden pool and absent from the ChromaDB index.
- `score_rag_stage1_eval.py` additionally enforces evaluation integrity before computing metrics:
  - Rejects `stage1_run_report.json` if `golden_data_used` is not `False`.
  - Rejects identical annotator inputs (same resolved path or identical normalized file contents).
  - Verifies `query_blind_id` and `candidate_blind_id` columns/fields (when present) against `blinded_key.json`.
  - Verifies `per_config_results.jsonl` is complete and consistent with `stage1_run_report.json` (`candidate_configs`, `sample_size`, `sample_label_counts`) and `blinded_key.json` (exact pooled pair set and `config_ranks`).

## Stage 1 dev run (automated diagnostics)

Run on the leakage-guarded RAG-02 index (`build_id=becba8ae…`, `11,925` indexed cases: `NTA 5,000`, `YTA 5,000`, `NAH 1,112`, `ESH 813`; RAG-04 semantic scan `completed`, audit `3c3c8ba4…`, `evaluation_safe=true`, `golden_data_used=false`, `seed=42`, `50` stratified dev stories: `10` per `NTA`/`YTA`/`ESH`/`NAH`/`DISPUTED`, `281.72 s`).

| Candidate config | Consensus verdict agreement (40 stories) | `retrieval_disagreement` ROC-AUC (disputed vs consensus mean) | `disputed_share` ROC-AUC | Preliminary `disagreement_threshold` (Youden's J) |
| --- | --- | --- | --- | --- |
| `dense20_rerank10_ev5` | `0.450` (18/40) | `0.6075` (`0.812` vs `0.761`) | `0.4487` | `0.90` |
| `dense30_rerank15_ev5` | `0.425` (17/40) | `0.5850` (`0.797` vs `0.759`) | `0.4612` | `0.90` |
| `dense50_rerank15_ev5` | `0.400` (16/40) | `0.6075` (`0.809` vs `0.776`) | `0.4012` | `0.90` |

### Two-annotator relevance results (completed)

Two annotators independently labeled all `338` deduplicated, shuffled `(query, candidate)` pairs in the blinded packet (`artifacts/stage1-dev/stage1-dev/blinded_worksheet.json`) as `relevant`, `partially_relevant`, or `not_relevant`, and scored the locked CSVs with `scripts/score_rag_stage1_eval.py` (full JSON saved outside Git at `artifacts/stage1-dev/stage1-dev/stage1_eval_report.json`, `golden_data_used=false`, `evaluation_safe=true`, `adjudicated_labels_provided=false`).

#### Inter-annotator agreement (`338` pairs)

| Granularity | Percentage agreement | Cohen's $\kappa$ |
| --- | --- | --- |
| **3-class** (`relevant` / `partially_relevant` / `not_relevant`) | `0.669` (`226 / 338`) | `0.4662` |
| **Strict binary** (`relevant` vs. other) | `0.882` (`298 / 338`) | `0.5253` |
| **Lenient binary** (`relevant` + `partially_relevant` vs. `not_relevant`) | `0.778` (`263 / 338`) | `0.5493` |

- **Label distributions:** Annotator A labeled `58` `relevant` (`17.2%`), `122` `partially_relevant` (`36.1%`), `158` `not_relevant` (`46.7%`); Annotator B labeled `40` `relevant` (`11.8%`), `169` `partially_relevant` (`50.0%`), `129` `not_relevant` (`38.2%`).
- **Disagreement pattern (`112 / 338`):** Almost all disagreements are single-step boundary shifts (`relevant` vs. `partially_relevant`: `37`; `partially_relevant` vs. `not_relevant`: `72`). Only `3 / 338` (`0.9%`) are opposite-end (`relevant` vs. `not_relevant`) disagreements (`0` where A=`relevant`, B=`not_relevant`; `3` where A=`not_relevant`, B=`relevant`).

#### Precision@5 and recommended thresholds by candidate config (`50` dev stories)

| Candidate config | Strict P@5 (A / B / Mean) | Lenient P@5 (A / B / Mean) | Verdict agreement (40 consensus) | `retrieval_disagreement` ROC-AUC | Sweep `rerank_retry_threshold` (Lenient / Strict) | Sweep `disagreement_threshold` |
| --- | --- | --- | --- | --- | --- | --- |
| **`dense20_rerank10_ev5`** *(selected)* | `0.200` / `0.128` / `0.164` | `0.584` / `0.692` / **`0.638`** | **`0.450`** (`18/40`) | **`0.6075`** (`J=0.250`, FPR `0.05`) | **`0.45`** (`J=0.264`, `18%` trigger) / `0.90` (`48%` trigger) | **`0.90`** |
| `dense30_rerank15_ev5` | `0.192` / `0.136` / `0.164` | `0.568` / `0.660` / `0.614` | `0.425` (`17/40`) | `0.5850` (`J=0.225`, FPR `0.075`) | `0.40` (`J=0.252`, `14%` trigger) / `0.90` (`48%` trigger) | `0.90` |
| `dense50_rerank15_ev5` | `0.196` / `0.140` / `0.168` | `0.572` / `0.644` / `0.608` | `0.400` (`16/40`) | `0.6075` (`J=0.200`, FPR `0.10`) | `0.75` (`J=0.221`, `30%` trigger) / `0.75` (`30%` trigger) | `0.90` |

#### Selected configuration and recommended dev-tuned thresholds

- **Selected retrieval configuration:** **`dense20_rerank10_ev5`** (`dense_top_k=20`, `rerank_top_k=10`, `evidence_cases=5`), updated in `configs/default.yaml`.
  - Best lenient Precision@5 for **both** annotators (`0.638` mean, `+0.024` over `30/15/5` and `+0.030` over `50/15/5`) while remaining tied/within 1 pair out of 250 on strict Precision@5 (`0.164` vs. `0.164` / `0.168`).
  - Best consensus verdict agreement (`0.450`, `18/40`: `NTA 8/10`, `YTA 9/10`, `ESH 1/10`, `NAH 0/10`) and tied highest `retrieval_disagreement` ROC-AUC (`0.6075`) with the largest disputed-vs-consensus mean separation (`+0.051`) and lowest FPR at threshold `0.90` (`0.05` vs. `0.075` / `0.10`).
  - Reduces cross-encoder reranking work by `33%` vs. `dense30_rerank15_ev5` (`20` vs. `30` pairs per query) and `60%` vs. `dense50_rerank15_ev5`, improving end-to-end latency.
- **Recommended `rerank_retry_threshold` (preliminary single-pass sweep):** **`0.45`** (lenient relevance: Youden's $J = 0.2645$, $F_1 = 0.6962$, precision $0.8333$, triggering retry on `9 / 50 = 18%` of queries; by comparison, the initial `0.50` default triggers the same `9 / 50` queries with slightly lower $J = 0.2428$, while strict mode's `0.90` would trigger retries on `48%` of queries). Kept at `0.5` in `configs/default.yaml` until `0.45` and `0.50` are validated end-to-end via `evaluate_retry_workflow()` on neutralized development stories.
- **Recommended `disagreement_threshold`:** **`0.90`** on normalized 4-class entropy `retrieval_disagreement` (consistent across all three configs; on `dense20_rerank10_ev5`: Youden's $J = 0.250$, TPR `0.30`, FPR `0.05`, precision `0.60`). Kept as `null` in `configs/default.yaml` until frozen alongside `t_info`, `m_low`, and `m_high` during Week 12 uncertainty-threshold tuning. (`disputed_share` alone showed below-chance separation, ROC-AUC `0.40–0.46`, confirming `retrieval_disagreement` is the right primary signal.)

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
  - `retry_tied_selected_count` (retries selected on exact score/confidence ties, distinct from initial-evidence retention)
  - `retry_kept_initial_count` and `degraded_count` (verifying zero degradation)
  - `evidence_changed_count`
  - `mean_best_score_delta_all` / `mean_best_score_delta_triggered`
  - `mean_confidence_delta_all` / `mean_confidence_delta_triggered`
