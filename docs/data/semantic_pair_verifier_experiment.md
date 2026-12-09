# RAG-04 Experimental Pair Verifier (Not Production-Ready)

**Status:** Exploratory — not independently validated; production deduplication is unchanged.

This experiment evaluates `Qwen/Qwen3-Reranker-0.6B` as a second-stage pairwise verifier following `Qwen/Qwen3-Embedding-0.6B` cosine candidate selection on the same 90 human-labelled development pairs used for the initial RAG-04 cosine-threshold validation. It does **not** modify `prepare_data.py`, `deduplicate_semantic()`, DATA-04 splits, Golden Dataset selection, or RAG index construction.

The Qwen reranker is a relevance model, not a trained incident-identity classifier. It receives a task-specific instruction asking whether two stories describe the same specific real-world incident rather than merely a similar topic. Its output is an experimental score, **not a calibrated probability of duplicate identity**.

## 1. Files and Requirements

- `scripts/experiment_semantic_verifier.py`: loads private labelled-review JSON, validates it against the saved RAG-04 cosine baseline JSON, runs `Qwen/Qwen3-Reranker-0.6B` in both story orders (or rescores saved outputs offline), and writes an IDs-and-scores-only report.
- `src/asshole_ai_detector/data/pair_verifier_experiment.py`: pure aggregation, consistency-check, relabelling, and metric helpers.
- `tests/unit/test_pair_verifier_experiment.py`: CPU-only unit tests using synthetic data.

The `rag` dependency group installs `sentence-transformers`, which supports `Qwen3-Reranker-0.6B` via `CrossEncoder`. Fresh inference should run on a GPU runtime (e.g., Colab T4); offline rescoring runs on CPU without loading model weights.

## 2. Running the Experiment

Use the private labelled review JSON and baseline validation JSON produced by `scripts/validate_semantic_threshold.py` (never the raw CSV). The full development dataset is not required because the private review JSON contains the pair narratives and the baseline JSON contains the saved cosine similarities.

```bash
uv sync --group rag --group dev
uv run pytest tests/unit/test_pair_verifier_experiment.py -q
uv run ruff check scripts/experiment_semantic_verifier.py \
  src/asshole_ai_detector/data/pair_verifier_experiment.py \
  tests/unit/test_pair_verifier_experiment.py

# Fast consistency check without loading a model:
uv run python scripts/experiment_semantic_verifier.py \
  --review artifacts/semantic_review.json \
  --baseline artifacts/data-exact/semantic_threshold_validation.json \
  --dry-run

# Fresh GPU inference (resolves and records the reranker commit SHA; pass --revision SHA to pin):
uv run python scripts/experiment_semantic_verifier.py \
  --review artifacts/semantic_review.json \
  --baseline artifacts/data-exact/semantic_threshold_validation.json \
  --output artifacts/pair-verifier-trial.json \
  --aggregation average \
  --embedding-floor 0.55 --verifier-threshold 0.5 \
  --batch-size 1 --max-length 2048

# Offline rescore / aggregation comparison (no GPU or model download):
uv run python scripts/experiment_semantic_verifier.py \
  --rescore-from artifacts/pair-verifier-trial.json \
  --labels-from-review artifacts/semantic_review_revised.json \
  --aggregation average \
  --output artifacts/pair-verifier-average-revised.json
```

The CLI refuses to overwrite an existing `--output` file. Keep all private review files and per-pair reports outside Git.

## 3. Experimental Configuration

| Parameter | Value |
|---|---|
| Embedding model | `Qwen/Qwen3-Embedding-0.6B` |
| Verification model | `Qwen/Qwen3-Reranker-0.6B` |
| Reranker revision | `e61197ed45024b0ed8a2d74b80b4d909f1255473` |
| Baseline cosine threshold | 0.95 |
| Experimental Stage 1 cosine floor | 0.55 |
| Experimental Stage 2 verifier threshold | 0.50 |
| Maximum reranker sequence length | 2048 tokens |
| Pairwise scoring | Forward `(left, right)` and reverse `(right, left)` |
| Aggregation strategies compared | `min`, `average` (arithmetic mean), `max` |
| Reviewed development pairs | 90 (45 edited copies, 45 nearest neighbours) |

For research comparison, fresh inference scores all 90 reviewed pairs and applies the Stage 1 cosine floor during metric computation. The script also reports an exploratory zero-false-positive cutoff on the same sample; that value is in-sample tuning only, not a generalization estimate.

## 4. Dataset and Annotation Revision

The experiment reused the 90 manually annotated development-set pairs from RAG-04 threshold validation (45 lightly edited copies and 45 nearest-neighbour pairs).

During error analysis, three error-associated nearest-neighbour pairs were manually re-examined:

- Two pairs previously labelled `duplicate` were determined to describe distinct incidents and corrected to `not_duplicate`.
- One pair already labelled `not_duplicate` was confirmed to describe a distinct incident (remaining a model false positive rather than a label error).

| Label | Initial review | Revised review |
|---|---:|---:|
| `duplicate` | 51 | 49 (45 edited copies, 4 nearest neighbours) |
| `not_duplicate` | 39 | 41 |
| Total | 90 | 90 |

No story text, embedding similarity, or saved reranker score was modified; revised metrics were recomputed offline from the saved scores. Original and revised annotations are preserved separately in private storage. Because these corrections followed inspection of model errors, independent confirmation by a second reviewer is still required.

## 5. Results

### Initial Review (51 duplicates / 39 non-duplicates)

| Method | TP | FP | FN | TN | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Cosine-only (0.95) | 43 | 0 | 8 | 39 | 84.3% | 100.0% |
| Two-stage (`min`) | 47 | 1 | 4 | 38 | 92.2% | 97.9% |
| Two-stage (`average`) | 49 | 1 | 2 | 38 | 96.1% | 98.0% |
| Two-stage (`max`) | 49 | 3 | 2 | 36 | 96.1% | 94.2% |

### Revised Review (49 duplicates / 41 non-duplicates; offline rescore, no new inference)

Pinned verifier revision: `Qwen/Qwen3-Reranker-0.6B` @ `e61197ed45024b0ed8a2d74b80b4d909f1255473`.

| Method | TP | FP | FN | TN | Recall | Precision | Non-dup FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cosine-only (0.95) | 43 | 0 | 6 | 41 | 87.76% | 100.0% | 0.0% |
| Verifier-alone (`average`, 0.50) | 49 | 1 | 0 | 40 | 100.0% | 98.0% | 2.44% |
| Two-stage (`min`, 0.50) | 47 | 1 | 2 | 40 | 95.9% | 97.9% | 2.44% |
| **Two-stage (`average`, 0.50)** | **49** | **1** | **0** | **40** | **100.0%** | **98.0%** | **2.44%** |
| Two-stage (`max`, 0.50) | 49 | 3 | 0 | 38 | 100.0% | 94.2% | 7.32% |
| Exploratory zero-FP cutoff (`0.7832710444927217`, in-sample only) | 47 | 0 | 2 | 41 | 95.92% | 100.0% | 0.0% |

At the fixed 0.50 verifier threshold, arithmetic mean aggregation achieved the strongest observed trade-off, recovering six duplicate pairs missed by the 0.95 cosine baseline while introducing one false positive (`2.44%` non-duplicate FPR).

> **Exploratory caveat:** The reviewed 90-pair development sample has already influenced the experiment. Choosing a threshold here is tuning, not independent validation. Re-label and evaluate a fresh development sample before production use.

### Candidate Generation (Stage 1 Cosine Floor = 0.55)

- 85 of 90 reviewed pairs passed Stage 1, including all 49 revised duplicates (100% candidate recall on this sample).
- Reranker-only and two-stage metrics were identical on this sample because the 5 pairs filtered out by Stage 1 were all non-duplicates.
- Because the 90-pair sample is enriched with similar pairs and GPU mode scored all pairs before simulating the gate, full-corpus candidate-reduction efficiency and duplicate-discovery recall remain unmeasured.

## 6. Error Analysis

### Score-Order Sensitivity

The reranker showed strong sensitivity to pair ordering on some stories:

| Human judgment | Forward score | Reverse score | `min` | `average` |
|---|---:|---:|---:|---:|
| `duplicate` | 0.1919 | 0.9707 | 0.1919 | 0.5813 |
| `duplicate` | 0.1480 | 0.9820 | 0.1480 | 0.5650 |
| `not_duplicate` | 0.8355 | 0.7311 | 0.7311 | 0.7833 |

The first two duplicates were missed by `min` aggregation but recovered by `average` aggregation. The non-duplicate pair remained a false positive under both.

### Remaining False Positive

Under `average` aggregation, one confirmed `not_duplicate` pair was predicted as a duplicate. Because false positives in automatic deduplication remove distinct valid stories irreversibly and can distort splits/evaluations, a conservative policy and independent validation are required before any production use.

## 7. Limitations

1. Reuses the same 90 development pairs from RAG-04 threshold validation; aggregation selection and error inspection happened on this same sample.
2. Two labels were corrected after inspecting model errors and have not yet been independently confirmed by a second annotator.
3. 45 of the 49 final positives are artificial edited copies; only 4 are naturally occurring nearest-neighbour duplicates.
4. `Qwen3-Reranker-0.6B` is trained for relevance ranking, not calibrated binary incident-identity verification.
5. Stage 1 candidate floor (0.55), full-corpus latency, GPU memory cost, and transitive duplicate grouping risk remain unvalidated at corpus scale.

## 8. Decision and Next Steps

**Experimental decision:** Retain `Qwen/Qwen3-Reranker-0.6B` (revision `e61197ed45024b0ed8a2d74b80b4d909f1255473`) with Stage 1 cosine floor `0.55`, bidirectional `average` aggregation, and Stage 2 cutoff `0.50` as a **frozen experimental candidate** for fresh validation. Do **not** integrate into production semantic deduplication yet.

Follow-up steps required before considering production integration:

1. Obtain independent second-annotator review of the re-examined pairs and preserve the private adjudication trail.
2. Build and annotate a fresh, unseen development validation sample with genuine paraphrases, hard topical non-duplicates, and pairs near/below the 0.55 cosine floor.
3. Evaluate the frozen candidate configuration once on the fresh sample (separating natural duplicates, edited copies, and hard non-duplicates).
4. Benchmark full-corpus candidate generation rate, latency, GPU memory usage, and transitive grouping behaviour while keeping Golden Dataset and historical development exclusions strictly isolated.

## 9. Reproducibility and Privacy

Pinned model revisions, fixed experimental thresholds, and saved bidirectional scores are recorded in private experiment reports (with SHA-256 input digests). Raw AITA narratives, private review files, and per-pair reports remain outside Git; only methodology, configuration, and aggregate metrics are committed here.
