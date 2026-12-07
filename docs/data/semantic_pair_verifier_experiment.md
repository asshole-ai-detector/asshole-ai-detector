# RAG-04 experimental pair verifier (not production-ready)

This branch runs a **separate model** (`Qwen/Qwen3-Reranker-0.6B`) over the
**same human-labelled development pairs** used to inspect the failed cosine
threshold. It does NOT modify `prepare_data.py`, `deduplicate_semantic()`,
DATA-04 splits, the Golden selection, or the RAG index.

The Qwen reranker is a **relevance model**, not a trained incident-identity
classifier. We give it a task-specific instruction: determine whether the two
stories describe the same specific incident, not merely a similar situation.
Its output is an experimental score, **not a calibrated probability of being a
duplicate**. The verifier evaluates both story orders and supports minimum, arithmetic mean, and maximum score aggregation. Arithmetic mean is the current experimental preference, selected after comparing these methods on the development sample. The scores are not calibrated duplicate probabilities.

## Files and requirements

- `scripts/experiment_semantic_verifier.py`: loads private labelled-review JSON,
  matches it to saved baseline similarities, loads Qwen3-Reranker-0.6B, scores
  pairs, and creates a report with **IDs and scores only**.
- `src/asshole_ai_detector/data/pair_verifier_experiment.py`: pure metrics and
  consistency checks.
- `tests/unit/test_pair_verifier_experiment.py`: quick tests with fake data,
  requiring no GPU.

The repository's `rag` dependency group already installs
`sentence-transformers`, which supports Qwen3 Reranker via `CrossEncoder`.
Use a GPU Colab runtime; CPU inference may be very slow. Use the private
JSON from your notebook (`REVIEW_JSON` after importing the completed CSV),
**not the original CSV**.

## Running on Colab (or an appropriately configured GPU)

First create a branch from `feat/rag-04-semantic-dedup`, add these files, then
push the experiment branch so Colab can clone it. In Colab clone the new branch
and restore the two private input JSON files from Drive:

- `.../semantic-review-labeled-private.json` -> `artifacts/colab-semantic-review.json`
- `.../semantic_threshold_validation.json` ->
  `artifacts/colab-data-exact/semantic_threshold_validation.json`

The **full development dataset is not needed** for this comparison: the review
contains the pair narratives and the baseline JSON already has cosine scores.

```bash
uv sync --group rag --group dev
uv run pytest tests/unit/test_pair_verifier_experiment.py -q
uv run ruff check scripts/experiment_semantic_verifier.py \
  src/asshole_ai_detector/data/pair_verifier_experiment.py \
  tests/unit/test_pair_verifier_experiment.py

# Fast consistency check, no Qwen model loaded:
uv run python scripts/experiment_semantic_verifier.py \
  --review artifacts/colab-semantic-review.json \
  --baseline artifacts/colab-data-exact/semantic_threshold_validation.json \
  --dry-run

# Run experimental Qwen3 reranker (needs GPU + model download):
uv run python scripts/experiment_semantic_verifier.py \
  --review artifacts/colab-semantic-review.json \
  --baseline artifacts/colab-data-exact/semantic_threshold_validation.json \
  --output artifacts/pair-verifier-trial.json \
  --embedding-floor 0.55 --verifier-threshold 0.5 \
  --batch-size 1 --max-length 2048
```

The model commit SHA is resolved and saved to the report; pass `--revision SHA` on later runs to pin the same weights. The CLI refuses to overwrite an earlier trial. Save copies of results
privately in Drive if Colab sessions may expire.

## Interpret the results correctly

The output compares three methods:

1. Existing cosine-only baseline at 0.95.
2. Qwen3 reranker on every reviewed pair (ignoring candidate generation).
3. **Two-stage** experimental system: cosine >= 0.55 nominates a candidate;
   reranker score >= 0.5 predicts duplicate.

It also prints the **best zero-false-positive cutoff on these same pairs** for
exploration. This is NOT a valid estimate of generalization performance.
A score of 0.5 is an **unvalidated starting point**, not a learned optimal
threshold. The stage-one 0.55 gate is likewise exploratory; pairs below this
threshold can never be recovered by stage two. Never use these numbers to
claim this system is ready for production.

## Experimental Results — Two-Stage Semantic Duplicate Verification

### 1. Objective

Following the failure of the initial cosine similarity threshold validation in RAG-04, a second-stage verification experiment was conducted to investigate whether a cross-encoder reranker could improve semantic duplicate detection.

The experiment compares the existing cosine-only approach against a two-stage pipeline consisting of Qwen3 embedding-based candidate selection followed by pairwise verification using Qwen3-Reranker-0.6B.

The experiment remains separate from the production semantic deduplication pipeline.

**Status: Exploratory — not independently validated.**

### 2. Experimental Configuration

| Parameter | Value |
|---|---|
| Embedding model | Qwen3-Embedding-0.6B |
| Verification model | Qwen/Qwen3-Reranker-0.6B |
| Reranker revision | `e61197ed45024b0ed8a2d74b80b4d909f1255473` |
| Original cosine threshold | 0.95 |
| Experimental candidate threshold | 0.55 |
| Reranker score threshold | 0.50 |
| Maximum reranker sequence length | 2048 tokens |
| Pairwise scoring | Forward and reverse story ordering |
| Aggregation strategies compared | Minimum, arithmetic mean, maximum |
| Reviewed development pairs | 90 |

The reranker uses an instruction focused on identifying the same specific incident rather than merely similar conflicts. Its output is a relevance-derived score, not a calibrated probability of duplicate identity.

### 3. Dataset and Annotation Revision

The experiment reused 90 manually annotated development-set pairs, consisting of 45 lightly edited copies and 45 nearest-neighbor comparisons.

The initial review contained 51 duplicate labels and 39 non-duplicate labels.

Following error analysis, the reviewer manually re-examined two nearest-neighbor pairs originally labeled as duplicates. Both were determined to describe different underlying incidents and were corrected to `not_duplicate`.

| Annotation | Initial review | Revised review |
|---|---:|---:|
| Duplicate | 51 | 49 |
| Not duplicate | 39 | 41 |
| Total | 90 | 90 |

Both corrections were made after manually reconsidering the story content. No original narratives or model scores were modified.

The original and revised annotations are retained separately in private storage to preserve the annotation history.

Because these corrections occurred after examining model errors, the revised results must be treated as exploratory and should be independently checked by another reviewer.

### 4. Initial Experimental Results

Before correcting the two labels, the following results were observed:

| Method | TP | FP | FN | TN | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Cosine-only, 0.95 | 43 | 0 | 8 | 39 | 84.3% | 100.0% |
| Two-stage, minimum | 47 | 1 | 4 | 38 | 92.2% | 97.9% |
| Two-stage, average | 49 | 1 | 2 | 38 | 96.1% | 98.0% |
| Two-stage, maximum | 49 | 3 | 2 | 36 | 96.1% | 94.2% |

These results motivated the investigation of score-order sensitivity and the subsequent manual re-examination of incorrect classifications.

### 5. Revised Results

After correcting the two annotation errors, the following metrics are obtained from the previously saved model scores.

No additional model inference was required.

| Method | TP | FP | FN | TN | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Cosine-only, 0.95 | 43 | 0 | 6 | 41 | 87.8% | 100.0% |
| Two-stage, minimum | 47 | 1 | 2 | 40 | 95.9% | 97.9% |
| **Two-stage, average** | **49** | **1** | **0** | **40** | **100.0%** | **98.0%** |
| Two-stage, maximum | 49 | 3 | 0 | 38 | 100.0% | 94.2% |

The average aggregation strategy produced the best observed trade-off among the tested methods at the fixed 0.50 verifier threshold.

Compared with the revised cosine-only baseline, it recovered six additional duplicate pairs while introducing one false positive.

However, the 100% recall is measured on the same development pairs already used to investigate model behavior and select the aggregation strategy. It is not evidence of perfect generalization.

### 6. Candidate Generation

With the experimental cosine candidate threshold set to 0.55:

- 85 of the 90 reviewed pairs passed Stage 1.
- All 49 revised duplicate pairs passed Stage 1.
- Candidate recall on this sample was therefore 100%.

This indicates that the candidate threshold did not exclude any labeled duplicates within the existing sample.

However, retaining 85 of 90 pairs provides little reduction in pairwise verification workload. The candidate threshold has not been validated for efficient retrieval or adequate duplicate discovery across the full corpus.

### 7. Error Analysis

#### Annotation corrections

Two nearest-neighbor pairs originally counted as false negatives were reclassified as non-duplicates after manual review.

Their low reranker scores are therefore consistent with the revised human judgments.

These corrections reduced the number of duplicate labels from 51 to 49.

#### Score-order sensitivity

The reranker produced substantially different scores for some pairs depending on the order in which the stories were presented.

Examples include:

| Human judgment | Forward score | Reverse score | Minimum | Average |
|---|---:|---:|---:|---:|
| Duplicate | 0.1919 | 0.9707 | 0.1919 | 0.5813 |
| Duplicate | 0.1480 | 0.9820 | 0.1480 | 0.5650 |
| Not duplicate | 0.8355 | 0.7311 | 0.7311 | 0.7833 |

The first two duplicate pairs were missed by minimum aggregation but correctly classified using arithmetic mean aggregation.

The non-duplicate pair remained incorrectly classified as a duplicate under both strategies.

This demonstrates that aggregation choice affects the observed precision-recall trade-off.

#### Remaining false positive

The average-based approach incorrectly classified one human-labeled non-duplicate pair as a duplicate.

This error is especially important because automatic semantic deduplication could remove a valid and distinct submission.

Consequently, a conservative removal policy and additional independent validation are necessary.

### 8. Limitations

Several limitations prevent these results from establishing production readiness:

1. The experiment reused the same 90 development pairs as the original threshold validation.
2. Two human labels were corrected after inspecting model errors, introducing possible review bias.
3. The dataset contains many artificial edited-copy duplicates, which are easier than naturally occurring paraphrases.
4. Aggregation strategies were compared on the same data used to choose the preferred method.
5. The reranker was developed primarily for relevance ranking, not binary incident-identity classification.
6. The current 0.55 candidate threshold has not been validated on the full corpus.
7. Large-scale inference cost, latency, and memory usage remain unmeasured.
8. Transitive duplicate grouping could incorrectly connect distinct incidents through intermediate matches.
9. Zero false negatives on this sample do not guarantee zero false negatives on unseen data.

### 9. Conclusions

The experimental two-stage approach demonstrated an improvement over the original cosine-only baseline.

Following annotation correction, arithmetic mean aggregation achieved 100% duplicate recall and approximately 98.0% precision on the existing 90-pair development sample, compared with 87.8% recall and 100% precision for the original cosine-only method.

The results indicate that bidirectional pairwise verification may help recover genuine duplicates missed by high cosine thresholds.

However, one false positive remains, and the reported improvement has not been independently validated.

**Decision:** Retain Qwen3-Reranker-0.6B with average bidirectional scoring as the current experimental candidate. Do not treat the configuration as validated or integrate it into production semantic deduplication yet.

The original RAG-04 baseline and all annotation revisions remain documented for reproducibility.

### 10. Next Steps

1. Obtain a second, independent human review of the two corrected labels and the remaining false-positive pair.
2. Preserve the final adjudicated labels, original reviewer decisions, and private annotation audit trail.
3. Validate the frozen average-aggregation configuration on a fresh, independently annotated development sample, measuring performance separately for natural duplicates, edited copies, and difficult non-duplicates.
4. Generate a fresh development validation sample containing genuine paraphrases, difficult thematic non-duplicates, and candidate pairs near or below the proposed cosine cutoff.
5. Freeze the experimental configuration before evaluating the new sample. Do not tune and report final performance on the same examples.
6. Measure duplicate precision, recall, false-positive rate, latency, and GPU memory usage.
7. Evaluate candidate generation and semantic grouping on the complete exact-deduplicated corpus.
8. Integrate the selected method into RAG-04 only after satisfactory validation, automated tests, code review, and preservation of historical-development and Golden Dataset isolation safeguards.

### 11. Reproducibility and Privacy

The experiment uses a pinned embedding model and reranker revision, fixed candidate thresholds, and saved bidirectional model scores.

The original human annotations, revised annotations, baseline report, and pair-verifier report are preserved separately in private storage. Hashes of these artifacts may be recorded to identify the exact inputs used for each experiment.

Raw AITA narratives, labeled review CSV files, and private pairwise reports are not committed to the repository.

Only experimental methodology, model configuration, aggregate metrics, and non-sensitive findings are included in GitHub documentation.

## 12. Final Annotation Review and Experimental Decision

### Final manual review

Following the initial experiment, three nearest-neighbor pairs were manually re-examined because they were associated with classification errors.

The reviewer concluded that all three pairs describe different underlying incidents and should be labeled `not_duplicate`.

Two pairs had previously been incorrectly labeled as duplicates and were corrected. The third pair was already labeled as a non-duplicate and required no label change.

The corrected review therefore contains 49 duplicate pairs and 41 non-duplicate pairs, with 90 pairs in total.

The final review did not modify any story content, embedding similarity, or reranker score. The evaluation was recomputed using the existing saved predictions and corrected labels.

The final experimental report is `pair-verifier-average-final.json`, stored privately.

These corrections represent the reviewer's finalized judgments. Independent confirmation by another annotator has not yet been performed.

### Final quantitative results

Using the original cosine threshold of 0.95 and the experimental two-stage configuration (cosine candidate floor 0.55, arithmetic mean reranker aggregation, score threshold 0.50):

| Method | TP | FP | FN | TN | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Cosine-only | 43 | 0 | 6 | 41 | 87.8% | 100.0% |
| Two-stage, average | 49 | 1 | 0 | 40 | 100.0% | 98.0% |

The revised results show that average-based pairwise verification recovered six additional duplicate pairs relative to the original cosine-only method. However, the verifier incorrectly marked one distinct incident as a duplicate.

The remaining false positive is a model classification error under the finalized human annotations, not an outstanding label correction.

### Candidate-generation observations

The cosine candidate floor of 0.55 retained 85 of the 90 reviewed pairs, including all 49 human-labeled duplicates.

On this sample, the reranker-only and two-stage approaches produced identical classification metrics. Thus, the candidate gate provided no observed accuracy improvement, although it may provide computational savings on a larger corpus.

The experimental implementation scored all reviewed pairs before simulating the candidate gate. Actual end-to-end computational savings were not measured.

The small reviewed sample is enriched with similar pairs and cannot establish the candidate-selection rate or duplicate-discovery recall for the complete dataset.

### Interpretation and limitations

The results demonstrate promising performance on the existing development sample, but they do not establish production readiness.

The 90-pair sample includes 45 artificial edited-copy pairs. Only four of the final 49 duplicate labels correspond to nearest-neighbor comparisons rather than edited copies. Consequently, the observed 100% recall is heavily influenced by relatively easy positive examples.

Additionally, the reviewed sample influenced aggregation selection and annotation correction. The reported results must therefore be considered exploratory rather than independently validated.

The remaining false positive is particularly important because incorrectly removing distinct stories can cause irreversible information loss and affect downstream dataset splits and evaluations.

### Experimental decision

Retain the following configuration as the candidate for fresh validation:

- Embedding model: Qwen3-Embedding-0.6B
- Reranker: Qwen3-Reranker-0.6B
- Reranker revision: `e61197ed45024b0ed8a2d74b80b4d909f1255473`
- Candidate cosine floor: 0.55
- Pair scoring: both story directions
- Score aggregation: arithmetic mean
- Duplicate decision threshold: 0.50

These settings are frozen for the next validation run, not approved for production deployment.

**Conclusion:** The experimental configuration is promising, achieving 100% recall and 98% precision on the corrected development sample. Nevertheless, it retains one false positive and requires independent validation using unseen pairs, followed by full-corpus candidate-generation and efficiency testing, before production integration.

All raw stories, reviewer annotations, and individual pair reports remain in private storage.

### Final Experimental Decision

The Qwen3-based two-stage semantic duplicate verifier achieved 100% recall and 98% precision on the revised 90-pair development sample, using a cosine candidate threshold of 0.55 and average bidirectional reranker scoring with a threshold of 0.50.

The experiment improved duplicate recall compared with the original cosine-only baseline (87.8%), although one false positive remained.

The experiment is considered a successful preliminary investigation demonstrating the potential of pairwise verification. However, the limited sample size, use of artificial edited copies, and absence of independent validation prevent claims of production readiness.

The configuration and results are retained for future evaluation. Production deduplication behavior remains unchanged pending further validation.