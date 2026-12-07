# RAG-04 experimental pair verifier (not production-ready)

This branch runs a **separate model** (`Qwen/Qwen3-Reranker-0.6B`) over the
**same human-labelled development pairs** used to inspect the failed cosine
threshold. It does NOT modify `prepare_data.py`, `deduplicate_semantic()`,
DATA-04 splits, the Golden selection, or the RAG index.

The Qwen reranker is a **relevance model**, not a trained incident-identity
classifier. We give it a task-specific instruction: determine whether the two
stories describe the same specific incident, not merely a similar situation.
Its output is an experimental score, **not a calibrated probability of being a
duplicate**. The scorer tests both text orders and takes the smaller score for
a conservative trial.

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

## Next validation tasks

1. Independently re-review the six missed nearest-neighbor and two edited-copy
   pairs; preserve both annotators' raw labels and adjudication notes privately.
2. Inspect false positives, false negatives, and scores for the original
   development sample; record revision and hardware.
3. Generate an **additional, independently labelled development sample**.
   Include real paraphrases, difficult thematic non-duplicates, and stories
   whose cosine similarity is below the proposed candidate floor, to measure
   retrieval-stage misses (hard negatives/positives). Avoid using Golden cases.
4. Tune cutoff and strategy on one development subset and report final metrics
   on an untouched subset. Compare false-positive rate, duplicate recall,
   compute cost, and latency.
5. Test candidate discovery on the full deduped corpus before splitting; a
   threshold experiment on 90 already-selected pairs does NOT prove that
   the stage-one retrieval can find all duplicates.
6. Guard against **transitive grouping** accidentally combining distinct
   conflicts. Preserve DATA-04/RAG-04 historical-development and semantic
   audit exclusions before any final Golden selection or RAG indexing.
7. Only integrate into production after human-confirmed validation, code
   review, new tests and updated documentation.

**Privacy:** Never commit your labelled CSV, review JSON, raw narratives,
private evaluation report, or model cache. Keep them under ignored `artifacts/`
or private Drive. Commit only the scripts/tests/docs and aggregate metrics.

## Experimental Results — Two-Stage Semantic Duplicate Verification

### Objective

Following the failure of the initial cosine similarity threshold validation in RAG-04, a second-stage verification experiment was conducted to investigate whether a cross-encoder reranker could improve duplicate detection.

The experiment compares the existing Qwen3 embedding-based approach against a pairwise verification method using Qwen3-Reranker-0.6B.

**Model configuration:**

- Embedding model: Qwen3-Embedding-0.6B
- Verification model: Qwen/Qwen3-Reranker-0.6B
- Reranker revision: `e61197ed45024b0ed8a2d74b80b4d909f1255473`
- Initial cosine threshold: 0.95
- Experimental candidate threshold: 0.55
- Experimental reranker threshold: 0.50
- Maximum reranker sequence length: 2048 tokens
- Pairwise scoring: both story orders evaluated, with the minimum score used for classification

**Status: Exploratory — not independently validated.**

### Dataset and Methodology

The experiment reused the 90 manually annotated development-set pairs from the original RAG-04 threshold validation.

The dataset contained:

- 51 human-labeled duplicate pairs
- 39 human-labeled non-duplicate pairs

Three methods were compared:

1. **Cosine-only baseline:** classify pairs as duplicates when cosine similarity is at least 0.95.
2. **Reranker only:** classify pairs using the pairwise verification score.
3. **Two-stage verification:** select candidates using cosine similarity of at least 0.55, then classify them using a reranker score of at least 0.50.

An additional sample-tuned reranker threshold was evaluated for exploratory purposes.

### Quantitative Results

| Method | TP | FP | FN | TN | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Cosine-only baseline | 43 | 0 | 8 | 39 | 84.3% | 100.0% |
| Reranker only | 47 | 1 | 4 | 38 | 92.2% | 97.9% |
| Two-stage verification | 47 | 1 | 4 | 38 | 92.2% | 97.9% |
| Sample-tuned threshold | 47 | 0 | 4 | 39 | 92.2% | 100.0% |

At the experimental cosine candidate threshold of 0.55, 85 of the 90 reviewed pairs passed Stage 1. All 51 labeled duplicates were retained, producing 100% candidate recall on this sample.

Compared with the original 0.95 cosine baseline, the two-stage approach recovered four additional duplicates, increasing recall from 84.3% to 92.2%.

However, the approach introduced one false positive and continued to miss four genuine duplicates.

The sample-tuned threshold eliminated the false positive without reducing recall on these 90 pairs. Since the threshold was selected using the same sample, this result is optimistically biased and does not establish generalization performance.

### Error Analysis

The four remaining false negatives were nearest-neighbor pairs labeled as duplicates.

Inspecting the two scoring directions revealed substantial score asymmetry.

| Human label | Forward score | Reverse score | Final score (minimum) | Classification |
|---|---:|---:|---:|---|
| Not duplicate | 0.8355 | 0.7311 | 0.7311 | False positive |
| Duplicate | 0.0851 | 0.0716 | 0.0716 | False negative |
| Duplicate | 0.0851 | 0.0021 | 0.0021 | False negative |
| Duplicate | 0.1919 | 0.9707 | 0.1919 | False negative |
| Duplicate | 0.1480 | 0.9820 | 0.1480 | False negative |

Two false-negative pairs received high scores in one direction but low scores in the other. Because the implementation uses the minimum score, both were rejected.

The other two false-negative pairs received low scores in both directions, suggesting that changing the score aggregation alone would not resolve every error.

The false-positive pair received high scores in both directions, indicating that the reranker can still confuse thematically similar but distinct incidents.

These observations suggest that pair ordering and score aggregation affect verifier performance. However, changing from minimum to maximum or mean aggregation requires additional testing and may increase false positives.

### Limitations

The experiment has several important limitations:

- The same 90 development pairs were used for the original threshold evaluation and the second-stage experiment.
- The reranker was designed primarily for relevance scoring rather than incident-identity classification.
- The edited-copy examples are relatively easy compared with naturally occurring paraphrases.
- The 100% Stage 1 candidate recall applies only to the reviewed sample, not the complete AITA corpus.
- The 0.55 candidate threshold retained most reviewed pairs, so its efficiency on the full dataset remains unverified.
- No independent validation of the revised architecture has yet been performed.

### Conclusion

The second-stage verifier improved duplicate recall from 84.3% to 92.2% on the existing development sample, demonstrating potential benefits over the cosine-only baseline.

Nevertheless, the experiment did not satisfy the project's strict validation criterion because four duplicates were missed and one non-duplicate was incorrectly flagged.

The large differences between forward and reverse reranker scores also indicate that scoring direction is an important factor requiring further investigation.

**Decision:** Retain the two-stage approach as an experimental candidate. Do not integrate it into the production semantic deduplication pipeline or finalize the Golden Dataset based on these results.

### Next Steps

1. Independently verify the remaining false-negative and false-positive human labels.
2. Compare minimum, mean, and maximum forward/reverse score aggregation using development data.
3. Investigate whether a more explicit incident-identity verification instruction improves results.
4. Evaluate the revised approach using an additional, independently annotated development sample.
5. Measure candidate recall, false-positive rate, latency, and memory usage.
6. Only integrate the approach into RAG-04 after satisfactory validation and review.

All raw narratives, individual review records, and full experimental reports remain in private storage. Only aggregate results and anonymized score examples are included in repository documentation.