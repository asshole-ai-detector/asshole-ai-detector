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
