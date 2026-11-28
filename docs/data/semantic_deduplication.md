# RAG-04: Semantic near-duplicate detection and leakage checks

Exact deduplication (DATA-04) only catches identical narratives. RAG-04 also catches the same conflict told in
slightly different words, using the shared Qwen3-Embedding-0.6B `Embedder` from RAG-01 and cosine similarity
(Milestone 2, Sections 3.2, 3.4 and 3.6).

## Where it runs

ARCH-02 groups exact and near-duplicates **before** partitioning, so the step runs inside `pipeline.prepare`,
right after exact deduplication and before DATA-04 splitting:

```
clean → label → exact dedup (DATA-04) → semantic dedup (RAG-04) → split (DATA-04)
```

This means:

- Only one record of each near-duplicate group reaches the split, so near-duplicates cannot end up in different
  partitions, and none remain inside the RAG candidates either.
- Golden and development quotas are checked on the final records, so removing a duplicate can never silently push
  a category (for example ESH) below its minimum after the split.
- The split manifest is built normally; the scan is recorded as verified with no remaining groups
  (`semantic_groups == ()`), which EVAL-01 validation and RAG-02 indexing require.

## Rules

| Rule | Implementation |
| --- | --- |
| Similarity | Dot product of unit-length vectors from `Embedder.embed_documents` (`title + "\n" + text`) |
| Threshold | `splits.near_duplicate_cosine_threshold` in `configs/default.yaml` (initial 0.95); a pair counts when similarity ≥ threshold |
| Groups | Posts connected by similar pairs, including through other members (`transitive_semantic_duplicate`) |
| Kept record | Original provider **test** posts first (the source of Golden and development records), then the smallest post ID; same policy as exact deduplication, independent of input order |
| Leakage check | After splitting, no detected pair may have both posts in the retained partitions (held-out, development, retrieval); otherwise preprocessing fails |

`find_similar_pairs` uses NumPy in blocks (installed with the `rag` group). Comparing about 48,000 posts takes a
couple of minutes; embedding them takes most of the time (about 47 minutes on a Colab T4 at the RAG-01 measured
59 ms per post).

## Outputs

- `preprocessing_report.json`: `semantic_near_duplicate_scan: "completed"` and a `semantic_deduplication` summary
  (threshold, embedding settings, counts, removal reasons, leakage check).
- `semantic_duplicates.json`: every detected pair and every excluded record, with similarity scores. Post IDs and
  scores only, no narratives; still keep it with the private `artifacts/` outputs.

## Threshold validation (Section 3.6)

`semantic_validation.validate_threshold` uses development data only: 20 duplicate pairs (a development post and a
lightly edited copy) and 20 non-duplicate pairs (the same posts and their nearest different development post).
Light edits are generated deterministically (one middle sentence dropped, a few words and contractions changed,
title unchanged); hand-written edits can be passed with `edited_texts`. The threshold passes when no duplicate is
below it and no non-duplicate reaches it. The result lists both groups' scores and the range of thresholds that
would separate them. Golden records and all labels are never used.

## How to run

GPU recommended (for example Colab with a T4):

```bash
uv sync --group data --group rag
uv run python scripts/prepare_data.py --semantic-dedup --output-dir artifacts/data-semantic
uv run python scripts/validate_semantic_threshold.py --data-dir artifacts/data-semantic
```

If validation fails, change `near_duplicate_cosine_threshold` and run both commands again with a new output folder.

## Validation results

| Item | Value |
| --- | --- |
| Run date / hardware | _to fill after the real run_ |
| Threshold | 0.95 (initial) |
| Lowest duplicate similarity | _to fill_ |
| Highest non-duplicate similarity | _to fill_ |
| Missed duplicates / flagged non-duplicates | _to fill_ |
| Near-duplicates removed in preprocessing | _to fill_ |
| Decision | _keep 0.95 or adjust_ |
