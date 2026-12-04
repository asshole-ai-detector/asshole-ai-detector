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
| Kept record | Same tie-break as DATA-04 exact deduplication: original provider test posts first, then the smallest post ID, independent of input order. This is only a deterministic tie-break: with `combined_stratified`, Golden and development records come from both provider partitions. The Golden → development → RAG priority is guaranteed because the step runs before splitting, so each group has a single record when partitions are assigned |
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

Validation must not be circular. On data that was already filtered at 0.95, every remaining nearest neighbour is
below 0.95 by construction, so false positives could never show up. The validation therefore runs on development
posts from a preprocessing run **without** `--semantic-dedup`, and the script refuses filtered data.

1. **Candidates** (`build_review_candidates`): 25 development posts are sampled with the project seed, independent
   of similarity scores. Each gets two candidate pairs: a lightly edited copy (one middle sentence dropped, a few
   words and contractions changed, title unchanged) and its nearest other development post. The review file
   contains narratives, so it is private, and it shows no similarity scores, so labels are not anchored on them.
2. **Review**: a team member labels every pair `duplicate` (same conflict, even if reworded) or `not_duplicate`.
   A nearest neighbour that is really the same story is labelled `duplicate` and counted as one. At least 20 pairs
   of each label are required; sampling 25 posts leaves room for that.
3. **Evaluate** (`evaluate_reviewed_pairs`): similarity of every labelled pair. The threshold passes when no
   duplicate is below it and no non-duplicate reaches it; the result also gives the range of thresholds that
   separates the two groups.
4. Set `near_duplicate_cosine_threshold` to the chosen value and run preprocessing with `--semantic-dedup`.

No consensus labels and no Golden records are used.

## How to run

GPU recommended for step 4 (for example Colab with a T4); steps 1–3 embed only the 500 development posts.

```bash
uv sync --group data --group rag
# Unfiltered data for validation
uv run python scripts/prepare_data.py --output-dir artifacts/data-exact
# 1. Candidate pairs (private file)
uv run python scripts/validate_semantic_threshold.py candidates --data-dir artifacts/data-exact --review artifacts/semantic_review.json
# 2. Label every pair in artifacts/semantic_review.json
# 3. Evaluate
uv run python scripts/validate_semantic_threshold.py evaluate --data-dir artifacts/data-exact --review artifacts/semantic_review.json
# 4. Final preprocessing with the chosen threshold
uv run python scripts/prepare_data.py --semantic-dedup --output-dir artifacts/data-semantic
```

## Validation results

| Item | Value |
| --- | --- |
| Run date / hardware | _to fill after the real run_ |
| Threshold | 0.95 (initial) |
| Reviewed pairs (duplicate / not duplicate) | _to fill_ |
| Lowest duplicate similarity | _to fill_ |
| Highest non-duplicate similarity | _to fill_ |
| Missed duplicates / flagged non-duplicates | _to fill_ |
| Near-duplicates removed in preprocessing | _to fill_ |
| Decision | _keep 0.95 or adjust_ |
