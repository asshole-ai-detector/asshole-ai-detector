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
| Threshold | `splits.near_duplicate_cosine_threshold` in `configs/default.yaml` (frozen at 0.95, Option B); a pair counts when similarity ≥ threshold |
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
   of similarity scores. Each gets an edited-copy pair and, unless already proposed in the opposite direction, a nearest-neighbour pair: a lightly edited copy (one middle sentence dropped, a few
   words and contractions changed, title unchanged) and its nearest other development post. The review file
   contains narratives, so it is private, and it shows no similarity scores, so labels are not anchored on them.
2. **Review**: a team member labels every pair `duplicate` (same conflict, even if reworded) or `not_duplicate`.
   A nearest neighbour that is really the same story is labelled `duplicate` and counted as one. At least 20 **distinct unordered pairs**
   of each label are required. Reciprocal neighbours count once; repeated identical edited-copy comparisons
   count once too. Conflicting labels for one pair are rejected. Increase `--sample-size` if the unique count
   is insufficient; 25 posts do not guarantee 20 non-duplicate pairs.
3. **Evaluate** (`evaluate_reviewed_pairs`): similarity of every labelled pair. The threshold passes when no
   duplicate is below it and no non-duplicate reaches it; the result also gives the range of thresholds that
   separates the two groups. Decisions and saved similarities retain full precision; no rounding or epsilon
   is applied to the inclusive `similarity >= threshold` rule.
4. Set `near_duplicate_cosine_threshold` to the chosen value and run preprocessing with `--semantic-dedup`.
5. Select final Golden candidates through `select_semantic_golden.py`, supplying **every** preliminary
   development export used for threshold tuning, model selection or other development decisions. Do not
   select directly from the repartitioned pool without these exclusions.

Threshold-validation pairs use only preliminary development narratives, without consensus labels or Golden narratives. Final Golden selection uses the guarded handoff described below.

## How to run

GPU recommended for step 4 (for example Colab with a T4); steps 1–3 embed only the 500 development posts.

```bash
uv sync --frozen --group data --group rag
# --no-sync keeps the data and rag groups (plain `uv run` re-syncs to default groups)
# Unfiltered data for validation
uv run --no-sync python scripts/prepare_data.py --output-dir artifacts/data-exact
# 1. Candidate pairs (private file)
uv run --no-sync python scripts/validate_semantic_threshold.py candidates --data-dir artifacts/data-exact --review artifacts/semantic_review.json
# 2. Label every pair in artifacts/semantic_review.json
# 3. Evaluate
uv run --no-sync python scripts/validate_semantic_threshold.py evaluate --data-dir artifacts/data-exact --review artifacts/semantic_review.json
# 4. Final preprocessing with the chosen threshold
uv run --no-sync python scripts/prepare_data.py --semantic-dedup --output-dir artifacts/data-semantic
# 5. Guarded Golden handoff (repeat --tuning-dir for every earlier development run)
uv run --no-sync python scripts/select_semantic_golden.py --data-dir artifacts/data-semantic --tuning-dir artifacts/data-exact --output-dir artifacts/golden-semantic
```

## Historical development exclusions and semantic audit

The candidate command writes `semantic_tuning_inventory.json` **before** exposing pairs. It reserves the
entire preliminary development partition, including unsampled posts and nearest neighbours. The artifact
contains sorted IDs, source revision, preliminary manifest ID, and a digest of the full preliminary corpus;
it contains no narratives. Evaluation checks the review's inventory identifier against that export.
Preserve the inventory even if a review fails or the threshold changes. For development work outside pair
review, use `validate_semantic_threshold.py register --data-dir ...` before inspecting the development set.
Old review files without an inventory binding must be regenerated; do not silently reuse them.

Repartitioning does **not** make previously inspected development stories held out again. The guarded
Golden command verifies every supplied inventory, reconciles the final corpus against the preliminary
corpus and recorded semantic removals, and checks that semantic connected groups have one survivor.
It excludes historical development IDs **and their surviving semantic group representatives** through the
existing EVAL-01 `excluded_ids` parameter. This covers transitive groups too. Missing inventories, changed
source revisions, changed survivor content and inconsistent removal records fail before selection.
Category shortages remain visible; the command never restores excluded cases to meet a quota.
Optional `--missing-context-ids path.json` accepts EVAL-01 nominations as a JSON list of IDs; nominations
that overlap historical exclusions are rejected by EVAL-01.

The final DATA-05 Golden *pool* can still contain historical development cases. Only the guarded selection
is eligible to proceed to annotation. Existing EVAL-01 APIs do not enforce this history themselves. Every
historical run must be supplied: no program can detect an omitted or unrecorded tuning run. If tuning used
a different source corpus or revision, this handoff deliberately stops; reconcile that history before
proceeding rather than dropping the inventory. No DATA-05 or EVAL-01 API is changed.

The command writes `golden_candidates.json`, `selection_report.json`, then `semantic_selection_audit.json`
as its completion artifact. The audit binds the final manifest and corpus, semantic threshold, embedding
configuration/revision, detected pairs and removals, historical inventories, exclusions and selected IDs
to a separate `audit_id`. Different semantic configurations therefore have different audit IDs even when
the split manifest is unchanged. `semantic_provenance.verify_semantic_audit(audit, final, details)` checks a
saved audit against the final export and semantic details. This is a checksum, not a signature or evidence
that real-model validation passed. Keep the validation report alongside it; real-data validation remains
a required manual acceptance step before merge.

Rebuild or validate RAG-02 and CLF-01 overlap artifacts against the final partitions. Their existing
interfaces and implementations are unchanged by this handoff. Keep all inventories and audits under
private, Git-ignored `artifacts/`; use a new Golden output directory for each run.

## Evaluation-safe RAG-02 index (historical development exclusions)

The final semantic Golden-selection audit protects **both** final Golden selection
and final RAG indexing. A preliminary DATA-05 split may place a historical
threshold-tuning development case into `rag_candidates.jsonl` on a later run.
A completed semantic scan alone does **not** prevent this cross-run movement.

Use the audited RAG-02 build path **after** producing
`semantic_selection_audit.json` with `select_semantic_golden.py`:

```bash
uv sync --frozen --group index --group rag
uv run --no-sync python scripts/build_index.py \
  --prepared-dir artifacts/data-semantic \
  --semantic-audit artifacts/golden-semantic/semantic_selection_audit.json
```

This path strictly verifies the DATA-05 export and the semantic audit,
excludes historical development IDs (including surviving semantic-group
representatives) **before** RAG sampling, and includes the `audit_id` in the
immutable index identity. Reopen the index using the **same audit** through
`open_index(..., semantic_audit=Path(...))`; a different or missing audit cannot
open that guarded generation. Rebuild and revalidate CLF-01 Scruples overlap
artifacts against the final protected partitions as a separate task.

The CLI without `--semantic-audit` works only for **preliminary exports** whose
semantic scan is `not_run`. Completed semantic exports fail closed without an
audit, rather than silently publishing an unsafe index. The audit is a checksum and must be
paired with the separately required human-reviewed real-data threshold report.

## Validation results

Real-data threshold validation was run on **90 human-reviewed development pairs** (45 lightly edited copies and 45 nearest neighbours from an unfiltered `prepare_data.py` export; initial review `51` duplicate / `39` not duplicate, revised after manual error review to `49` duplicate / `41` not duplicate). See `docs/data/semantic_pair_verifier_experiment.md` for full methodology, error analysis, and limitations.

| Item | Value |
| --- | --- |
| Embedding model / cosine threshold | `Qwen/Qwen3-Embedding-0.6B` / `0.95` (frozen, Option B) |
| Reviewed development pairs (revised) | 90 (`49` duplicate / `41` not duplicate; initial review `51` / `39`) |
| Cosine-only baseline (`0.95`) outcomes | `TP=43`, `FP=0`, `FN=6`, `TN=41` — recall `87.76%` (`0.8776`), precision `100.0%` (`1.0`), non-duplicate FPR `0.0%` (`0.0`) |
| Missed duplicates / flagged non-duplicates (`0.95`) | `6` missed duplicates / `0` flagged non-duplicates |
| Lowest duplicate / highest non-duplicate cosine similarity | Retained in private validation JSON (not included in aggregate summary) |
| Two-stage pair-verifier follow-up (`Qwen/Qwen3-Reranker-0.6B`, rev `e61197ed45024b0ed8a2d74b80b4d909f1255473`) | Stage 1 cosine floor `0.55` kept `85/90` candidates (`100.0%` duplicate recall); bidirectional `average` at `0.50` gave `TP=49`, `FP=1`, `FN=0`, `TN=40` — recall `100.0%`, precision `98.0%`, FPR `2.44%` (identical to `verifier_alone`) |
| Exploratory in-sample zero-FP verifier cutoff (`0.7832710444927217`) | `TP=47`, `FP=0`, `FN=2`, `TN=41` — recall `95.92%` (`0.9592`), precision `100.0%`, FPR `0.0%` (in-sample tuning only) |
| Near-duplicates removed in full-corpus preprocessing | `1` pair at or above `0.95` (`qi3zyx` removed as duplicate of `knnega` at cosine `0.967238`; see finalized run below) |
| Decision | Proceed with **Option B** (cosine-only deduplication at `0.95` in `configs/default.yaml`, `Closes #25`). Retain the pinned `Qwen/Qwen3-Reranker-0.6B` configuration (`e61197ed45024b0ed8a2d74b80b4d909f1255473`) as documented exploratory future work. |

> **Exploratory caveat (two-stage verifier only):** The reviewed 90-pair development sample has already influenced the reranker verifier experiment and its in-sample cutoff (`0.7832710444927217`), which is tuning rather than independent validation. Re-label and evaluate a fresh development sample before ever adopting the two-stage verifier in production; this caveat does not apply to the finalized Option B cosine-only `0.95` threshold.

## Finalized Production Decision & Full-Corpus Run (Issue #25)

- **Decision (Option B):** Frozen at cosine-only deduplication (`threshold: 0.95`) using `Qwen/Qwen3-Embedding-0.6B` (`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, 1024-dim, 700 head / 324 tail tokens). On the 90 annotated development pairs, this configuration achieved `87.76%` recall and `0.0%` false positives; the two-stage `Qwen3-Reranker-0.6B` verifier remains documented above as exploratory future work.
- **Full-Corpus Run (`MattBoraske/reddit-AITA-submissions-and-comments-multiclass` @ `84c229ffd926e8efaa1828a5d3803f29231f2d0e`, seed `42`):**
  - Raw → accepted: `50,000` → `47,773` (`2,227` rejected, `0` exact duplicates)
  - Semantic dedup (≥ 0.95): `47,773` → `47,772` unique (`1` duplicate pair: `qi3zyx` removed as duplicate of `knnega` at cosine `0.967238`)
  - Final manifest ID: `3d9a3091c8019a025a59d0ca1651ab22f0e6a41538fd6c6f57b059190d18d8f0` (`final_corpus_sha256: 2f03b9edf2544eca8580b38760cbf959b082a3c38f19db3300cb37ddbfa43761`)
  - Partition sizes & leakage check: `held_out`: `800` · `development`: `500` · `retrieval`: `46,472` · `unused_test`: `0` (`0` cross-partition or within-partition duplicate pairs)
- **Downstream Guarded Handoffs:**
  - **Golden Selection (`select_semantic_golden.py`):** Excluded all `500` development IDs from tuning manifest `5506faef3debe7fa2d49f26b31b3e886c396727118a8bb2bce124f3de89c1c8e` (`inventory_id: 339e45361e35342308de809064e66d1c8616ba16c8e0c80880384153d915e60e`) and selected `180/180` automated candidates (`40` NTA, `40` YTA, `40` ESH, `40` NAH, `20` disputed; `20` `missing_context` reserved for manual nomination) with verified `semantic_selection_audit.json` (`audit_id: 3c3c8ba40ea90cd2dd592433ccc75211c621cff1ae103e6723982246807f5e66`).
  - **RAG-02 Guarded Index (`build_index.py`):** Built and verified the leakage-guarded index against manifest `3d9a3091…` and audit `3c3c8ba4…` (`build_id: becba8ae04ff6e98ad81b977fc5d6f76ec183650279e34c1243f5f02013e7b84`, `11,925` indexed cases: `5,000` NTA, `5,000` YTA, `1,112` NAH, `813` ESH; `144` historical development IDs excluded from retrieval).
  - **CLF-01 Overlap Filtering (`prepare_classifier_data.py`):** Re-verified Scruples against manifest `3d9a3091…`, rejecting `50` overlapping records (`37` train, `9` validation, `4` test) and exporting `29,875` clean rows (`24,901` train / `2,485` validation / `2,489` test).
