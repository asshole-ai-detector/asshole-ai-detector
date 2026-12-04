# CLF-01 — Scruples preparation for the five-class verdict classifier

## Scope and pinned source

CLF-01 prepares **Scruples ANECDOTES**, not Scruples dilemmas, as supervised training data for the five-class RoBERTa classifier in CLF-02. It does **not** train or calibrate RoBERTa, determine final AITA Golden labels, or use AITA Golden/development examples as classifier training inputs.

- **Dataset:** [`tasksource/scruples`](https://huggingface.co/datasets/tasksource/scruples)
- **Pinned dataset revision:** `3d8d825514313041584e63c56edc7f87ca1a5a93`
- **Source files and exported partitions:** `train.scruples-anecdotes.jsonl` → `train`; `dev.scruples-anecdotes.jsonl` → `validation`; `test.scruples-anecdotes.jsonl` → `test`
- **Input fields used:** `id`, `post_id`, `title`, `text`, `label`, `label_scores`. Other source fields, including any binary labels, are not used as five-class targets.

The dataset includes five source label categories and corresponding vote counts in `label_scores`. The source's documentation does not guarantee that every record is valid; the rules below are the project's explicit preprocessing policy. A full-data preprocessing run has now produced the aggregate results documented below. Those results are separate from manual review of representative source examples.

## Scruples → classifier labels

| Source `label` | RoBERTa class | Integer ID |
| --- | --- | ---: |
| `OTHER` | `NTA` | 0 |
| `AUTHOR` | `YTA` | 1 |
| `EVERYBODY` | `ESH` | 2 |
| `NOBODY` | `NAH` | 3 |
| `INFO` | `INFO` | 4 |

These IDs match `classifier.labels` in `configs/default.yaml` and the shared `ClassifierLabel` contract. `INFO` represents a need for clarification and **is not a final moral verdict**.

A row's source `label` is accepted only when its `label_scores` contain a **unique highest-scoring category with at least one vote**, and that category agrees with the source label. The adapter rejects and reports missing/unsupported labels, missing IDs or title/body, invalid or missing scores, zero votes, ties for first, and label/score disagreements. It does not break ties arbitrarily, map binary `RIGHT/WRONG` labels to five classes, or apply DATA-03's 70% AITA consensus threshold. The source votes are retained in the exported records for inspection.

The mapping reflects community judgments about a story's narrator, not verified objective moral truth. CLF-02 must evaluate whether this correspondence transfers adequately to AITA stories.

## Running CLF-01

Use Python 3.12+ from the repository root. First apply the two CLF-01 leakage fixes and run the relevant tests (see **Verification and remaining work**). Then generate the classifier artifacts:

```bash
uv sync --group data
uv run --group data python scripts/prepare_classifier_data.py \
  --output-dir artifacts/clf-01-scruples-v1 \
  --aita-prepared-dir artifacts/data-combined-v1
```

The `data-combined-v1` path above is the existing AITA export used for the reported run. Substitute the path of a different **verified** DATA-05 combined-stratified export if necessary; the directory name alone does not establish its contents. In Windows PowerShell, enter the Python command on one line or use PowerShell backticks instead of `\` for continuation.

`--aita-prepared-dir` is optional at the CLI level, but **required for the project's final cross-dataset leakage review**. It loads the AITA DATA-05 export with strict validation and protects its Golden candidate pool and development partition. It does **not** add AITA records to Scruples training. If omitted, the report marks AITA overlap as `not_checked`.

Cross-dataset exclusions must cover:

1. **Protected post IDs:** remove Scruples records with an ID matching an AITA Golden/development record.
2. **Normalized exact-text overlaps:** compare `title + "\n" + text` on both sides using DATA-02's `normalize_text()` before hashing. This removes URL/mention formatting differences that the Scruples-only fingerprint would miss.
3. **Copies of protected-ID records:** collect fingerprints of all Scruples records whose IDs are protected *before* filtering any partition, so copies under different IDs are excluded regardless of processing order.

These safeguards are distinct from Scruples-internal deduplication. They address exact normalized overlaps, **not** semantic near-duplicates or paraphrases. The report's `checked_exact_ids_and_text` status records that the overlap-check inputs were supplied; it does not, by itself, prove every regression test passed. If the reported artifacts were built before either leakage fix, regenerate them and update the counts below to match the corrected run.

The output directory must be absent or empty. Use a new directory for re-runs; do not mix source revisions, label policies or manifests. The first download of the pinned Hugging Face source requires internet access unless cached.

## Artifacts (Git-ignored)

| Output file | Purpose |
| --- | --- |
| `classifier_train.jsonl` | Prepared classifier-training examples |
| `classifier_validation.jsonl` | Prepared validation examples (upstream `dev`) |
| `classifier_test.jsonl` | Held-out Scruples test examples, not training data |
| `preprocessing_report.json` | Input/accepted/rejected counts, class counts, rejection reasons, warnings, overlap-check status and source-label policy |
| `classifier_manifest.json` | Pinned revision, label ordering, per-split SHA-256 digests, report digest, tokenizer limit and reproducibility ID |

Each JSONL record contains `source_id`, `post_id`, `text`, `source_split`, `source_label`, `label_scores`, `label`, and `label_id`. The model input is `title + "\n" + text`, with HTML entities decoded and **original Scruples casing preserved**. Full story texts are not written to the aggregate report or manifest.

The original Scruples partitions are **preserved**, never pooled and resampled. Within Scruples, exact duplicate `source_id`, `post_id`, or casefolded/whitespace-normalized story text is removed with priority `test` > `validation` > `train`: only the highest-priority occurrence is retained. The source row order does not determine the result. This protects Scruples validation/test from exact overlap with training, but it does not establish semantic independence.

CLF-01 does not invent or oversample `INFO` records. A missing INFO class would generate a training warning; severe imbalance can exist even when the class is present.

## Real-data preprocessing results

The following values come from the supplied **full-data `preprocessing_report.json`** for pinned revision `3d8d825514313041584e63c56edc7f87ca1a5a93`. They are aggregate observations for that run, not synthetic test counts or a manual row-by-row annotation audit.

### Dataset sizes and accepted class distributions

| Partition | Input | Accepted | Rejected | NTA | YTA | ESH | NAH | INFO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 27,766 | 24,901 | 2,865 | 17,027 | 4,802 | 857 | 2,066 | 149 |
| Validation | 2,500 | 2,485 | 15 | 1,725 | 429 | 98 | 225 | 8 |
| Test | 2,500 | 2,489 | 11 | 1,685 | 503 | 82 | 199 | 20 |
| **Total** | **32,766** | **29,875** | **2,891** | **20,437** | **5,734** | **1,037** | **2,490** | **177** |

**29,875 of 32,766 records were accepted (approximately 91.2%); 2,891 were rejected (8.8%).** All five classes are present in every accepted partition. The original source train/validation/test assignment was retained for surviving records.

### Rejection reasons

| Reason | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| `ambiguous_tie` | 2,803 | 4 | 3 | 2,810 |
| `aita_heldout_or_development_overlap` | 37 | 9 | 4 | 50 |
| `missing_text` | 24 | 1 | 4 | 29 |
| `duplicate_text` | 1 | 1 | 0 | 2 |
| **Total** | **2,865** | **15** | **11** | **2,891** |

Most rejections (2,810 of 2,891, approximately 97.2%) resulted from ties in the source votes. These records were discarded rather than assigned arbitrary labels. No other rejection category appeared in the supplied report; that does not remove the need to test the code paths for other malformed input types.

### AITA overlap verification

The run reports:

- **Status:** `checked_exact_ids_and_text`
- **AITA manifest ID:** `5506faef3debe7fa2d49f26b31b3e886c396727118a8bb2bce124f3de89c1c8e`
- **Records excluded due to AITA protected-set overlap:** 50 (37 train, 9 validation, 4 test)
- **Warnings:** none (`[]`)

This confirms that a verified AITA manifest was associated with the reported cross-dataset check. It does **not** certify semantic/paraphrase isolation, and the report itself does not establish whether the two later leakage-fix regressions were included in the run. Re-run preprocessing if necessary after the fixes are applied.

### Class imbalance and implications for CLF-02

NTA makes up **17,027/24,901 training records (68.4%)**, while INFO contributes **149/24,901 (0.6%)**. ESH (857) and NAH (2,066) are also substantially smaller than NTA; the validation partition contains only **eight INFO** examples.

The five-class mapping is therefore structurally supported, but the dataset is **strongly imbalanced**, especially for INFO. CLF-02 should report per-class precision/recall/F1, macro-F1 and a confusion matrix; evaluate a defensible imbalance-handling strategy using development data; and avoid treating overall accuracy as sufficient evidence that INFO works well. Do not select training strategies or thresholds using the frozen AITA Golden Dataset.

## RoBERTa preparation and CLF-02 handoff

The input limit is **512 tokens, not words or characters**. CLF-01 exports the entire normalized story; CLF-02 must apply the actual `roberta-base` tokenizer with `truncation=True, max_length=512`, including special tokens. There is no hardcoded character/word truncation during data export.

```python
from pathlib import Path
from transformers import AutoTokenizer
from asshole_ai_detector.classifier.data import (
    load_classifier_records,
    tokenize_for_roberta,
)

records = load_classifier_records(Path("artifacts/clf-01-scruples-v1"), "train")
tokenizer = AutoTokenizer.from_pretrained("roberta-base")
model_input = tokenize_for_roberta(records[0], tokenizer)
# {'input_ids': [...], 'attention_mask': [...], 'labels': 0..4}
```

The `transformers` dependency is required by CLF-02, not for CLF-01's synthetic unit tests or export. `load_classifier_records` verifies stored SHA-256 digests and the label/tokenization contract before returning records.

**Casing/domain shift:** Scruples examples retain original casing, while prepared AITA stories are lowercased by DATA-02. Because `roberta-base` is case-sensitive, classifier-only evaluation on AITA will see a different input distribution. CLF-02 should compare and document a consistent preprocessing strategy (e.g., original case versus lowercased or mixed-case training) on development data, then freeze it before Golden evaluation. CLF-01 should not silently lowercase the exported training data without an agreed decision.

## Verification and remaining work

Run the focused tests and lint checks after applying the two leakage fixes:

```bash
uv run pytest tests/unit/test_classifier_data.py -v
uv run ruff check src/asshole_ai_detector/classifier/data.py \
  scripts/prepare_classifier_data.py tests/unit/test_classifier_data.py
```

Check that tests specifically cover DATA-02-equivalent URL/mention normalization, duplicates of protected post IDs under different IDs, and order-independent exclusions across Scruples partitions. Before treating CLF-01 as fully complete, also:

1. Confirm that the real-data report was generated **after** both leakage fixes; otherwise rerun into a fresh output directory and update the tables.
2. Inspect `classifier_manifest.json` for the expected source revision, label IDs, split digests and the recorded AITA overlap context. The supplied data so far is the preprocessing report, not this manifest.
3. Manually inspect representative accepted and rejected Scruples examples to corroborate the label/score mapping and rejection reasons. Aggregate counts alone do not constitute manual inspection.
4. Review the class imbalance, especially INFO, with the CLF-02 owner before starting training. Decide any normalization or imbalance mitigation using development evidence only.
5. Record the final pytest/Ruff results in PR #39. The supplied report shows `warnings: []` for preprocessing, but it does **not** independently certify those code checks.

**Scope boundary:** RoBERTa fine-tuning, calibration, INFO threshold tuning and classifier-only AITA evaluation belong to CLF-02, not CLF-01.

## References

- [Scruples dataset — tasksource/scruples](https://huggingface.co/datasets/tasksource/scruples)
- [Original SCRUPLES paper](https://arxiv.org/abs/2008.09094)
- `docs/architecture/technical-specifications.md`
- [Issue #21 — CLF-01](https://github.com/asshole-ai-detector/asshole-ai-detector/issues/21)
- [Pull request #39](https://github.com/asshole-ai-detector/asshole-ai-detector/pull/39)
