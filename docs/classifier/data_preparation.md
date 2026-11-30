# CLF-01 — Scruples preparation for the five-class verdict classifier

## Scope and pinned source

This module prepares **Scruples ANECDOTES**, not Scruples dilemmas, for CLF-02.
It does **not** train RoBERTa, calibrate probabilities, or supply a final AITA Golden label.

- Source: [`tasksource/scruples`](https://huggingface.co/datasets/tasksource/scruples)
- Pinned dataset commit: `3d8d825514313041584e63c56edc7f87ca1a5a93`
- Explicit input files: `train.scruples-anecdotes.jsonl` → `train`,
  `dev.scruples-anecdotes.jsonl` → `validation`, and
  `test.scruples-anecdotes.jsonl` → `test`.
- Source fields observed in the dataset viewer: `id`, `post_id`, `title`,
  `text`, `label`, `label_scores`, plus `action`, `post_type` and binary labels.
  This implementation uses only the first six fields; the binary label is **not**
  a five-way target.

The dataset viewer exposes five source labels and an accompanying five-way
`label_scores` dictionary. The README on the selected source is effectively
empty; the rules below are our documented *preprocessing choices*, not
upstream guarantees about every row. The real dataset must be run through
this adapter and its generated report reviewed before training.

## Scruples → classifier labels

| Source `label` | RoBERTa class | Integer ID |
| --- | --- | ---: |
| `OTHER` | `NTA` | 0 |
| `AUTHOR` | `YTA` | 1 |
| `EVERYBODY` | `ESH` | 2 |
| `NOBODY` | `NAH` | 3 |
| `INFO` | `INFO` | 4 |

These IDs exactly follow `classifier.labels` in `configs/default.yaml` and the
shared `ClassifierLabel` contract. `INFO` remains an internal clarification
class and **is not a final moral verdict**.

For supervised training, CLF-01 uses the source `label` **only when its
`label_scores` identify a unique winning category with at least one vote**.
The adapter rejects and reports source rows with a missing/unsupported label,
missing title/body/IDs, missing/invalid vote scores, zero votes, ties for first,
or a source label that disagrees with the highest score. It does not silently
break ties, translate the binary `RIGHT/WRONG` label, or apply DATA-03's 70%
AITA consensus threshold. The source votes are preserved in exported records
for later inspection.

Scruples' `OTHER`/`NOBODY`/`AUTHOR` categories reflect judgments of the
original Reddit narrator; they are mapped by the architecture's proposed
five-class correspondence. These are **community opinions**, not verified
objective morality. Review the real rejection counts and the INFO-class
frequency before finalizing training.

## Running CLF-01

Use Python 3.12+ from the repository root:

```bash
uv sync --group data
uv run --group data python scripts/prepare_classifier_data.py \
  --output-dir artifacts/clf-01-scruples-v1 \
  --aita-prepared-dir artifacts/data-combined-v2
```

In Windows PowerShell, put the Python command on **one line**, or use
PowerShell backticks instead of `\` to continue a command.

`--aita-prepared-dir` is optional, but **recommended and required for our
final leakage-review workflow**: it loads the DATA-05 export with strict
validation and excludes Scruples posts whose `post_id` or normalized exact
`title + text` matches the AITA Golden/development partitions. The AITA split
manifest ID and the exclusion count are recorded. Exact-text comparison
cannot guarantee that all paraphrased or re-posted AITA stories are removed.
If the option is omitted, the report explicitly says AITA overlap was **not
checked**. No AITA data is loaded for training.

The output directory must be empty or absent. Use a new directory for re-runs;
never mix multiple source revisions, label policies, or dataset manifests.
The CLI obtains all three source files through Hugging Face Datasets at the
pinned commit. Internet access is needed for the first download unless the
files are already cached.

## Artifacts (Git-ignored)

| Output file | Purpose |
| --- | --- |
| `classifier_train.jsonl` | Prepared training examples |
| `classifier_validation.jsonl` | Prepared validation examples (original `dev`) |
| `classifier_test.jsonl` | Held-out source test examples (not training) |
| `preprocessing_report.json` | Raw/accepted/rejected counts, class distribution, rejection reasons, overlap status, label policy |
| `classifier_manifest.json` | Dataset revision, label order, split content SHA-256, report SHA-256, tokenizer limit, reproducibility ID |

Each JSONL line contains `source_id`, `post_id`, `text`, `source_split`,
`source_label`, `label_scores`, `label`, and `label_id`. The model input is
`title + "\n" + text` with HTML entities decoded and case preserved.
No story texts are included in the aggregate report/manifest.

The original Scruples partitions are **never reshuffled or merged**.
For exact duplicate `source_id`, `post_id`, or normalized story text,
priority is `test` > `validation` > `train`: only the lower-priority duplicate
is removed, with its rejection reason counted. This protects the source-held-out
splits from training overlap. The original source row order does not affect
outputs. These checks cover exact duplicate text and IDs, not semantic
near-duplicates; use a separate semantic audit if that matters for final
claims about independence.

`INFO` may be uncommon. CLF-01 does not invent or oversample INFO rows.
If the training split contains no INFO examples, the report emits a warning;
CLF-02 must resolve the five-class training strategy rather than silently
claiming the model was trained for that class.

## RoBERTa preparation and CLF-02 handoff

The **512 limit is in tokens, not words or characters**. CLF-01 preserves the
entire normalized story in JSONL; **CLF-02** must apply the *actual*
`roberta-base` tokenizer with `truncation=True, max_length=512`, allowing for
special tokens. No hardcoded character/word truncation is performed.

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

The `transformers` dependency is needed by CLF-02, **not** the CLF-01 data
preparation tests or its export. `load_classifier_records` checks stored
SHA-256 digests and the label/tokenization contract before returning records.

## Verifications and remaining work

```bash
uv run pytest tests/unit/test_classifier_data.py -v
uv run ruff check src/asshole_ai_detector/classifier/data.py \
  scripts/prepare_classifier_data.py tests/unit/test_classifier_data.py
```

On an actual run, review:

1. `preprocessing_report.json`: class counts for train/validation/test, INFO
   availability, ambiguous ties and source-label mismatches, and exact duplicates.
2. AITA overlap status: the target AITA manifest ID, or `not_checked` if no
   verified DATA-05 export was provided.
3. All five label IDs and the source revision in `classifier_manifest.json`.
4. A sample of accepted and rejected source records manually to validate the
   mapping and any disputed source-label interpretation.

**Actual dataset class counts and rejection counts are not included here**:
this implementation was verified using synthetic Scruples-shaped fixtures,
but the complete 75 MB Hugging Face source could not be downloaded in the
artifact-build environment. They will be produced when you run the CLI.
Do not mark the real-data acceptance criteria complete until reviewing the
report. CLF-02 training/calibration is a separate task.

References: [tasksource/scruples](https://huggingface.co/datasets/tasksource/scruples),
[original SCRUPLES paper](https://arxiv.org/abs/2008.09094),
`docs/architecture/technical-specifications.md` and issue #21.
