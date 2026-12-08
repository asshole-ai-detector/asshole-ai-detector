# CLF-02 — Initial RoBERTa Training Experiments

## Objective

Establish a reproducible fine-tuning pipeline for a five-class RoBERTa classifier predicting NTA, YTA, ESH, NAH and INFO.

The experiments evaluate initial training behavior and investigate the impact of class imbalance. Probability calibration and final model optimization are outside the scope of this milestone.

## Dataset

The dataset was prepared using the CLF-01 Scruples preprocessing pipeline.

| Partition | Examples |
|---|---:|
| Training | 24,901 |
| Validation | 2,485 |
| Test (unused) | 2,489 |

The prepared dataset was verified using the CLF-01 manifest loader. Exact overlaps with the protected AITA Golden/development partitions were excluded (50 records). Semantic overlap was not certified.

The training distribution is heavily imbalanced, with 17,027 NTA examples and only 149 INFO examples.

## Metrics and checkpoint selection

Following Milestone 2 Section 4.5, **macro-F1 is defined over the four moral verdicts** (NTA, YTA, ESH, NAH):
INFO is an internal clarification signal, not a final verdict. INFO examples still count as errors for the moral
class they are confused with. Every epoch now logs:

- `val_macro_f1_moral`: 4-class moral-verdict macro-F1, **used for checkpoint selection** (default
  `--selection-metric val_macro_f1_moral`);
- `val_macro_f1_all`: 5-class macro-F1, including INFO;
- per-class precision, recall, F1, support and prediction counts, plus the 5×5 confusion matrix.

The two experiments below were run before this change, so they selected checkpoints on the 5-class macro-F1
(reported as "Macro-F1"). Their 4-class values are recomputed from the per-class F1 scores where available.

## Sequence length

Both experiments used `--max-length 256`, while the Milestone 2 / `configs/default.yaml` limit is 512 tokens.
_Reason (to confirm by the person who ran the experiments): shorter sequences keep each epoch within the Colab T4
time and memory budget for these first runs._

Caveat: RoBERTa keeps only the first 256 tokens, so the end of longer stories (often where the conflict is
resolved) is cut. AITA posts are around 500 tokens on average, so this affects most posts at evaluation and
inference time and may explain part of the weak minority-class results. Final training should use 512 tokens,
and `classify_verdict` must use the same value as training (it is saved in `training_metadata.json`).

## Commands

Data preparation (CLF-01), with the AITA Golden/development overlap check:

```sh
uv run --group data python scripts/prepare_classifier_data.py \
  --aita-prepared-dir artifacts/data-combined-v2 --output-dir artifacts/clf-01-scruples-v1
```

Experiment 1 (natural sampling) and Experiment 2 (inverse-square-root sampling):

```sh
uv run --group classifier python scripts/train_classifier.py \
  --prepared-data-dir artifacts/clf-01-scruples-v1 --output-dir artifacts/classifier/exp1-natural \
  --epochs 1 --max-length 256 --batch-size 8 --learning-rate 2e-5 --seed 42 --sampling natural

uv run --group classifier python scripts/train_classifier.py \
  --prepared-data-dir artifacts/clf-01-scruples-v1 --output-dir artifacts/classifier/exp2-inverse-sqrt \
  --epochs 2 --max-length 256 --batch-size 8 --learning-rate 2e-5 --seed 42 --sampling inverse-sqrt
```

On Windows PowerShell, write each command on one line. `notebooks/train_classifier.ipynb` runs the same steps on
Colab. The script refuses a non-empty output folder, and it stops if the CLF-01 data was prepared without the
AITA overlap check, unless `--allow-unchecked-aita-overlap` is given.

## Experiment 1 — Natural Sampling Baseline

- Model: `roberta-base`
- Epochs: 1
- Learning rate: `2e-5`
- Batch size: 8
- Maximum sequence length: 256
- Seed: 42
- Sampling: natural distribution
- Device: CUDA GPU

### Results

| Metric | Value |
|---|---:|
| Training loss | 0.9228 |
| Validation loss | 0.8855 |
| Validation accuracy | 0.6942 |
| Validation macro-F1 (5 classes) | 0.1639 |
| Validation macro-F1 (4 moral classes) | 0.2049 |

All 2,485 validation examples were predicted as NTA.

This baseline effectively learned the majority-class prediction strategy and failed to distinguish the remaining four classes.

## Experiment 2 — Inverse-Square-Root Balanced Sampling

The second experiment used `WeightedRandomSampler`, with replacement and sample weights proportional to the inverse square root of each training class frequency.

The model was initialized again from `roberta-base`.

Configuration:

- Epochs: 2
- Learning rate: `2e-5`
- Batch size: 8
- Maximum sequence length: 256
- Seed: 42
- Sampling: inverse square root of class frequency
- Device: CUDA GPU

### Results

| Epoch | Train loss | Validation loss | Accuracy | Macro-F1 (5 classes) | Macro-F1 (4 moral) |
|---|---:|---:|---:|---:|---:|
| 1 | 1.1802 | 1.0371 | 0.5791 | **0.3041** | 0.3613 |
| 2 | 0.8417 | 1.0674 | 0.5734 | 0.2822 | not available |

The checkpoint from epoch 1 was selected because it achieved the highest 5-class validation macro-F1. The
4-class value for epoch 2 cannot be recomputed, because per-class metrics and validation outputs were not saved
in this run; a rerun with the current script would also show whether the moral-verdict metric picks the same epoch.

### Per-Class Metrics — Best Checkpoint

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| NTA | 0.7479 | 0.7258 | 0.7367 |
| YTA | 0.2846 | 0.1678 | 0.2111 |
| ESH | 0.2667 | 0.1633 | 0.2025 |
| NAH | 0.2254 | 0.4267 | 0.2949 |
| INFO | 0.0417 | 0.3750 | 0.0750 |

The model produced predictions for all five classes. Macro-F1 increased from 0.1639 to 0.3041, while accuracy decreased from 0.6942 to 0.5791.

The comparison is preliminary because the baseline and balanced experiments used different numbers of training epochs. It does not isolate the causal effect of sampling.

INFO remains particularly challenging due to its very small representation in both training and validation data.

## Checkpoints and Reproducibility

Both experiments saved:

- Model weights and tokenizer
- Canonical five-class label mapping
- Training configuration and metadata
- Per-epoch training and validation results

With the current script, each run folder also contains:

- `history.json`: written after every epoch (a Colab disconnect keeps finished epochs), with both macro-F1
  scores, per-class metrics, the confusion matrix and which epoch was selected;
- `validation_outputs/epoch_N.jsonl`: label, prediction and the five logits for every validation example, so
  metrics can be recomputed without rerunning the model (Milestone 2 Section 6);
- `best/training_metadata.json`: also records the CLF-01 `prepared_manifest_id` and its `aita_overlap` status.
  The best checkpoint is written to a fresh folder and then swapped in, so no stale files remain.

Checkpoints were successfully reloaded, and the model configuration reported five output classes.

Large checkpoints and private dataset artifacts remain excluded from Git. The model outputs are uncalibrated.

## Conclusions

The CLF-02 training pipeline successfully initialized and fine-tuned RoBERTa, validated on prepared Scruples data, recorded metrics, and saved reloadable checkpoints.

The natural baseline collapsed to the majority class. Inverse-square-root sampling improved macro-F1 and produced predictions across all five classes, but minority-class performance remains limited.

Further work includes controlled hyperparameter comparisons, alternative imbalance strategies, probability calibration and evaluation on an appropriate AITA development set. The Golden Dataset must remain excluded from training and model selection.
