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
| Validation macro-F1 | 0.1639 |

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

| Epoch | Train loss | Validation loss | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| 1 | 1.1802 | 1.0371 | 0.5791 | **0.3041** |
| 2 | 0.8417 | 1.0674 | 0.5734 | 0.2822 |

The checkpoint from epoch 1 was selected because it achieved the highest validation macro-F1.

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

Checkpoints were successfully reloaded, and the model configuration reported five output classes.

Large checkpoints and private dataset artifacts remain excluded from Git. The model outputs are uncalibrated.

## Conclusions

The CLF-02 training pipeline successfully initialized and fine-tuned RoBERTa, validated on prepared Scruples data, recorded metrics, and saved reloadable checkpoints.

The natural baseline collapsed to the majority class. Inverse-square-root sampling improved macro-F1 and produced predictions across all five classes, but minority-class performance remains limited.

Further work includes controlled hyperparameter comparisons, alternative imbalance strategies, probability calibration and evaluation on an appropriate AITA development set. The Golden Dataset must remain excluded from training and model selection.