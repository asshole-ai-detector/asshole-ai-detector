# CLF-03 — Finalizing, Calibrating, and Evaluating the RoBERTa Verdict Classifier

## Scope

CLF-03 extends the CLF-02 five-class RoBERTa-base pipeline (`NTA`, `YTA`, `ESH`, `NAH`, `INFO`) with:

1. **Controlled 512-token training (`configs/default.yaml`):** `tokenizer_max_length: 512`, AdamW weight decay (`0.01`), linear LR warmup + decay (`warmup_ratio: 0.1`), gradient clipping (`max_grad_norm: 1.0`), and configurable imbalance handling (`--sampling natural|inverse-sqrt` and `--loss-weighting none|inverse-sqrt|inverse-freq`), selecting the best checkpoint on 4-class moral macro-F1 (`val_macro_f1_moral`).
2. **AITA development-set evaluation & domain-shift diagnostics (`classifier/evaluation.py`, `scripts/evaluate_classifier.py`):** Evaluates strictly on the AITA **development** partition (verifying zero overlap with the Golden `held_out` pool), measuring 4-class moral accuracy, 4-class moral macro-F1, per-class precision/recall/F1, 5×5 confusion matrix, 512-token truncation rate, and `INFO` probability distribution.
3. **Post-hoc temperature scaling (`classifier/calibration.py`):** Fits a single scalar temperature $T > 0$ minimizing negative log-likelihood (NLL) strictly on stratified AITA development consensus logits (never Golden data), evaluates NLL, multi-class Brier score, and Expected Calibration Error (ECE) with reliability bins before vs. after calibration, persists checksum-verified `calibration.json`, and flips `probabilities_calibrated: true` in `training_metadata.json` only after on-disk verification.
4. **Schema-validated `classify_verdict` inference service (`classifier/predict.py`):** Validates inputs against `ClassifyVerdictInput` and outputs against `ClassifyVerdictOutput` (`ContractModel`), enforcing calibrated checkpoints by default (`require_calibrated=True`).

## Contract & Architecture Invariants

- **Five-class probabilities (`NTA`, `YTA`, `ESH`, `NAH`, `INFO`):** `ClassifyVerdictOutput.probabilities` sums to `1.0` across all five classes. Exact probability ties break deterministically in canonical `CLASSIFIER_LABELS` order (`NTA > YTA > ESH > NAH > INFO`).
- **`top_two_margin` and `entropy` (ARCH-02 §3):**
  - `top_two_margin` is computed strictly over **all five classes** (including `INFO`): `sorted_probs[0] - sorted_probs[1]`.
  - `entropy` is unnormalized natural-log Shannon entropy: $-\sum_{k} p_k \ln(p_k)$.
- **`INFO` is internal only:** `INFO` is strictly an internal clarification signal and is never returned as a final user-facing moral verdict.
- **High-`INFO` top-two interaction (Week 11 handoff):** Because `ClassifyVerdictOutput.top_two_margin` includes `INFO`, when `INFO` ranks 1st or 2nd, `top_two_margin` does not equal the margin between the two leading moral verdicts. `classifier.predict.moral_verdict_margin(output)` exposes `(top_moral, second_moral, moral_margin)` over `{NTA, YTA, ESH, NAH}` without altering `ClassifyVerdictOutput.top_two_margin`, and `scripts/evaluate_classifier.py` logs `info_top_two_margin_interaction` on AITA development stories so Week 11 `assess_verdict_uncertainty` can handle high-`INFO` cases cleanly.
- **Threshold freeze policy:** `classifier.t_info` remains `null` in `configs/default.yaml` until all uncertainty thresholds (`t_info`, `m_low`, `m_high`, `disagreement_threshold`) are jointly tuned on development data and frozen in Week 12.

## How to Run

### 1. Environment

```sh
uv sync --frozen --group classifier --group data
```

### 2. Controlled 512-Token Training Experiments (Scruples CLF-01)

Use the CLF-01 export verified against the finalized RAG-04 semantic AITA manifest (`3d9a3091…`, `aita_overlap.status == "checked_exact_ids_and_text"`). `scripts/train_classifier.py` reads defaults from `configs/default.yaml` (`roberta-base`, `max_length=512`, `lr=2e-5`, `batch_size=8`, `epochs=3`, `weight_decay=0.01`, `warmup_ratio=0.1`, `max_grad_norm=1.0`, `selection_metric=val_macro_f1_moral`) and refuses unchecked overlap or non-empty output directories.

```sh
# Candidate A: inverse-sqrt sampling + warmup/decay + grad clipping (512 tokens)
uv run --no-sync python scripts/train_classifier.py \
  --prepared-data-dir artifacts/clf-01-scruples-v1 \
  --output-dir artifacts/classifier/clf03-512-inv-sqrt-sampling \
  --sampling inverse-sqrt --loss-weighting none

# Candidate B: natural sampling + inverse-sqrt class-weighted loss (512 tokens)
uv run --no-sync python scripts/train_classifier.py \
  --prepared-data-dir artifacts/clf-01-scruples-v1 \
  --output-dir artifacts/classifier/clf03-512-weighted-loss \
  --sampling natural --loss-weighting inverse-sqrt
```

### 3. AITA Development Evaluation & Temperature Calibration

Evaluates strictly on `artifacts/data-semantic/development.jsonl` (asserting zero Golden overlap), caches private logits/predictions (post IDs and scores only, no story text) to `--output-dir`, fits temperature scaling on a stratified 50% development consensus fold, verifies before/after calibration on the held-out 50% development consensus fold, and (with `--save-calibration`) writes `calibration.json` and flips `probabilities_calibrated: true` on the selected checkpoint:

```sh
uv run --no-sync python scripts/evaluate_classifier.py \
  --checkpoint-dir artifacts/classifier/clf03-512-inv-sqrt-sampling/best \
  --aita-prepared-dir artifacts/data-semantic \
  --output-dir artifacts/classifier/clf03-dev-eval-v1 \
  --fit-fraction 0.5 \
  --save-calibration
```

On Colab (T4 GPU), run `notebooks/clf03_train_and_calibrate.ipynb`.

### 4. Loading the Calibrated `classify_verdict` Service

```python
from pathlib import Path
from asshole_ai_detector.classifier.predict import load_classifier_service

service = load_classifier_service(
    Path("artifacts/classifier/clf03-512-inv-sqrt-sampling/best"),
    require_calibrated=True,  # fails closed if calibration.json is missing or unverified
)
result = service.classify_verdict({"neutralized_scenario": "..."})
```

## Domain-Shift Considerations (Scruples → AITA Development)

1. **Casing shift:** CLF-01 Scruples preserves original Reddit casing (to keep proper nouns and emphasis cues intact for cased `roberta-base`), whereas DATA-02 lowercases AITA submissions. Measuring performance on AITA development posts quantifies this shift directly before Week 10–12 integration.
2. **Sequence length (512 tokens):** CLF-02 baseline experiments truncated at 256 tokens; CLF-03 restores the configured 512-token limit and logs the exact share of AITA development stories exceeding 512 tokens (`token_length_stats`).
3. **Class distribution & `INFO`:** Scruples `INFO` represents ~0.6% of training rows (`149 / 24,901`), while AITA development consensus labels cover only the four moral classes (`NTA`, `YTA`, `ESH`, `NAH`) plus `DISPUTED`. Monitoring `p(INFO)` separately on consensus vs. disputed development cases guides Week 12 joint tuning of `t_info`.

## Experiment & Calibration Results (Colab T4)

> **Status:** Code, calibration pipeline, `classify_verdict` service, Colab notebook, and offline unit tests are complete. Run `notebooks/clf03_train_and_calibrate.ipynb` on a Colab T4 GPU with `artifacts/clf-01-scruples-v1` and `artifacts/data-semantic` (`manifest 3d9a3091…`) and record the measured metrics below before finalizing checkpoint selection.

### Scruples 512-Token Validation Comparison

| Run | Sampling | Loss Weighting | Max Len | Epochs | Best Epoch | Val Accuracy | Val Macro-F1 (4 moral) | Val Macro-F1 (5 class) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clf03-512-inv-sqrt-sampling` | `inverse-sqrt` | `none` | 512 | 3 | _pending GPU run_ | _pending_ | _pending_ | _pending_ |
| `clf03-512-weighted-loss` | `natural` | `inverse-sqrt` | 512 | 3 | _pending GPU run_ | _pending_ | _pending_ | _pending_ |

### AITA Development Evaluation & Calibration (Manifest `3d9a3091…`)

| Metric | Uncalibrated ($T = 1.0$) | Calibrated ($T = \text{fitted}$) |
| --- | ---: | ---: |
| Consensus dev accuracy (5-class argmax) | _pending GPU run_ | _unchanged by scaling_ |
| Consensus dev 4-class moral macro-F1 | _pending GPU run_ | _unchanged by scaling_ |
| Held-out dev calibration fold NLL | _pending GPU run_ | _pending GPU run_ |
| Held-out dev calibration fold Brier score | _pending GPU run_ | _pending GPU run_ |
| Held-out dev calibration fold ECE (10 bins) | _pending GPU run_ | _pending GPU run_ |
| Dev stories truncated (> 512 tokens) | _pending GPU run_ | — |
| `INFO` in top-2 count (consensus / disputed) | _pending GPU run_ | _pending GPU run_ |

## Tests

```sh
uv run --no-sync pytest \
  tests/unit/test_classifier_training.py \
  tests/unit/test_train_classifier_script.py \
  tests/unit/test_classifier_calibration.py \
  tests/unit/test_classifier_predict.py \
  tests/unit/test_classifier_evaluation.py -v
uv run --no-sync ruff check .
```
