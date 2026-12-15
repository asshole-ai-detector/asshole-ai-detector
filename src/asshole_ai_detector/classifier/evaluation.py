"""AITA development-set evaluation, domain-shift, and calibration analysis (CLF-03).

Evaluates a fine-tuned five-class RoBERTa checkpoint strictly on the AITA
**development** partition (never Golden / ``held_out``), computes 4-class moral
metrics, fits temperature scaling on development consensus logits, and measures
``INFO`` score behaviour and moral-margin interactions for Week 11 uncertainty rules.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from random import Random
from typing import Any

from asshole_ai_detector.classifier.calibration import (
    DEFAULT_NUM_BINS,
    CalibrationParameters,
    build_calibration_parameters,
    evaluate_calibration,
    fit_temperature,
)
from asshole_ai_detector.classifier.data import aita_text_fingerprint
from asshole_ai_detector.classifier.predict import (
    logits_to_classify_verdict_output,
    moral_verdict_margin,
)
from asshole_ai_detector.classifier.training import (
    LABEL2ID,
    MORAL_CLASS_IDS,
    confusion_matrix,
    macro_f1,
    per_class_metrics,
)
from asshole_ai_detector.data.pipeline import PreparedData
from asshole_ai_detector.schemas.case import VERDICTS, AITACase
from asshole_ai_detector.schemas.tools import ClassifyVerdictOutput

DEFAULT_CANDIDATE_T_INFO = (0.10, 0.20, 0.30, 0.40, 0.50)
REQUIRED_AITA_OVERLAP_STATUS = "checked_exact_ids_and_text"


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("Cannot compute percentile of empty sequence")
    ordered = sorted(float(v) for v in values)
    pos = (len(ordered) - 1) * q / 100.0
    lower = math.floor(pos)
    upper = math.ceil(pos)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (pos - lower)


def development_input_text(case: AITACase) -> str:
    """Format an AITA submission identically to CLF-01 / RAG-01 (title + newline + text)."""
    return f"{case.title}\n{case.text}"


def extract_development_cases(prepared: PreparedData) -> list[AITACase]:
    """Return sorted AITA development cases after verifying zero Golden overlap."""
    development = list(prepared.splits.development)
    if not development:
        raise ValueError("Prepared export has an empty development partition")
    dev_ids = {case.post_id for case in development}
    if len(dev_ids) != len(development):
        raise ValueError("Duplicate post IDs found in development partition")
    held_out_ids = set(prepared.splits.manifest.held_out_ids)
    overlap = dev_ids & held_out_ids
    if overlap:
        raise ValueError(
            f"Development partition overlaps Golden held_out pool ({len(overlap)} IDs)"
        )
    return sorted(development, key=lambda case: case.post_id)


def verify_checkpoint_development_provenance(
    checkpoint_metadata: Mapping[str, Any],
    *,
    development_manifest_id: str,
    development_cases: Sequence[AITACase] | None = None,
    training_aita_prepared: PreparedData | None = None,
) -> dict[str, Any]:
    """Verify that checkpoint training exclusions are compatible with the evaluated dev set.

    Requires ``run_info.aita_overlap.status == "checked_exact_ids_and_text"`` and
    a non-empty ``run_info.aita_overlap.manifest_id``. When the checkpoint was
    trained against the exact same AITA manifest, compatibility is verified
    directly. When trained against a different manifest, ``training_aita_prepared``
    (matching the checkpoint's ``aita_overlap.manifest_id``) and
    ``development_cases`` must be supplied so every evaluated development case
    can be verified as excluded (both exact ``post_id`` and normalized
    ``title + "\\n" + text`` fingerprint) during CLF-01 preparation.
    """
    if not isinstance(development_manifest_id, str) or not development_manifest_id.strip():
        raise ValueError("development_manifest_id must be a non-empty string")

    run_info = checkpoint_metadata.get("run_info")
    if run_info is None:
        raise ValueError(
            "Checkpoint training_metadata.json is missing run_info provenance; "
            "cannot verify AITA development exclusion compatibility"
        )
    if not isinstance(run_info, Mapping):
        raise TypeError("Checkpoint run_info provenance must be a JSON object")

    overlap = run_info.get("aita_overlap")
    if overlap is None:
        raise ValueError(
            "Checkpoint training_metadata.json is missing run_info.aita_overlap "
            "provenance; cannot verify AITA development exclusion compatibility"
        )
    if not isinstance(overlap, Mapping):
        raise TypeError("Checkpoint run_info.aita_overlap provenance must be a JSON object")

    overlap_status = overlap.get("status")
    if overlap_status != REQUIRED_AITA_OVERLAP_STATUS:
        raise ValueError(
            "Checkpoint was trained without verified AITA Golden/development "
            f"overlap exclusions (status={overlap_status!r}, "
            f"expected {REQUIRED_AITA_OVERLAP_STATUS!r})"
        )

    checkpoint_manifest_id = overlap.get("manifest_id")
    if not isinstance(checkpoint_manifest_id, str) or not checkpoint_manifest_id.strip():
        raise ValueError(
            "Checkpoint run_info.aita_overlap is missing manifest_id; "
            "cannot verify AITA development exclusion compatibility"
        )

    if checkpoint_manifest_id == development_manifest_id:
        return {
            "status": "verified_exact_manifest_match",
            "compatible": True,
            "checkpoint_aita_overlap_status": overlap_status,
            "checkpoint_aita_manifest_id": checkpoint_manifest_id,
            "development_manifest_id": development_manifest_id,
        }

    if training_aita_prepared is None or not development_cases:
        raise ValueError(
            "Checkpoint/development AITA manifest mismatch: checkpoint excluded "
            f"manifest {checkpoint_manifest_id!r}, but evaluation uses development "
            f"manifest {development_manifest_id!r}. Pass --training-aita-prepared-dir "
            "pointing to the checkpoint's AITA export to verify cross-manifest "
            "exclusion compatibility."
        )

    training_manifest_id = training_aita_prepared.splits.manifest.manifest_id
    if training_manifest_id != checkpoint_manifest_id:
        raise ValueError(
            "Provided --training-aita-prepared-dir has manifest "
            f"{training_manifest_id!r}, which does not match the checkpoint's "
            f"run_info.aita_overlap.manifest_id {checkpoint_manifest_id!r}"
        )

    protected_cases = [
        *training_aita_prepared.splits.held_out,
        *training_aita_prepared.splits.development,
    ]
    excluded_ids = {case.post_id for case in protected_cases}
    excluded_fingerprints = {
        aita_text_fingerprint(development_input_text(case))
        for case in protected_cases
    }

    unexcluded = [
        case.post_id
        for case in development_cases
        if case.post_id not in excluded_ids
        or aita_text_fingerprint(development_input_text(case))
        not in excluded_fingerprints
    ]
    if unexcluded:
        sample = ", ".join(sorted(unexcluded)[:5])
        raise ValueError(
            "Incompatible checkpoint/development provenance: "
            f"{len(unexcluded)} evaluated development case(s) were not in the "
            f"exact ID+text exclusions of training manifest {checkpoint_manifest_id!r} "
            f"(e.g., {sample})"
        )

    return {
        "status": "verified_compatible_manifest_exclusions",
        "compatible": True,
        "checkpoint_aita_overlap_status": overlap_status,
        "checkpoint_aita_manifest_id": checkpoint_manifest_id,
        "development_manifest_id": development_manifest_id,
        "verified_development_cases": len(development_cases),
    }


def summarize_token_lengths(
    texts: Sequence[str],
    tokenizer: Any,
    *,
    max_length: int,
) -> dict[str, Any]:
    """Measure tokenization lengths and 512-token truncation rate on dev stories."""
    if not texts:
        raise ValueError("texts cannot be empty")
    if type(max_length) is not int or max_length < 1:
        raise ValueError("max_length must be a positive integer")

    lengths: list[int] = []
    for text in texts:
        if hasattr(tokenizer, "encode"):
            token_ids = tokenizer.encode(text, add_special_tokens=True)
        else:
            encoded = tokenizer(text, truncation=False)
            token_ids = encoded["input_ids"]
        lengths.append(len(token_ids))

    truncated = sum(length > max_length for length in lengths)
    return {
        "count": len(lengths),
        "max_length": max_length,
        "truncated_count": truncated,
        "truncated_rate": truncated / len(lengths),
        "min_tokens": min(lengths),
        "median_tokens": _percentile(lengths, 50),
        "p95_tokens": _percentile(lengths, 95),
        "max_tokens": max(lengths),
    }


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def stratified_calibration_split(
    labels: Sequence[str],
    *,
    fit_fraction: float = 0.5,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Deterministically split consensus dev indices into calibration fit/eval folds."""
    if (
        not _is_real_number(fit_fraction)
        or not math.isfinite(fit_fraction)
        or not 0.0 < fit_fraction <= 1.0
    ):
        raise ValueError("fit_fraction must be a finite number in (0.0, 1.0]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not labels:
        raise ValueError("labels cannot be empty")

    by_label: dict[str, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        if label not in VERDICTS:
            raise ValueError(f"Expected moral consensus label, got {label!r}")
        by_label[label].append(idx)

    if fit_fraction == 1.0:
        all_indices = list(range(len(labels)))
        return all_indices, []

    rng = Random(seed)
    fit_indices: list[int] = []
    eval_indices: list[int] = []

    for verdict in VERDICTS:
        group = list(by_label.get(verdict, ()))
        if not group:
            continue
        rng.shuffle(group)
        if len(group) == 1:
            fit_indices.extend(group)
            continue
        n_fit = round(len(group) * fit_fraction)
        n_fit = max(1, min(len(group) - 1, n_fit))
        fit_indices.extend(group[:n_fit])
        eval_indices.extend(group[n_fit:])

    fit_indices.sort()
    eval_indices.sort()
    if not fit_indices or not eval_indices:
        raise ValueError(
            "Need at least two consensus examples to form non-empty fit/eval folds"
        )
    return fit_indices, eval_indices


def _quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "min": min(values),
        "p25": _percentile(values, 25),
        "median": _percentile(values, 50),
        "p75": _percentile(values, 75),
        "p90": _percentile(values, 90),
        "p95": _percentile(values, 95),
        "max": max(values),
    }


def summarize_info_behavior(
    outputs: Sequence[ClassifyVerdictOutput],
    consensus_labels: Sequence[str],
    *,
    candidate_thresholds: Sequence[float] = DEFAULT_CANDIDATE_T_INFO,
) -> dict[str, Any]:
    """Summarize ``INFO`` score distribution, candidate ``t_info`` rates, and margin interaction."""
    if not outputs or len(outputs) != len(consensus_labels):
        raise ValueError("outputs and consensus_labels must have equal non-zero lengths")

    subsets: dict[str, list[ClassifyVerdictOutput]] = {
        "all": list(outputs),
        "consensus": [
            out
            for out, label in zip(outputs, consensus_labels, strict=True)
            if label in VERDICTS
        ],
        "disputed": [
            out
            for out, label in zip(outputs, consensus_labels, strict=True)
            if label == "DISPUTED"
        ],
    }

    distribution = {
        name: _quantiles([out.probabilities["INFO"] for out in items])
        for name, items in subsets.items()
    }

    threshold_rates: dict[str, dict[str, Any]] = {}
    for threshold in candidate_thresholds:
        key = f"{threshold:.2f}"
        threshold_rates[key] = {}
        for name, items in subsets.items():
            flagged = sum(out.probabilities["INFO"] >= threshold for out in items)
            threshold_rates[key][name] = {
                "count": flagged,
                "rate": flagged / len(items) if items else None,
            }

    interaction: dict[str, dict[str, Any]] = {}
    for name, items in subsets.items():
        info_top1 = sum(out.predicted_class == "INFO" for out in items)
        top_two_items: list[ClassifyVerdictOutput] = []
        for out in items:
            top_two = sorted(
                out.probabilities,
                key=lambda lbl: (-out.probabilities[lbl], LABEL2ID[lbl]),
            )[:2]
            if "INFO" in top_two:
                top_two_items.append(out)

        five_class_margins = [out.top_two_margin for out in top_two_items]
        moral_margins = [moral_verdict_margin(out)[2] for out in top_two_items]
        interaction[name] = {
            "total": len(items),
            "info_predicted_count": info_top1,
            "info_predicted_rate": info_top1 / len(items) if items else None,
            "info_in_top_two_count": len(top_two_items),
            "info_in_top_two_rate": (
                len(top_two_items) / len(items) if items else None
            ),
            "mean_five_class_margin_when_info_top_two": (
                sum(five_class_margins) / len(five_class_margins)
                if five_class_margins
                else None
            ),
            "mean_moral_margin_when_info_top_two": (
                sum(moral_margins) / len(moral_margins)
                if moral_margins
                else None
            ),
        }

    return {
        "info_probability_distribution": distribution,
        "candidate_t_info_rates": threshold_rates,
        "info_top_two_margin_interaction": interaction,
    }


def evaluate_development_predictions(
    cases: Sequence[AITACase],
    logits_rows: Sequence[Sequence[float]],
    *,
    manifest_id: str,
    fit_fraction: float = 0.5,
    seed: int = 42,
    num_bins: int = DEFAULT_NUM_BINS,
) -> tuple[dict[str, Any], list[dict[str, Any]], CalibrationParameters]:
    """Compute AITA dev metrics, fit temperature scaling, and return private prediction rows.

    Returns ``(report, prediction_rows, calibration_params)``. Neither ``report``
    nor ``prediction_rows`` contains raw story narratives or comments.
    """
    if not cases or len(cases) != len(logits_rows):
        raise ValueError("cases and logits_rows must have equal non-zero lengths")
    if len({case.post_id for case in cases}) != len(cases):
        raise ValueError("cases must have unique post IDs")

    consensus_labels = [case.derived_fields.consensus_label for case in cases]
    consensus_indices = [
        idx for idx, label in enumerate(consensus_labels) if label in VERDICTS
    ]
    if not consensus_indices:
        raise ValueError("Development partition contains no consensus cases")

    consensus_y_true = [LABEL2ID[consensus_labels[idx]] for idx in consensus_indices]
    consensus_logits = [list(logits_rows[idx]) for idx in consensus_indices]
    consensus_label_names = [consensus_labels[idx] for idx in consensus_indices]

    # Temperature scaling preserves argmax, so classification metrics are identical
    # before and after calibration.
    uncalibrated_outputs = [
        logits_to_classify_verdict_output(row, temperature=1.0)
        for row in logits_rows
    ]
    consensus_y_pred = [
        LABEL2ID[uncalibrated_outputs[idx].predicted_class]
        for idx in consensus_indices
    ]
    consensus_moral_pred = [
        LABEL2ID[moral_verdict_margin(uncalibrated_outputs[idx])[0]]
        for idx in consensus_indices
    ]

    accuracy = sum(
        a == b for a, b in zip(consensus_y_true, consensus_y_pred, strict=True)
    ) / len(consensus_y_true)
    moral_only_accuracy = sum(
        a == b for a, b in zip(consensus_y_true, consensus_moral_pred, strict=True)
    ) / len(consensus_y_true)

    classification_metrics = {
        "n_consensus": len(consensus_indices),
        "n_disputed": len(cases) - len(consensus_indices),
        "accuracy": accuracy,
        "moral_only_accuracy": moral_only_accuracy,
        "macro_f1_moral": macro_f1(
            consensus_y_true, consensus_y_pred, MORAL_CLASS_IDS
        ),
        "macro_f1_moral_argmax": macro_f1(
            consensus_y_true, consensus_moral_pred, MORAL_CLASS_IDS
        ),
        "per_class": per_class_metrics(consensus_y_true, consensus_y_pred),
        "confusion": confusion_matrix(consensus_y_true, consensus_y_pred),
    }

    fit_idx, eval_idx = stratified_calibration_split(
        consensus_label_names, fit_fraction=fit_fraction, seed=seed
    )
    fit_logits = [consensus_logits[i] for i in fit_idx]
    fit_targets = [consensus_y_true[i] for i in fit_idx]
    temperature, fit_before, fit_after = fit_temperature(
        fit_logits, fit_targets, num_bins=num_bins
    )

    all_dev_before = evaluate_calibration(
        consensus_logits, consensus_y_true, temperature=1.0, num_bins=num_bins
    )
    all_dev_after = evaluate_calibration(
        consensus_logits, consensus_y_true, temperature=temperature, num_bins=num_bins
    )

    if eval_idx:
        eval_logits = [consensus_logits[i] for i in eval_idx]
        eval_targets = [consensus_y_true[i] for i in eval_idx]
        eval_before = evaluate_calibration(
            eval_logits, eval_targets, temperature=1.0, num_bins=num_bins
        )
        eval_after = evaluate_calibration(
            eval_logits, eval_targets, temperature=temperature, num_bins=num_bins
        )
        heldout_eval_report: dict[str, Any] | None = {
            "n_eval_examples": len(eval_idx),
            "before": eval_before,
            "after": eval_after,
        }
    else:
        heldout_eval_report = None

    calibration_params = build_calibration_parameters(
        temperature=temperature,
        source_manifest_id=manifest_id,
        n_calibration_examples=len(fit_idx),
        metrics_before=eval_before if eval_idx else fit_before,
        metrics_after=eval_after if eval_idx else fit_after,
        fitted_on_partition="development",
    )

    calibrated_outputs = [
        logits_to_classify_verdict_output(row, temperature=temperature)
        for row in logits_rows
    ]

    info_before = summarize_info_behavior(uncalibrated_outputs, consensus_labels)
    info_after = summarize_info_behavior(calibrated_outputs, consensus_labels)

    prediction_rows: list[dict[str, Any]] = []
    for case, raw_logits, uncal, cal in zip(
        cases, logits_rows, uncalibrated_outputs, calibrated_outputs, strict=True
    ):
        moral_top, moral_second, moral_margin = moral_verdict_margin(cal)
        prediction_rows.append(
            {
                "post_id": case.post_id,
                "consensus_label": case.derived_fields.consensus_label,
                "top_verdict": case.derived_fields.top_verdict,
                "logits": [float(v) for v in raw_logits],
                "uncalibrated": uncal.model_dump(mode="json"),
                "calibrated": cal.model_dump(mode="json"),
                "moral_top_verdict": moral_top,
                "moral_second_verdict": moral_second,
                "moral_margin": moral_margin,
            }
        )

    report = {
        "partition": "development",
        "golden_data_used": False,
        "source_manifest_id": manifest_id,
        "total_dev_cases": len(cases),
        "classification": classification_metrics,
        "calibration": {
            "method": calibration_params.method,
            "calibration_id": calibration_params.calibration_id,
            "temperature": temperature,
            "fit_fraction": fit_fraction,
            "seed": seed,
            "n_fit_examples": len(fit_idx),
            "fit_fold": {"before": fit_before, "after": fit_after},
            "eval_fold": heldout_eval_report,
            "all_consensus_dev": {"before": all_dev_before, "after": all_dev_after},
        },
        "info_behavior": {
            "before_calibration": info_before,
            "after_calibration": info_after,
        },
    }
    return report, prediction_rows, calibration_params
