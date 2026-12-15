"""Offline unit tests for CLF-03 temperature scaling calibration."""

from __future__ import annotations

import json
import math
from unittest.mock import Mock

import pytest

from asshole_ai_detector.classifier.calibration import (
    CALIBRATION_FILENAME,
    CalibrationParameters,
    brier_score,
    build_calibration_parameters,
    evaluate_calibration,
    expected_calibration_error,
    fit_temperature,
    load_calibration,
    negative_log_likelihood,
    negative_log_likelihood_from_logits,
    save_calibration,
    softmax,
)
from asshole_ai_detector.classifier.training import TrainingConfig, save_checkpoint


def test_softmax_normalizes_and_is_numerically_stable():
    probs = softmax([1000.0, 999.0, 998.0, 997.0, 996.0])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[0] > probs[1] > probs[2] > probs[3] > probs[4]

    # Temperature scaling preserves argmax while softening distribution for T > 1.
    sharp = softmax([4.0, 1.0, 0.0, 0.0, 0.0], temperature=1.0)
    soft = softmax([4.0, 1.0, 0.0, 0.0, 0.0], temperature=2.0)
    assert max(range(5), key=sharp.__getitem__) == max(range(5), key=soft.__getitem__) == 0
    assert soft[0] < sharp[0]


@pytest.mark.parametrize(
    ("logits", "temperature"),
    [
        ([1.0, 2.0, 3.0], 1.0),
        ([1.0, math.nan, 0.0, 0.0, 0.0], 1.0),
        ([1.0, math.inf, 0.0, 0.0, 0.0], 1.0),
        ([True, 0.0, 0.0, 0.0, 0.0], 1.0),
        ([1.0, 0.0, 0.0, 0.0, 0.0], 0.0),
        ([1.0, 0.0, 0.0, 0.0, 0.0], -1.0),
        ([1.0, 0.0, 0.0, 0.0, 0.0], True),
    ],
)
def test_softmax_rejects_invalid_inputs(logits, temperature):
    with pytest.raises(ValueError):
        softmax(logits, temperature=temperature)


def test_calibration_metrics_exact_values_and_empty_bins():
    probs = [
        [0.8, 0.1, 0.05, 0.03, 0.02],  # correct (0)
        [0.1, 0.8, 0.05, 0.03, 0.02],  # incorrect (true 0, pred 1)
    ]
    targets = [0, 0]

    nll = negative_log_likelihood(probs, targets)
    assert nll == pytest.approx((-math.log(0.8) - math.log(0.1)) / 2)

    expected_brier_0 = (0.8 - 1.0) ** 2 + 0.1**2 + 0.05**2 + 0.03**2 + 0.02**2
    expected_brier_1 = (0.1 - 1.0) ** 2 + 0.8**2 + 0.05**2 + 0.03**2 + 0.02**2
    assert brier_score(probs, targets) == pytest.approx(
        (expected_brier_0 + expected_brier_1) / 2
    )

    ece, bins = expected_calibration_error(probs, targets, num_bins=10)
    # Both examples have confidence 0.8 -> bin 8, accuracy 0.5 -> |0.5 - 0.8| = 0.3
    assert ece == pytest.approx(0.3)
    assert len(bins) == 10
    assert bins[8]["count"] == 2
    assert bins[0]["count"] == 0
    assert bins[0]["gap"] is None


def test_fit_temperature_improves_overconfident_logits():
    # Overconfident logits: 60% accurate at ~99.9% confidence -> optimal T > 1.
    logits = [
        [8.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 8.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 8.0, 0.0, 0.0],
        [8.0, 0.0, 0.0, 0.0, 0.0],  # wrong
        [0.0, 8.0, 0.0, 0.0, 0.0],  # wrong
    ]
    targets = [0, 1, 2, 1, 0]

    temp, before, after = fit_temperature(logits, targets, num_bins=5)

    assert temp > 1.0
    assert after["nll"] < before["nll"]
    assert after["brier_score"] < before["brier_score"]
    assert after["ece"] < before["ece"]
    assert after["accuracy"] == pytest.approx(before["accuracy"])


def test_fit_temperature_improves_underconfident_logits():
    # 100% accurate but tiny logit spread -> optimal T < 1 sharpens probabilities.
    logits = [
        [0.15, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.15, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.15, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.15, 0.0],
    ]
    targets = [0, 1, 2, 3]

    temp, before, after = fit_temperature(logits, targets)
    assert temp < 1.0
    assert after["nll"] < before["nll"]


def test_fit_temperature_validates_bounds():
    logits = [[1.0, 0.0, 0.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="min_temperature"):
        fit_temperature(logits, [0], min_temperature=2.0, max_temperature=1.0)
    with pytest.raises(ValueError, match="num_bins"):
        fit_temperature(logits, [0], num_bins=True)
    with pytest.raises(ValueError, match="target class ID"):
        fit_temperature(logits, [True])


def _sample_calibration(partition: str = "development") -> CalibrationParameters:
    logits = [
        [6.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 6.0, 0.0, 0.0, 0.0],
        [6.0, 0.0, 0.0, 0.0, 0.0],
    ]
    targets = [0, 1, 1]
    temp, before, after = fit_temperature(logits, targets, num_bins=5)
    return build_calibration_parameters(
        temperature=temp,
        source_manifest_id="3d9a3091manifest",
        n_calibration_examples=len(targets),
        metrics_before=before,
        metrics_after=after,
        fitted_on_partition=partition,
    )


@pytest.mark.parametrize("partition", ["held_out", "golden", "test"])
def test_calibration_rejects_non_development_partitions(partition):
    with pytest.raises(ValueError, match="development"):
        _sample_calibration(partition=partition)


def test_save_and_load_calibration_roundtrip_and_tamper_detection(tmp_path):
    checkpoint = tmp_path / "best"
    save_checkpoint(Mock(), Mock(), checkpoint, TrainingConfig(), [])

    metadata_before = json.loads(
        (checkpoint / "training_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata_before["probabilities_calibrated"] is False
    with pytest.raises(FileNotFoundError, match="calibration"):
        load_calibration(checkpoint)

    params = _sample_calibration()
    path = save_calibration(checkpoint, params)
    assert path == checkpoint / CALIBRATION_FILENAME

    metadata_after = json.loads(
        (checkpoint / "training_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata_after["probabilities_calibrated"] is True
    assert metadata_after["calibration_id"] == params.calibration_id
    assert load_calibration(checkpoint) == params

    # Tampering with calibration.json fails closed via checksum check.
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["temperature"] = 1.0
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_calibration(checkpoint)

    # Restoring calibration.json but altering metadata calibration_id fails closed.
    path.write_text(json.dumps(params.to_dict()), encoding="utf-8")
    metadata_after["calibration_id"] = "stale-id"
    (checkpoint / "training_metadata.json").write_text(
        json.dumps(metadata_after), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="calibration_id"):
        load_calibration(checkpoint)


def test_evaluate_calibration_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="equal non-zero"):
        evaluate_calibration([], [])
    with pytest.raises(ValueError, match="sum to 1"):
        negative_log_likelihood([[0.5, 0.5, 0.5, 0.0, 0.0]], [0])


def test_evaluate_calibration_nll_matches_unclipped_logit_space_objective():
    # Extreme wrong logit gap of 100 causes softmax probability underflow (< 1e-15).
    # evaluate_calibration must match the unclipped log-softmax NLL used by fit_temperature.
    logits = [[100.0, 0.0, 0.0, 0.0, 0.0]]
    targets = [1]

    expected = negative_log_likelihood_from_logits(logits, targets, temperature=1.0)
    evaluated = evaluate_calibration(logits, targets, temperature=1.0)

    assert expected == pytest.approx(100.0, rel=1e-6)
    assert evaluated["nll"] == pytest.approx(expected, rel=1e-12)

    best_t, before, after = fit_temperature(logits, targets)
    assert before["nll"] == pytest.approx(expected, rel=1e-12)
    assert after["nll"] == pytest.approx(
        negative_log_likelihood_from_logits(logits, targets, temperature=best_t),
        rel=1e-12,
    )
    assert after["nll"] < before["nll"]
