"""Post-hoc temperature scaling calibration for the five-class classifier (CLF-03).

Temperature scaling scales raw logits by ``1 / T`` (``T > 0``) before softmax,
preserving argmax predictions while improving probability calibration (NLL,
Brier score, ECE). Parameters are fitted strictly on AITA development logits —
never on Golden Dataset records — and persisted alongside checkpoint metadata.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from asshole_ai_detector.classifier.training import ID2LABEL, LABEL2ID, LABELS

CALIBRATION_FILENAME = "calibration.json"
CALIBRATION_SCHEMA_VERSION = 1
DEFAULT_NUM_BINS = 10
MIN_TEMPERATURE = 0.05
MAX_TEMPERATURE = 20.0
ALLOWED_CALIBRATION_PARTITIONS = ("development",)
_EPS = 1e-15


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_temperature(temperature: Any) -> float:
    if not _is_real_number(temperature):
        raise ValueError("temperature must be a positive finite number")
    value = float(temperature)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("temperature must be a positive finite number")
    return value


def _check_num_bins(num_bins: Any) -> int:
    if type(num_bins) is not int or num_bins < 1:
        raise ValueError("num_bins must be a positive integer")
    return num_bins


def _validate_logits_row(logits: Sequence[Any]) -> list[float]:
    if isinstance(logits, (str, bytes)) or len(logits) != len(LABELS):
        raise ValueError(f"Expected exactly {len(LABELS)} logits per example")
    values: list[float] = []
    for raw in logits:
        if not _is_real_number(raw):
            raise ValueError("Logits must be finite numbers")
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("Logits must be finite numbers")
        values.append(value)
    return values


def _validate_probabilities_and_targets(
    probabilities: Sequence[Sequence[float]],
    y_true: Sequence[int],
) -> tuple[list[list[float]], list[int]]:
    if not probabilities or len(probabilities) != len(y_true):
        raise ValueError("Probabilities and targets must have equal non-zero lengths")
    clean_probs: list[list[float]] = []
    for row in probabilities:
        if isinstance(row, (str, bytes)) or len(row) != len(LABELS):
            raise ValueError(f"Expected {len(LABELS)} probabilities per example")
        parsed: list[float] = []
        for value in row:
            if not _is_real_number(value):
                raise ValueError("Probabilities must be finite numbers in [0, 1]")
            num = float(value)
            if not math.isfinite(num) or not 0.0 <= num <= 1.0:
                raise ValueError("Probabilities must be finite numbers in [0, 1]")
            parsed.append(num)
        if not math.isclose(sum(parsed), 1.0, rel_tol=0.0, abs_tol=1e-5):
            raise ValueError("Class probabilities must sum to 1")
        clean_probs.append(parsed)

    clean_targets: list[int] = []
    for target in y_true:
        if type(target) is not int or target not in ID2LABEL:
            raise ValueError(f"Invalid target class ID: {target!r}")
        clean_targets.append(target)

    return clean_probs, clean_targets


def _validate_logits_and_targets(
    logits: Sequence[Sequence[float]],
    y_true: Sequence[int],
) -> tuple[list[list[float]], list[int]]:
    if not logits or len(logits) != len(y_true):
        raise ValueError("Logits and targets must have equal non-zero lengths")
    clean_logits = [_validate_logits_row(row) for row in logits]
    clean_targets: list[int] = []
    for target in y_true:
        if type(target) is not int or target not in ID2LABEL:
            raise ValueError(f"Invalid target class ID: {target!r}")
        clean_targets.append(target)
    return clean_logits, clean_targets


def _fingerprint(body: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable five-class softmax with temperature scaling."""
    values = _validate_logits_row(logits)
    temp = _check_temperature(temperature)
    scaled = [value / temp for value in values]
    peak = max(scaled)
    exps = [math.exp(value - peak) for value in scaled]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Softmax normalization failed for supplied logits")
    return [value / total for value in exps]


def negative_log_likelihood(
    probabilities: Sequence[Sequence[float]],
    y_true: Sequence[int],
) -> float:
    """Mean cross-entropy / negative log-likelihood from probabilities (natural log).

    Clips probabilities at ``_EPS`` (1e-15) to avoid ``log(0)`` for probability-only
    callers. Logit-based evaluation and temperature fitting use
    :func:`negative_log_likelihood_from_logits` without probability clipping.
    """
    clean_probs, clean_targets = _validate_probabilities_and_targets(
        probabilities, y_true
    )
    total = sum(
        -math.log(max(row[target], _EPS))
        for row, target in zip(clean_probs, clean_targets, strict=True)
    )
    return total / len(clean_targets)


def negative_log_likelihood_from_logits(
    logits: Sequence[Sequence[float]],
    y_true: Sequence[int],
    *,
    temperature: float = 1.0,
) -> float:
    """Exact unclipped mean cross-entropy / NLL computed directly in logit space."""
    clean_logits, clean_targets = _validate_logits_and_targets(logits, y_true)
    temp = _check_temperature(temperature)
    return _nll_for_temp(clean_logits, clean_targets, temp)


def brier_score(
    probabilities: Sequence[Sequence[float]],
    y_true: Sequence[int],
) -> float:
    """Mean multi-class Brier score over all five probability outputs."""
    clean_probs, clean_targets = _validate_probabilities_and_targets(
        probabilities, y_true
    )
    total = 0.0
    for row, target in zip(clean_probs, clean_targets, strict=True):
        total += sum(
            (prob - (1.0 if class_id == target else 0.0)) ** 2
            for class_id, prob in enumerate(row)
        )
    return total / len(clean_targets)


def expected_calibration_error(
    probabilities: Sequence[Sequence[float]],
    y_true: Sequence[int],
    *,
    num_bins: int = DEFAULT_NUM_BINS,
) -> tuple[float, list[dict[str, Any]]]:
    """Expected Calibration Error (ECE) and per-bin reliability summary."""
    bins_count = _check_num_bins(num_bins)
    clean_probs, clean_targets = _validate_probabilities_and_targets(
        probabilities, y_true
    )

    bin_confidences: list[list[float]] = [[] for _ in range(bins_count)]
    bin_correct: list[list[float]] = [[] for _ in range(bins_count)]

    for row, target in zip(clean_probs, clean_targets, strict=True):
        # Tie-break deterministically by lowest class index.
        predicted = max(range(len(LABELS)), key=lambda idx: (row[idx], -idx))
        confidence = row[predicted]
        # Place confidence == 1.0 in the final bin; all others in floor(c * B).
        bin_idx = min(bins_count - 1, int(confidence * bins_count))
        bin_confidences[bin_idx].append(confidence)
        bin_correct[bin_idx].append(1.0 if predicted == target else 0.0)

    n = len(clean_targets)
    ece = 0.0
    summary: list[dict[str, Any]] = []
    for idx in range(bins_count):
        lower = idx / bins_count
        upper = (idx + 1) / bins_count
        count = len(bin_confidences[idx])
        if count == 0:
            summary.append(
                {
                    "bin_lower": lower,
                    "bin_upper": upper,
                    "count": 0,
                    "avg_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        avg_conf = sum(bin_confidences[idx]) / count
        acc = sum(bin_correct[idx]) / count
        gap = abs(acc - avg_conf)
        ece += (count / n) * gap
        summary.append(
            {
                "bin_lower": lower,
                "bin_upper": upper,
                "count": count,
                "avg_confidence": avg_conf,
                "accuracy": acc,
                "gap": gap,
            }
        )
    return ece, summary


def evaluate_calibration(
    logits: Sequence[Sequence[float]],
    y_true: Sequence[int],
    *,
    temperature: float = 1.0,
    num_bins: int = DEFAULT_NUM_BINS,
) -> dict[str, Any]:
    """Compute NLL, Brier score, ECE, accuracy and reliability bins for logits."""
    clean_logits, clean_targets = _validate_logits_and_targets(logits, y_true)
    temp = _check_temperature(temperature)
    bins_count = _check_num_bins(num_bins)

    probs = [softmax(row, temperature=temp) for row in clean_logits]
    preds = [
        max(range(len(LABELS)), key=lambda idx: (row[idx], -idx)) for row in probs
    ]
    accuracy = sum(
        pred == target for pred, target in zip(preds, clean_targets, strict=True)
    ) / len(clean_targets)
    nll = _nll_for_temp(clean_logits, clean_targets, temp)
    brier = brier_score(probs, clean_targets)
    ece, reliability_bins = expected_calibration_error(
        probs, clean_targets, num_bins=bins_count
    )
    return {
        "temperature": temp,
        "n_examples": len(clean_targets),
        "accuracy": accuracy,
        "nll": nll,
        "brier_score": brier,
        "ece": ece,
        "num_bins": bins_count,
        "reliability_bins": reliability_bins,
    }


def _nll_for_temp(
    logits: list[list[float]], targets: list[int], temp: float
) -> float:
    total = 0.0
    for row, target in zip(logits, targets, strict=True):
        scaled = [value / temp for value in row]
        peak = max(scaled)
        log_denom = peak + math.log(sum(math.exp(value - peak) for value in scaled))
        total += log_denom - scaled[target]
    return total / len(targets)


def _nll_for_log_temp(
    logits: list[list[float]], targets: list[int], log_temp: float
) -> float:
    return _nll_for_temp(logits, targets, math.exp(log_temp))


def fit_temperature(
    logits: Sequence[Sequence[float]],
    y_true: Sequence[int],
    *,
    min_temperature: float = MIN_TEMPERATURE,
    max_temperature: float = MAX_TEMPERATURE,
    num_bins: int = DEFAULT_NUM_BINS,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """Fit a scalar temperature minimizing development NLL in log-temperature space.

    Uses a deterministic coarse grid bracket followed by golden-section search,
    requiring no external optimizer dependencies.
    """
    clean_logits, clean_targets = _validate_logits_and_targets(logits, y_true)
    low_t = _check_temperature(min_temperature)
    high_t = _check_temperature(max_temperature)
    if low_t >= high_t:
        raise ValueError("min_temperature must be strictly less than max_temperature")
    bins_count = _check_num_bins(num_bins)

    log_low = math.log(low_t)
    log_high = math.log(high_t)
    grid_points = 120
    grid = [
        log_low + (log_high - log_low) * idx / grid_points
        for idx in range(grid_points + 1)
    ]
    grid_losses = [
        _nll_for_log_temp(clean_logits, clean_targets, point) for point in grid
    ]
    best_idx = min(range(len(grid)), key=lambda idx: grid_losses[idx])
    left = grid[max(0, best_idx - 1)]
    right = grid[min(len(grid) - 1, best_idx + 1)]

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = right - phi * (right - left)
    d = left + phi * (right - left)
    fc = _nll_for_log_temp(clean_logits, clean_targets, c)
    fd = _nll_for_log_temp(clean_logits, clean_targets, d)

    for _ in range(80):
        if fc <= fd:
            right = d
            d = c
            fd = fc
            c = right - phi * (right - left)
            fc = _nll_for_log_temp(clean_logits, clean_targets, c)
        else:
            left = c
            c = d
            fc = fd
            d = left + phi * (right - left)
            fd = _nll_for_log_temp(clean_logits, clean_targets, d)

    candidate_log_t = 0.5 * (left + right)
    candidate_t = math.exp(candidate_log_t)
    candidate_loss = _nll_for_log_temp(clean_logits, clean_targets, candidate_log_t)
    uncalibrated_loss = _nll_for_log_temp(clean_logits, clean_targets, 0.0)

    best_t = candidate_t if candidate_loss <= uncalibrated_loss else 1.0
    metrics_before = evaluate_calibration(
        clean_logits, clean_targets, temperature=1.0, num_bins=bins_count
    )
    metrics_after = evaluate_calibration(
        clean_logits, clean_targets, temperature=best_t, num_bins=bins_count
    )
    return best_t, metrics_before, metrics_after


@dataclass(frozen=True)
class CalibrationParameters:
    """Verified calibration parameters persisted alongside a classifier checkpoint."""

    temperature: float
    source_manifest_id: str
    n_calibration_examples: int
    metrics_before: dict[str, Any]
    metrics_after: dict[str, Any]
    calibration_id: str
    method: Literal["temperature_scaling"] = "temperature_scaling"
    fitted_on_partition: str = "development"
    labels: tuple[str, ...] = LABELS
    schema_version: int = CALIBRATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _check_temperature(self.temperature)
        if self.method != "temperature_scaling":
            raise ValueError(f"Unsupported calibration method: {self.method!r}")
        if self.fitted_on_partition not in ALLOWED_CALIBRATION_PARTITIONS:
            raise ValueError(
                "Calibration must be fitted strictly on development data "
                f"(got {self.fitted_on_partition!r})"
            )
        if (
            not isinstance(self.source_manifest_id, str)
            or not self.source_manifest_id.strip()
        ):
            raise ValueError("source_manifest_id must be a non-empty string")
        if type(self.n_calibration_examples) is not int or self.n_calibration_examples < 1:
            raise ValueError("n_calibration_examples must be a positive integer")
        if tuple(self.labels) != LABELS:
            raise ValueError("Calibration labels do not match project schemas")
        if type(self.schema_version) is not int or self.schema_version != CALIBRATION_SCHEMA_VERSION:
            raise ValueError("Unsupported calibration schema version")
        expected_id = _fingerprint(self._body())
        if self.calibration_id != expected_id:
            raise ValueError("Calibration checksum mismatch")

    def _body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "method": self.method,
            "temperature": float(self.temperature),
            "labels": list(self.labels),
            "fitted_on_partition": self.fitted_on_partition,
            "source_manifest_id": self.source_manifest_id,
            "n_calibration_examples": self.n_calibration_examples,
            "metrics_before": self.metrics_before,
            "metrics_after": self.metrics_after,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self._body(), "calibration_id": self.calibration_id}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibrationParameters:
        if not isinstance(data, Mapping):
            raise TypeError("Calibration artifact must be a JSON object")
        required = {
            "schema_version",
            "method",
            "temperature",
            "labels",
            "fitted_on_partition",
            "source_manifest_id",
            "n_calibration_examples",
            "metrics_before",
            "metrics_after",
            "calibration_id",
        }
        missing = required - set(data.keys())
        if missing:
            raise ValueError(f"Missing calibration fields: {sorted(missing)}")
        return cls(
            schema_version=data["schema_version"],
            method=data["method"],
            temperature=data["temperature"],
            labels=tuple(data["labels"]),
            fitted_on_partition=data["fitted_on_partition"],
            source_manifest_id=data["source_manifest_id"],
            n_calibration_examples=data["n_calibration_examples"],
            metrics_before=dict(data["metrics_before"]),
            metrics_after=dict(data["metrics_after"]),
            calibration_id=str(data["calibration_id"]),
        )


def build_calibration_parameters(
    *,
    temperature: float,
    source_manifest_id: str,
    n_calibration_examples: int,
    metrics_before: Mapping[str, Any],
    metrics_after: Mapping[str, Any],
    fitted_on_partition: str = "development",
) -> CalibrationParameters:
    """Construct a checksum-verified ``CalibrationParameters`` artifact."""
    temp = _check_temperature(temperature)
    body = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "method": "temperature_scaling",
        "temperature": temp,
        "labels": list(LABELS),
        "fitted_on_partition": fitted_on_partition,
        "source_manifest_id": source_manifest_id,
        "n_calibration_examples": n_calibration_examples,
        "metrics_before": dict(metrics_before),
        "metrics_after": dict(metrics_after),
    }
    return CalibrationParameters(
        temperature=temp,
        source_manifest_id=source_manifest_id,
        n_calibration_examples=n_calibration_examples,
        metrics_before=dict(metrics_before),
        metrics_after=dict(metrics_after),
        calibration_id=_fingerprint(body),
        fitted_on_partition=fitted_on_partition,
    )


def save_calibration(
    checkpoint_dir: str | Path,
    params: CalibrationParameters,
) -> Path:
    """Persist calibration alongside checkpoint metadata and mark it calibrated.

    Flips ``probabilities_calibrated: true`` in ``training_metadata.json`` only
    after ``calibration.json`` is written and verified on disk.
    """
    directory = Path(checkpoint_dir)
    metadata_path = directory / "training_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint metadata: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise TypeError("Checkpoint metadata must be a JSON object")
    if metadata.get("labels") != list(LABELS) or metadata.get("label2id") != LABEL2ID:
        raise ValueError("Checkpoint class mapping does not match project schemas")

    calibration_path = directory / CALIBRATION_FILENAME
    _write_json_atomic(calibration_path, params.to_dict())

    # Reload and verify before flipping probabilities_calibrated to True.
    verified = CalibrationParameters.from_dict(
        json.loads(calibration_path.read_text(encoding="utf-8"))
    )
    if verified != params:
        raise ValueError("Persisted calibration artifact failed verification")

    updated_metadata = {
        **metadata,
        "probabilities_calibrated": True,
        "calibration_file": CALIBRATION_FILENAME,
        "calibration_id": verified.calibration_id,
        "calibration_temperature": verified.temperature,
    }
    _write_json_atomic(metadata_path, updated_metadata)
    return calibration_path


def load_calibration(checkpoint_dir: str | Path) -> CalibrationParameters:
    """Load and cross-verify calibration parameters for a classifier checkpoint."""
    directory = Path(checkpoint_dir)
    metadata_path = directory / "training_metadata.json"
    calibration_path = directory / CALIBRATION_FILENAME

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint metadata: {metadata_path}")
    if not calibration_path.is_file():
        raise FileNotFoundError(f"Missing calibration artifact: {calibration_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise TypeError("Checkpoint metadata must be a JSON object")
    if metadata.get("probabilities_calibrated") is not True:
        raise ValueError(
            "Checkpoint metadata does not mark probabilities as calibrated"
        )

    raw_calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    params = CalibrationParameters.from_dict(raw_calibration)

    if metadata.get("calibration_id") != params.calibration_id:
        raise ValueError("Checkpoint metadata calibration_id disagrees with calibration.json")
    recorded_temp = metadata.get("calibration_temperature")
    if not _is_real_number(recorded_temp) or not math.isclose(
        float(recorded_temp), params.temperature, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            "Checkpoint metadata calibration_temperature disagrees with calibration.json"
        )

    return params
