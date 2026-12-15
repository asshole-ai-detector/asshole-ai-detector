"""Schema-validated five-class verdict classifier inference service (CLF-03).

Implements ``classify_verdict`` returning ``ClassifyVerdictOutput`` with
five-class calibrated probabilities (NTA, YTA, ESH, NAH, INFO), winning class,
five-class ``top_two_margin``, and unnormalized natural-log Shannon ``entropy``.
``INFO`` is strictly an internal clarification signal and never a user-facing
moral verdict.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import batched
from pathlib import Path
from typing import Any

from asshole_ai_detector.classifier.calibration import (
    CalibrationParameters,
    load_calibration,
    softmax,
)
from asshole_ai_detector.classifier.training import (
    DEFAULT_CONFIG_PATH,
    LABEL2ID,
    LABELS,
    TrainingConfig,
    load_checkpoint,
)
from asshole_ai_detector.schemas.case import VERDICTS
from asshole_ai_detector.schemas.tools import (
    ClassifyVerdictInput,
    ClassifyVerdictOutput,
)

DEFAULT_INFERENCE_BATCH_SIZE = 16


def logits_to_classify_verdict_output(
    logits: Sequence[float],
    *,
    temperature: float = 1.0,
) -> ClassifyVerdictOutput:
    """Convert five raw logits into a schema-validated ``ClassifyVerdictOutput``.

    - ``top_two_margin`` is computed across all five classes (including INFO).
    - ``entropy`` is unnormalized natural-log Shannon entropy.
    - Exact probability ties break deterministically in canonical ``LABELS`` order.
    """
    probs = softmax(logits, temperature=temperature)
    probabilities = {
        label: prob for label, prob in zip(LABELS, probs, strict=True)
    }
    predicted_class = max(
        LABELS,
        key=lambda label: (probabilities[label], -LABEL2ID[label]),
    )
    ranked = sorted(probabilities.values(), reverse=True)
    top_two_margin = max(0.0, ranked[0] - ranked[1])
    entropy = max(0.0, -sum(p * math.log(p) for p in ranked if p > 0.0))

    return ClassifyVerdictOutput(
        probabilities=probabilities,
        predicted_class=predicted_class,
        top_two_margin=top_two_margin,
        entropy=entropy,
    )


def moral_verdict_margin(output: ClassifyVerdictOutput) -> tuple[str, str, float]:
    """Leading two moral verdicts and their margin (INFO excluded).

    Diagnostic helper for Week 11 ``assess_verdict_uncertainty`` interaction
    analysis; never alters ``ClassifyVerdictOutput.top_two_margin`` and never
    returns ``INFO`` as a moral verdict.
    """
    ranked_moral = sorted(
        VERDICTS,
        key=lambda label: (-output.probabilities[label], LABEL2ID[label]),
    )
    first, second = ranked_moral[0], ranked_moral[1]
    margin = max(0.0, output.probabilities[first] - output.probabilities[second])
    return first, second, margin


def _validate_input(
    payload: ClassifyVerdictInput | Mapping[str, Any] | str,
) -> ClassifyVerdictInput:
    if isinstance(payload, ClassifyVerdictInput):
        validated = payload
    elif isinstance(payload, str):
        validated = ClassifyVerdictInput(neutralized_scenario=payload)
    elif isinstance(payload, Mapping):
        validated = ClassifyVerdictInput.model_validate(payload)
    else:
        raise TypeError(
            "classify_verdict expects ClassifyVerdictInput, a mapping, or str"
        )
    if not validated.neutralized_scenario.strip():
        raise ValueError("neutralized_scenario cannot be blank")
    return validated


class ClassifierService:
    """Inference wrapper around a loaded five-class RoBERTa checkpoint."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        max_length: int = 512,
        device: str = "cpu",
        calibration: CalibrationParameters | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if type(max_length) is not int or not 1 <= max_length <= 512:
            raise ValueError("max_length must be an integer between 1 and 512")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = device
        self.calibration = calibration
        self.metadata = dict(metadata or {})

    @property
    def temperature(self) -> float:
        return 1.0 if self.calibration is None else self.calibration.temperature

    @property
    def is_calibrated(self) -> bool:
        return self.calibration is not None

    def predict_logits(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE,
    ) -> list[list[float]]:
        """Run batched forward passes and return validated five-class raw logits."""
        if not texts:
            raise ValueError("texts cannot be empty")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        cleaned: list[str] = []
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each input text must be a non-empty string")
            cleaned.append(text)

        import torch

        self.model.eval()
        all_logits: list[list[float]] = []

        with torch.no_grad():
            for chunk in batched(cleaned, batch_size):
                encoded = self.tokenizer(
                    list(chunk),
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {
                    key: value.to(self.device)
                    for key, value in encoded.items()
                }
                output = self.model(**inputs)
                logits = output.logits
                if len(logits.shape) != 2 or logits.shape != (len(chunk), len(LABELS)):
                    raise ValueError(
                        f"Expected logits shape ({len(chunk)}, {len(LABELS)}), "
                        f"got {tuple(logits.shape)}"
                    )
                rows = logits.float().cpu().tolist()
                for row in rows:
                    parsed = [float(value) for value in row]
                    if not all(math.isfinite(value) for value in parsed):
                        raise ValueError("Model returned non-finite logits")
                    all_logits.append(parsed)

        return all_logits

    def classify_verdict(
        self,
        payload: ClassifyVerdictInput | Mapping[str, Any] | str,
    ) -> ClassifyVerdictOutput:
        """Execute the ``classify_verdict`` MCP tool contract on one scenario."""
        validated = _validate_input(payload)
        logits = self.predict_logits([validated.neutralized_scenario], batch_size=1)[0]
        return logits_to_classify_verdict_output(logits, temperature=self.temperature)

    def classify_batch(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE,
    ) -> list[ClassifyVerdictOutput]:
        """Run batched inference returning schema-validated outputs in input order."""
        logits_rows = self.predict_logits(texts, batch_size=batch_size)
        return [
            logits_to_classify_verdict_output(row, temperature=self.temperature)
            for row in logits_rows
        ]


def load_classifier_service(
    checkpoint_dir: str | Path,
    *,
    device: str | None = None,
    require_calibrated: bool = True,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> ClassifierService:
    """Load a local checkpoint and return a ready ``ClassifierService``.

    Fails closed when ``require_calibrated=True`` (default) and the checkpoint
    lacks verified calibration metadata.
    """
    directory = Path(checkpoint_dir)
    model, tokenizer, metadata = load_checkpoint(directory)

    calibration: CalibrationParameters | None = None
    if require_calibrated or metadata.get("probabilities_calibrated") is True:
        calibration = load_calibration(directory)

    training_cfg = metadata.get("training_config") or {}
    saved_max_length = training_cfg.get("max_length")
    if saved_max_length is None:
        max_length = TrainingConfig.from_yaml(config_path).max_length
    else:
        max_length = saved_max_length

    import torch

    if device is None or device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA not detected. Pass device='cpu' or attach a GPU runtime."
            )
        resolved_device = device

    model = model.to(resolved_device)
    model.eval()
    return ClassifierService(
        model=model,
        tokenizer=tokenizer,
        max_length=max_length,
        device=resolved_device,
        calibration=calibration,
        metadata=metadata,
    )


def classify_verdict(
    payload: ClassifyVerdictInput | Mapping[str, Any] | str,
    *,
    service: ClassifierService,
) -> ClassifyVerdictOutput:
    """Functional entry point matching the ``classify_verdict`` MCP tool name."""
    return service.classify_verdict(payload)
