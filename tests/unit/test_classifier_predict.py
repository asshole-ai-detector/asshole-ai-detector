"""Offline unit tests for CLF-03 classify_verdict inference service."""

from __future__ import annotations

import math
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from asshole_ai_detector.classifier.calibration import (
    build_calibration_parameters,
    evaluate_calibration,
    save_calibration,
)
from asshole_ai_detector.classifier.predict import (
    ClassifierService,
    classify_verdict,
    load_classifier_service,
    logits_to_classify_verdict_output,
    moral_verdict_margin,
)
from asshole_ai_detector.classifier.training import (
    ID2LABEL,
    LABEL2ID,
    TrainingConfig,
    save_checkpoint,
)
from asshole_ai_detector.schemas.tools import (
    CLASSIFIER_LABELS,
    ClassifyVerdictInput,
    ClassifyVerdictOutput,
)


class FakeTensor:
    def __init__(self, rows):
        self._rows = rows

    def to(self, device):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self._rows

    @property
    def shape(self):
        if not self._rows:
            return (0, 0)
        if isinstance(self._rows[0], list):
            return (len(self._rows), len(self._rows[0]))
        return (len(self._rows),)


def install_fake_torch_and_transformers(
    monkeypatch,
    *,
    cuda_available: bool = False,
    logits_rows: list[list[float]] | None = None,
):
    """Install lightweight fake torch + transformers modules into sys.modules."""
    recorded: dict[str, object] = {}

    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace(
                num_labels=5,
                id2label=ID2LABEL,
                label2id=LABEL2ID,
            )
            self.device = None
            self.eval_called = 0

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            self.eval_called += 1
            return self

        def __call__(self, **kwargs):
            recorded["model_inputs"] = kwargs
            rows = logits_rows or [[2.0, 0.5, 0.0, -0.5, -1.0]]
            batch_len = len(kwargs["input_ids"].tolist())
            return SimpleNamespace(logits=FakeTensor(rows[:batch_len]))

    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            recorded["tokenizer_texts"] = texts
            recorded["tokenizer_kwargs"] = kwargs
            return {
                "input_ids": FakeTensor([[1, 2, 3] for _ in texts]),
                "attention_mask": FakeTensor([[1, 1, 1] for _ in texts]),
            }

    model = FakeModel()
    tokenizer = FakeTokenizer()

    torch_mod = ModuleType("torch")
    torch_mod.no_grad = nullcontext
    torch_mod.cuda = SimpleNamespace(is_available=lambda: cuda_available)

    transformers_mod = ModuleType("transformers")
    transformers_mod.AutoModelForSequenceClassification = SimpleNamespace(
        from_pretrained=lambda path, **kwargs: model
    )
    transformers_mod.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda path, **kwargs: tokenizer
    )

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    return model, tokenizer, recorded


def test_logits_to_output_matches_five_class_margin_and_natural_log_entropy():
    # Equal logits -> uniform 0.2 across all 5 classes, margin 0, entropy ln(5).
    uniform = logits_to_classify_verdict_output([0.0, 0.0, 0.0, 0.0, 0.0])
    assert isinstance(uniform, ClassifyVerdictOutput)
    assert tuple(uniform.probabilities.keys()) == CLASSIFIER_LABELS
    assert uniform.predicted_class == "NTA"  # deterministic canonical tie-break
    assert uniform.top_two_margin == pytest.approx(0.0)
    assert uniform.entropy == pytest.approx(math.log(5))

    # INFO ranked #2: top_two_margin MUST still be over all 5 classes (YTA - INFO).
    high_info = logits_to_classify_verdict_output([0.0, 3.0, -2.0, -2.0, 2.5])
    probs = high_info.probabilities
    assert high_info.predicted_class == "YTA"
    assert high_info.top_two_margin == pytest.approx(probs["YTA"] - probs["INFO"])
    expected_entropy = -sum(p * math.log(p) for p in probs.values() if p > 0)
    assert high_info.entropy == pytest.approx(expected_entropy)

    # Moral margin helper excludes INFO without altering ClassifyVerdictOutput.
    first, second, m_margin = moral_verdict_margin(high_info)
    assert (first, second) == ("YTA", "NTA")
    assert m_margin == pytest.approx(probs["YTA"] - probs["NTA"])
    assert m_margin > high_info.top_two_margin


def test_moral_verdict_margin_never_returns_info_even_when_info_wins():
    info_winner = logits_to_classify_verdict_output([0.2, 1.0, -1.0, -1.0, 4.0])
    assert info_winner.predicted_class == "INFO"
    first, second, margin = moral_verdict_margin(info_winner)
    assert "INFO" not in (first, second)
    assert (first, second) == ("YTA", "NTA")
    assert margin == pytest.approx(
        info_winner.probabilities["YTA"] - info_winner.probabilities["NTA"]
    )


def test_load_classifier_service_fails_closed_when_uncalibrated(monkeypatch, tmp_path):
    install_fake_torch_and_transformers(monkeypatch, cuda_available=False)
    checkpoint = tmp_path / "best"
    save_checkpoint(Mock(), Mock(), checkpoint, TrainingConfig(max_length=512), [])

    with pytest.raises(FileNotFoundError, match="calibration"):
        load_classifier_service(checkpoint, require_calibrated=True)

    # Opting out of require_calibrated works for dev evaluation.
    service = load_classifier_service(checkpoint, require_calibrated=False)
    assert service.is_calibrated is False
    assert service.temperature == 1.0
    assert service.max_length == 512
    assert service.device == "cpu"


def test_calibrated_service_end_to_end_and_device_fallback(monkeypatch, tmp_path):
    logits_rows = [[1.0, 3.0, 0.0, -0.5, 0.5]]
    model, _, recorded = install_fake_torch_and_transformers(
        monkeypatch, cuda_available=True, logits_rows=logits_rows
    )
    checkpoint = tmp_path / "best"
    save_checkpoint(Mock(), Mock(), checkpoint, TrainingConfig(max_length=512), [])
    metrics = evaluate_calibration(logits_rows, [1], temperature=1.0, num_bins=5)
    after = evaluate_calibration(logits_rows, [1], temperature=2.0, num_bins=5)
    save_calibration(
        checkpoint,
        build_calibration_parameters(
            temperature=2.0,
            source_manifest_id="3d9a3091manifest",
            n_calibration_examples=1,
            metrics_before=metrics,
            metrics_after=after,
        ),
    )

    service = load_classifier_service(checkpoint, require_calibrated=True)
    assert service.is_calibrated is True
    assert service.temperature == pytest.approx(2.0)
    assert service.device == "cuda"
    assert model.device == "cuda"

    result = classify_verdict(
        ClassifyVerdictInput(neutralized_scenario="Two roommates argued over dishes."),
        service=service,
    )
    assert isinstance(result, ClassifyVerdictOutput)
    assert result.predicted_class == "YTA"
    assert recorded["tokenizer_kwargs"] == {
        "padding": True,
        "truncation": True,
        "max_length": 512,
        "return_tensors": "pt",
    }

    # Matches temperature=2.0 scaling exactly.
    expected = logits_to_classify_verdict_output(logits_rows[0], temperature=2.0)
    assert result == expected


def test_service_rejects_extra_fields_blank_input_and_bad_logits(monkeypatch):
    model, tokenizer, _ = install_fake_torch_and_transformers(
        monkeypatch, cuda_available=False, logits_rows=[[1.0, math.nan, 0.0, 0.0, 0.0]]
    )
    service = ClassifierService(model, tokenizer, max_length=512, device="cpu")

    # ContractModel forbids extra keys.
    with pytest.raises(ValidationError):
        service.classify_verdict({"neutralized_scenario": "Story", "extra": 1})

    # Blank scenario rejected by ClassifyVerdictInput (ContractModel strips whitespace).
    with pytest.raises(ValidationError):
        service.classify_verdict({"neutralized_scenario": "   "})

    # Non-finite logits rejected.
    with pytest.raises(ValueError, match="non-finite"):
        service.classify_verdict("Valid story text")

    # Bool max_length and batch_size rejected.
    with pytest.raises(ValueError, match="max_length"):
        ClassifierService(model, tokenizer, max_length=True)
    with pytest.raises(ValueError, match="batch_size"):
        service.predict_logits(["Valid story"], batch_size=True)


def test_explicit_cuda_without_gpu_raises(monkeypatch, tmp_path):
    install_fake_torch_and_transformers(monkeypatch, cuda_available=False)
    checkpoint = tmp_path / "best"
    save_checkpoint(Mock(), Mock(), checkpoint, TrainingConfig(), [])

    with pytest.raises(RuntimeError, match="CUDA not detected"):
        load_classifier_service(checkpoint, device="cuda", require_calibrated=False)
