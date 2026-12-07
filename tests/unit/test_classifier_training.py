
"""Lightweight CLF-02 tests; no GPU or model download."""

import json
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from asshole_ai_detector.classifier import training
from asshole_ai_detector.classifier.training import (
    ID2LABEL,
    LABEL2ID,
    TrainingConfig,
    collate_batch,
    create_model,
    evaluate_one_epoch,
    inverse_sqrt_sample_weights,
    load_checkpoint,
    macro_f1,
    run_training,
    save_checkpoint,
    train_one_epoch,
)
from asshole_ai_detector.schemas.tools import CLASSIFIER_LABELS


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def to(self, device):
        return self

    def tolist(self):
        return self.values

    @property
    def shape(self):
        return (len(self.values),)


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        self.options = kwargs
        return {
            "input_ids": [[5, 6] for _ in texts],
            "attention_mask": [[1, 1] for _ in texts],
        }


def test_five_classes_match_contract():
    assert tuple(ID2LABEL.values()) == tuple(CLASSIFIER_LABELS)
    assert LABEL2ID == {
        "NTA": 0,
        "YTA": 1,
        "ESH": 2,
        "NAH": 3,
        "INFO": 4,
    }


def test_config_rejects_long_inputs():
    with pytest.raises(ValueError, match="max_length"):
        TrainingConfig(max_length=1024)


def test_model_initialization_has_five_outputs(monkeypatch):
    recorded = {}

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(name, **kwargs):
            recorded.update(name=name, **kwargs)
            return object()

    module = ModuleType("transformers")
    module.AutoModelForSequenceClassification = FakeAutoModel
    monkeypatch.setitem(sys.modules, "transformers", module)

    create_model(TrainingConfig())

    assert recorded["name"] == "roberta-base"
    assert recorded["num_labels"] == 5
    assert recorded["label2id"] == LABEL2ID


def test_batch_preparation_and_truncation(monkeypatch):
    module = ModuleType("torch")
    module.long = "long"
    module.tensor = lambda values, dtype: FakeTensor(values)
    monkeypatch.setitem(sys.modules, "torch", module)

    tokenizer = FakeTokenizer()

    batch = collate_batch(
        [
            {"text": "A story", "label": "YTA"},
            {"text": "Another", "label": "INFO"},
        ],
        tokenizer,
        TrainingConfig(),
    )

    assert batch["labels"].tolist() == [1, 4]
    assert tokenizer.options == {
        "padding": True,
        "truncation": True,
        "max_length": 512,
        "return_tensors": "pt",
    }


def test_bad_prepared_label_is_rejected(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "torch", ModuleType("torch")
    )

    with pytest.raises(ValueError, match="Unknown prepared"):
        collate_batch(
            [{"text": "Story", "label": "AUTHOR"}],
            FakeTokenizer(),
            TrainingConfig(),
        )


def test_macro_f1_includes_absent_classes():
    assert macro_f1(
        [0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4],
    ) == pytest.approx(1.0)

    assert macro_f1(
        [0, 0, 1],
        [0, 0, 0],
    ) == pytest.approx(0.16)


def test_validation_checks_five_logits(monkeypatch):
    module = ModuleType("torch")
    module.no_grad = nullcontext
    monkeypatch.setitem(sys.modules, "torch", module)

    logits = Mock()
    logits.shape = (2, 5)
    logits.argmax.return_value = FakeTensor([1, 0])

    loss = Mock()
    loss.item.return_value = 0.3

    model = Mock()
    model.return_value = SimpleNamespace(
        logits=logits,
        loss=loss,
    )

    batch = {"labels": FakeTensor([1, 0])}

    metrics = evaluate_one_epoch(
        model, [batch], "cpu"
    )

    assert metrics == pytest.approx({
        "loss": 0.3,
        "accuracy": 1.0,
        "macro_f1": 0.4,
    })
    model.eval.assert_called_once()


def test_validation_rejects_wrong_logits(monkeypatch):
    module = ModuleType("torch")
    module.no_grad = nullcontext
    monkeypatch.setitem(sys.modules, "torch", module)

    logits = Mock()
    logits.shape = (2, 4)

    model = Mock(
        return_value=SimpleNamespace(logits=logits)
    )

    with pytest.raises(ValueError, match="five logits"):
        evaluate_one_epoch(
            model,
            [{"labels": FakeTensor([1, 0])}],
            "cpu",
        )


def test_save_and_reload_checkpoint(monkeypatch, tmp_path):
    directory = tmp_path / "model"

    model, tokenizer = Mock(), Mock()

    save_checkpoint(
        model,
        tokenizer,
        directory,
        TrainingConfig(),
        [],
    )

    model.save_pretrained.assert_called_once_with(
        directory,
        safe_serialization=True,
    )
    tokenizer.save_pretrained.assert_called_once_with(
        directory
    )

    info = json.loads(
        (directory / "training_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert info["labels"] == list(CLASSIFIER_LABELS)
    assert info["probabilities_calibrated"] is False

    loaded_model = SimpleNamespace(
        config=SimpleNamespace(
            num_labels=5,
            id2label=ID2LABEL,
        )
    )
    loaded_tokenizer = object()

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert kwargs == {"local_files_only": True}
            assert path == directory
            return loaded_model

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert kwargs == {"local_files_only": True}
            return loaded_tokenizer

    module = ModuleType("transformers")
    module.AutoModelForSequenceClassification = FakeAutoModel
    module.AutoTokenizer = FakeAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", module)

    result_model, result_tokenizer, metadata = load_checkpoint(
        directory
    )

    assert result_model is loaded_model
    assert result_tokenizer is loaded_tokenizer
    assert metadata["label2id"] == LABEL2ID


def test_checkpoint_rejects_incompatible_mapping(tmp_path):
    directory = tmp_path / "bad"
    directory.mkdir()

    (directory / "training_metadata.json").write_text(
        json.dumps({
            "labels": ["YTA", "NTA"],
            "label2id": {},
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="mapping"):
        load_checkpoint(directory)


def test_train_one_epoch_updates_optimizer():
    loss = Mock()
    loss.item.return_value = 0.25

    model = Mock(
        return_value=SimpleNamespace(loss=loss)
    )
    optimizer = Mock()

    result = train_one_epoch(
        model,
        [{"labels": FakeTensor([0, 1])}],
        optimizer,
        "cpu",
    )

    assert result == pytest.approx(0.25)

    loss.backward.assert_called_once()
    optimizer.zero_grad.assert_called_once()
    optimizer.step.assert_called_once()


def test_run_training_records_history_and_best(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        training,
        "train_one_epoch",
        lambda *args: 0.5,
    )
    monkeypatch.setattr(
        training,
        "evaluate_one_epoch",
        lambda *args: {
            "loss": 0.4,
            "accuracy": 0.8,
            "macro_f1": 0.6,
        },
    )

    model, tokenizer = Mock(), Mock()

    history = run_training(
        model,
        tokenizer,
        [],
        [],
        Mock(),
        "cpu",
        TrainingConfig(epochs=2),
        tmp_path,
    )

    assert len(history) == 2
    assert history[1]["epoch"] == 2
    assert (tmp_path / "history.json").exists()
    assert (
        tmp_path / "best" / "training_metadata.json"
    ).exists()

    model.save_pretrained.assert_called_once()

def test_inverse_sqrt_sampling_favors_minority():
    records = [
        {"text": "A", "label": "NTA"},
        {"text": "B", "label": "NTA"},
        {"text": "C", "label": "NTA"},
        {"text": "D", "label": "NTA"},
        {"text": "E", "label": "INFO"},
    ]

    weights = inverse_sqrt_sample_weights(records)

    assert weights == pytest.approx([
        0.5, 0.5, 0.5, 0.5, 1.0
    ])
    assert weights[-1] > weights[0]


def test_inverse_sqrt_sampling_rejects_bad_data():
    with pytest.raises(ValueError, match="empty"):
        inverse_sqrt_sample_weights([])

    with pytest.raises(ValueError, match="Invalid"):
        inverse_sqrt_sample_weights([
            {"text": "Story", "label": "INVALID"}
        ])
