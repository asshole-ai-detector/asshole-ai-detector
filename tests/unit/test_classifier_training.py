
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

    assert metrics["loss"] == pytest.approx(0.3)
    assert metrics["accuracy"] == pytest.approx(1.0)
    # NTA and YTA are perfect; the other classes are absent and score 0.
    assert metrics["macro_f1_moral"] == pytest.approx(0.5)
    assert metrics["macro_f1_all"] == pytest.approx(0.4)
    assert metrics["per_class"]["YTA"]["support"] == 1
    assert metrics["confusion"]["NTA"]["NTA"] == 1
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
            label2id=LABEL2ID,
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
        lambda *args, **kwargs: fake_validation(0.6, 0.5),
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
    assert (tmp_path / "validation_outputs" / "epoch_2.jsonl").exists()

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


# Review fixes: metrics, outputs, validation and safe saving -----------------------


def fake_validation(moral: float, all_classes: float):
    metrics = {
        "loss": 0.4,
        "accuracy": 0.8,
        "macro_f1_moral": moral,
        "macro_f1_all": all_classes,
        "per_class": {},
        "confusion": {},
    }
    outputs = [{"index": 0, "label": "NTA", "prediction": "NTA", "logits": [1.0] * 5}]
    return metrics, outputs


def test_moral_macro_f1_excludes_info_from_the_average():
    # True: NTA, YTA, INFO. The INFO example is predicted as NTA.
    y_true, y_pred = [0, 1, 4], [0, 1, 0]

    metrics = training.per_class_metrics(y_true, y_pred)
    assert metrics["NTA"] == pytest.approx(
        {"precision": 0.5, "recall": 1.0, "f1": 2 / 3, "support": 1, "predicted": 2}
    )
    # Moral: (2/3 + 1 + 0 + 0) / 4. All five: the same sum / 5.
    assert macro_f1(y_true, y_pred, training.MORAL_CLASS_IDS) == pytest.approx(5 / 12)
    assert macro_f1(y_true, y_pred) == pytest.approx(1 / 3)
    assert training.confusion_matrix(y_true, y_pred)["INFO"]["NTA"] == 1


def test_validation_can_return_every_output(monkeypatch):
    module = ModuleType("torch")
    module.no_grad = nullcontext
    monkeypatch.setitem(sys.modules, "torch", module)

    logits = Mock()
    logits.shape = (2, 5)
    logits.argmax.return_value = FakeTensor([1, 4])
    logits.float.return_value.cpu.return_value.tolist.return_value = [
        [0.0, 2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 3.0],
    ]
    loss = Mock()
    loss.item.return_value = 0.2
    model = Mock(return_value=SimpleNamespace(logits=logits, loss=loss))

    _, outputs = evaluate_one_epoch(
        model, [{"labels": FakeTensor([1, 0])}], "cpu", return_outputs=True
    )

    assert outputs[1] == {
        "index": 1,
        "label": "NTA",
        "prediction": "INFO",
        "logits": [0.0, 0.0, 0.0, 0.0, 3.0],
    }


@pytest.mark.parametrize("rate", [float("nan"), float("inf"), 0.0])
def test_config_rejects_non_finite_or_zero_learning_rate(rate):
    with pytest.raises(ValueError, match="Learning rate"):
        TrainingConfig(learning_rate=rate)


def test_config_rejects_unknown_selection_metric():
    with pytest.raises(ValueError, match="selection_metric"):
        TrainingConfig(selection_metric="accuracy")


def test_inverse_sqrt_sampling_rejects_unhashable_labels():
    with pytest.raises(ValueError, match="Invalid"):
        inverse_sqrt_sample_weights([{"text": "Story", "label": ["NTA"]}])


def test_checkpoint_metadata_must_be_an_object(tmp_path):
    (tmp_path / "training_metadata.json").write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        load_checkpoint(tmp_path)


def test_checkpoint_rejects_mismatched_label2id(monkeypatch, tmp_path):
    save_checkpoint(Mock(), Mock(), tmp_path, TrainingConfig(), [])
    wrong = dict(LABEL2ID, NTA=1, YTA=0)
    loaded = SimpleNamespace(
        config=SimpleNamespace(num_labels=5, id2label=ID2LABEL, label2id=wrong)
    )
    module = ModuleType("transformers")
    module.AutoModelForSequenceClassification = SimpleNamespace(
        from_pretrained=lambda *args, **kwargs: loaded
    )
    module.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: object())
    monkeypatch.setitem(sys.modules, "transformers", module)

    with pytest.raises(ValueError, match="incompatible"):
        load_checkpoint(tmp_path)


def test_run_training_refuses_a_non_empty_output_dir(tmp_path):
    (tmp_path / "old.txt").write_text("previous run", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_training(Mock(), Mock(), [], [], Mock(), "cpu", TrainingConfig(), tmp_path)


def test_run_training_selects_on_moral_macro_f1_and_replaces_best(
    monkeypatch, tmp_path
):
    # Epoch 2 has the better moral score but the worse 5-class score.
    scores = iter([fake_validation(0.3, 0.4), fake_validation(0.5, 0.2)])
    monkeypatch.setattr(training, "train_one_epoch", lambda *args: 0.5)
    monkeypatch.setattr(
        training, "evaluate_one_epoch", lambda *args, **kwargs: next(scores)
    )

    def save(model, tokenizer, directory, *args):
        directory.mkdir(parents=True)
        # A file only the first save writes must not survive the second one.
        name = "epoch1.bin" if not (tmp_path / "best").exists() else "epoch2.bin"
        (directory / name).write_text("weights", encoding="utf-8")
        (directory / "training_metadata.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(training, "save_checkpoint", save)

    history = run_training(
        Mock(), Mock(), [], [], Mock(), "cpu", TrainingConfig(epochs=2), tmp_path
    )

    assert [row.get("selected_as_best", False) for row in history] == [True, True]
    assert sorted(p.name for p in (tmp_path / "best").iterdir()) == [
        "epoch2.bin",
        "training_metadata.json",
    ]


def test_history_is_saved_after_each_epoch(monkeypatch, tmp_path):
    def evaluate(*args, **kwargs):
        if (tmp_path / "history.json").exists():
            raise RuntimeError("Colab disconnected")
        return fake_validation(0.4, 0.3)

    monkeypatch.setattr(training, "train_one_epoch", lambda *args: 0.5)
    monkeypatch.setattr(training, "evaluate_one_epoch", evaluate)

    with pytest.raises(RuntimeError, match="disconnected"):
        run_training(
            Mock(), Mock(), [], [], Mock(), "cpu", TrainingConfig(epochs=3), tmp_path
        )

    saved = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert [row["epoch"] for row in saved] == [1]


# CLF-03 controlled 512-token training additions -----------------------------------


def test_training_config_reads_default_yaml_and_validates_new_fields():
    cfg = TrainingConfig.from_yaml()
    assert cfg.model_name == "roberta-base"
    assert cfg.model_revision == "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
    assert cfg.max_length == 512
    assert cfg.selection_metric == "val_macro_f1_moral"
    assert cfg.weight_decay == pytest.approx(0.01)
    assert cfg.warmup_ratio == pytest.approx(0.1)
    assert cfg.max_grad_norm == pytest.approx(1.0)

    for bad in (
        {"max_length": True},
        {"batch_size": True},
        {"epochs": True},
        {"seed": True},
        {"weight_decay": -0.1},
        {"warmup_ratio": 1.0},
        {"max_grad_norm": 0.0},
        {"loss_weighting": "bogus"},
        {"model_revision": "main"},
    ):
        with pytest.raises(ValueError):
            TrainingConfig(**bad)


def test_compute_class_weights_favors_minority_and_normalizes_mean():
    records = [
        {"text": "a", "label": "NTA"},
        {"text": "b", "label": "NTA"},
        {"text": "c", "label": "NTA"},
        {"text": "d", "label": "NTA"},
        {"text": "e", "label": "INFO"},
    ]
    inv_sqrt = training.compute_class_weights(records, strategy="inverse-sqrt")
    inv_freq = training.compute_class_weights(records, strategy="inverse-freq")

    # Present classes are NTA (0) and INFO (4); absent classes get 0.0.
    assert inv_sqrt[4] == pytest.approx(2.0 * inv_sqrt[0])
    assert inv_freq[4] == pytest.approx(4.0 * inv_freq[0])
    assert (inv_sqrt[0] + inv_sqrt[4]) / 2 == pytest.approx(1.0)
    assert inv_sqrt[1] == inv_sqrt[2] == inv_sqrt[3] == 0.0


def test_train_one_epoch_applies_weighted_loss_grad_clip_and_scheduler(monkeypatch):
    recorded: dict[str, object] = {}
    weighted_loss = Mock()
    weighted_loss.item.return_value = 0.75

    torch_mod = ModuleType("torch")
    torch_mod.nn = SimpleNamespace(
        functional=SimpleNamespace(
            cross_entropy=lambda logits, labels, weight: (
                recorded.update(weight=weight) or weighted_loss
            )
        ),
        utils=SimpleNamespace(
            clip_grad_norm_=lambda params, max_norm: recorded.update(max_norm=max_norm)
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    model = Mock(return_value=SimpleNamespace(logits="raw-logits", loss=Mock()))
    model.parameters.return_value = ["p"]
    optimizer = Mock()
    scheduler = Mock()

    avg_loss = train_one_epoch(
        model,
        [{"labels": FakeTensor([0, 4])}],
        optimizer,
        "cpu",
        class_weights="weights-tensor",
        scheduler=scheduler,
        max_grad_norm=1.0,
    )

    assert avg_loss == pytest.approx(0.75)
    assert recorded == {"weight": "weights-tensor", "max_norm": 1.0}
    weighted_loss.backward.assert_called_once()
    optimizer.step.assert_called_once()
    scheduler.step.assert_called_once()

