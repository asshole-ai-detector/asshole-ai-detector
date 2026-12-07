
"""Five-class RoBERTa fine-tuning utilities (CLF-02).

Input rows contain prepared `text` and `label` values from CLF-01.
This module does not perform raw Scruples label conversion or calibration.
"""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from asshole_ai_detector.schemas.tools import CLASSIFIER_LABELS

LABELS = tuple(CLASSIFIER_LABELS)
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {label: index for index, label in ID2LABEL.items()}


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = "roberta-base"
    max_length: int = 512
    learning_rate: float = 2e-5
    batch_size: int = 8
    epochs: int = 3
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name cannot be empty")
        if not 1 <= self.max_length <= 512:
            raise ValueError("max_length must be between 1 and 512")
        if self.learning_rate <= 0 or self.batch_size < 1 or self.epochs < 1:
            raise ValueError(
                "Learning rate, batch size, and epochs must be positive"
            )

def inverse_sqrt_sample_weights(
    records: list[dict[str, str]],
) -> list[float]:
    """Compute sampling weights that favor minority classes."""
    if not records:
        raise ValueError("Training records cannot be empty")

    labels = [record.get("label") for record in records]

    if any(label not in LABEL2ID for label in labels):
        raise ValueError("Invalid training label")

    counts = Counter(labels)

    return [
        1.0 / (counts[label] ** 0.5)
        for label in labels
    ]

def create_model(config: TrainingConfig) -> Any:
    """Initialize an uncalibrated five-class classifier."""
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )


def collate_batch(
    rows: list[dict[str, Any]], tokenizer: Any, config: TrainingConfig
) -> dict[str, Any]:
    """Tokenize a batch and produce tensors, with dynamic padding."""
    import torch

    if not rows:
        raise ValueError("Batch cannot be empty")

    texts = []
    numeric_labels = []

    for row in rows:
        text, label = row.get("text"), row.get("label")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each prepared example needs non-empty text")

        if not isinstance(label, str) or label not in LABEL2ID:
            raise ValueError(
                f"Unknown prepared classifier label: {label!r}"
            )

        texts.append(text)
        numeric_labels.append(LABEL2ID[label])

    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=config.max_length,
        return_tensors="pt",
    )

    batch["labels"] = torch.tensor(
        numeric_labels,
        dtype=torch.long,
    )

    return dict(batch)


def macro_f1(y_true: list[int], y_pred: list[int]) -> float:
    """Macro-F1 over all five classes, including missing rare classes."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError(
            "True and predicted labels must have equal nonzero lengths"
        )

    if any(label not in ID2LABEL for label in y_true + y_pred):
        raise ValueError("Invalid classifier class ID")

    scores = []

    for class_id in range(len(LABELS)):
        tp = sum(
            a == class_id and b == class_id
            for a, b in zip(y_true, y_pred)
        )
        fp = sum(
            a != class_id and b == class_id
            for a, b in zip(y_true, y_pred)
        )
        fn = sum(
            a == class_id and b != class_id
            for a, b in zip(y_true, y_pred)
        )

        denominator = 2 * tp + fp + fn
        scores.append(
            (2 * tp / denominator) if denominator else 0.0
        )

    return sum(scores) / len(LABELS)


def train_one_epoch(
    model: Any,
    loader: Any,
    optimizer: Any,
    device: str,
) -> float:
    """Train the model for one epoch."""
    model.train()

    loss_sum = 0.0
    count = 0

    for batch in loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        result = model(**batch)
        result.loss.backward()
        optimizer.step()

        n = batch["labels"].shape[0]
        loss_sum += result.loss.item() * n
        count += n

    if count == 0:
        raise ValueError("Training loader cannot be empty")

    return loss_sum / count


def evaluate_one_epoch(
    model: Any,
    loader: Any,
    device: str,
) -> dict[str, float]:
    """Return uncalibrated validation loss, accuracy and macro-F1."""
    import torch

    model.eval()

    loss_sum = 0.0
    count = 0
    actual, predicted = [], []

    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            output = model(**batch)

            if output.logits.shape[-1] != len(LABELS):
                raise ValueError(
                    "Classifier must produce exactly five logits"
                )

            n = batch["labels"].shape[0]
            loss_sum += output.loss.item() * n
            count += n

            actual.extend(batch["labels"].tolist())
            predicted.extend(
                output.logits.argmax(dim=-1).tolist()
            )

    if count == 0:
        raise ValueError("Validation loader cannot be empty")

    return {
        "loss": loss_sum / count,
        "accuracy": sum(
            a == b for a, b in zip(actual, predicted)
        ) / count,
        "macro_f1": macro_f1(actual, predicted),
    }


def save_checkpoint(
    model: Any,
    tokenizer: Any,
    directory: str | Path,
    config: TrainingConfig,
    history: list[dict[str, int | float]],
    run_info: dict[str, Any] | None = None,
) -> Path:
    """Save inference-ready weights and reproducibility information."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(
        directory,
        safe_serialization=True,
    )
    tokenizer.save_pretrained(directory)

    metadata = {
        "labels": list(LABELS),
        "label2id": LABEL2ID,
        "training_config": asdict(config),
        "history_at_save": history,
        "run_info": run_info or {},
        "probabilities_calibrated": False,
    }

    (directory / "training_metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return directory


def load_checkpoint(
    directory: str | Path,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load a local checkpoint, rejecting incompatible label mappings."""
    directory = Path(directory)
    path = directory / "training_metadata.json"

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint metadata: {path}"
        )

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    if (
        metadata.get("labels") != list(LABELS)
        or metadata.get("label2id") != LABEL2ID
    ):
        raise ValueError(
            "Checkpoint class mapping does not match project schemas"
        )

    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        directory,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        directory,
        local_files_only=True,
    )

    saved_labels = {
        int(key): value
        for key, value in model.config.id2label.items()
    }

    if (
        saved_labels != ID2LABEL
        or model.config.num_labels != len(LABELS)
    ):
        raise ValueError(
            "Checkpoint model output classes are incompatible"
        )

    return model, tokenizer, metadata


def run_training(
    model: Any,
    tokenizer: Any,
    train_loader: Any,
    val_loader: Any,
    optimizer: Any,
    device: str,
    config: TrainingConfig,
    output_dir: str | Path,
    run_info: dict[str, Any] | None = None,
) -> list[dict[str, int | float]]:
    """Train, validate every epoch and save the best validation macro-F1."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, int | float]] = []
    best_score = -1.0

    for epoch in range(1, config.epochs + 1):
        loss = train_one_epoch(
            model, train_loader, optimizer, device
        )
        validation = evaluate_one_epoch(
            model, val_loader, device
        )

        row: dict[str, int | float] = {
            "epoch": epoch,
            "train_loss": loss,
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
            "val_macro_f1": validation["macro_f1"],
        }

        history.append(row)

        print(
            f"Epoch {epoch}/{config.epochs}: "
            f"train_loss={loss:.4f}, "
            f"val_loss={validation['loss']:.4f}, "
            f"val_accuracy={validation['accuracy']:.4f}, "
            f"val_macro_f1={validation['macro_f1']:.4f}"
        )

        if validation["macro_f1"] > best_score:
            best_score = validation["macro_f1"]

            save_checkpoint(
                model,
                tokenizer,
                output_dir / "best",
                config,
                history,
                run_info,
            )

    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    return history
