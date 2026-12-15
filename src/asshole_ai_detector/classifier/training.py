"""Five-class RoBERTa fine-tuning utilities (CLF-02).

Input rows contain prepared `text` and `label` values from CLF-01.
This module does not perform raw Scruples label conversion or calibration.

Checkpoints are selected on the 4-class moral-verdict macro-F1 (NTA, YTA, ESH,
NAH; Milestone 2 Section 4.5), because INFO is an internal clarification signal,
not a final verdict. The 5-class macro-F1 and per-class metrics are logged too.
"""

import json
import math
import os
import re
import shutil
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import yaml

from asshole_ai_detector.schemas.case import VERDICTS
from asshole_ai_detector.schemas.tools import CLASSIFIER_LABELS

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"
LABELS = tuple(CLASSIFIER_LABELS)
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {label: index for index, label in ID2LABEL.items()}
# The four moral verdicts used for Milestone 2 macro-F1 (INFO excluded).
MORAL_CLASS_IDS = tuple(LABEL2ID[label] for label in VERDICTS)
SELECTION_METRICS = ("val_macro_f1_moral", "val_macro_f1_all")
LOSS_WEIGHTINGS = ("none", "inverse-sqrt", "inverse-freq")


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = "roberta-base"
    max_length: int = 512
    learning_rate: float = 2e-5
    batch_size: int = 8
    epochs: int = 3
    seed: int = 42
    # Metric that decides which epoch is saved as the best checkpoint.
    selection_metric: str = "val_macro_f1_moral"
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float | None = 1.0
    loss_weighting: str = "none"
    model_revision: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name cannot be empty")
        if type(self.max_length) is not int or not 1 <= self.max_length <= 512:
            raise ValueError("max_length must be an integer between 1 and 512")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("Learning rate, batch size, and epochs must be positive")
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("Learning rate, batch size, and epochs must be positive")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if (
            not _is_real_number(self.learning_rate)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError(
                "Learning rate, batch size, and epochs must be positive"
            )
        if self.selection_metric not in SELECTION_METRICS:
            raise ValueError(
                f"selection_metric must be one of {SELECTION_METRICS}"
            )
        if (
            not _is_real_number(self.weight_decay)
            or not math.isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):
            raise ValueError("weight_decay must be a finite non-negative number")
        if (
            not _is_real_number(self.warmup_ratio)
            or not math.isfinite(self.warmup_ratio)
            or not 0.0 <= self.warmup_ratio < 1.0
        ):
            raise ValueError("warmup_ratio must be in [0.0, 1.0)")
        if self.max_grad_norm is not None and (
            not _is_real_number(self.max_grad_norm)
            or not math.isfinite(self.max_grad_norm)
            or self.max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm must be positive or None")
        if self.loss_weighting not in LOSS_WEIGHTINGS:
            raise ValueError(
                f"loss_weighting must be one of {LOSS_WEIGHTINGS}"
            )
        if self.model_revision is not None and (
            not isinstance(self.model_revision, str)
            or not re.fullmatch(r"[0-9a-f]{40}", self.model_revision)
        ):
            raise ValueError(
                "model_revision must be a pinned 40-character lowercase hex SHA or None"
            )

    @classmethod
    def from_mapping(
        cls, classifier_cfg: Mapping[str, Any], *, seed: int = 42
    ) -> Self:
        """Build from the ``classifier`` section of configs/default.yaml."""
        defaults = cls()
        configured_labels = classifier_cfg.get("labels")
        if configured_labels is not None and list(configured_labels) != list(LABELS):
            raise ValueError(
                f"Configured classifier labels {configured_labels!r} do not match {list(LABELS)!r}"
            )
        raw_grad_norm = classifier_cfg.get("max_grad_norm", defaults.max_grad_norm)
        max_grad_norm = (
            None
            if raw_grad_norm is None
            else (
                raw_grad_norm
                if isinstance(raw_grad_norm, bool)
                else float(raw_grad_norm)
            )
        )
        return cls(
            model_name=str(classifier_cfg.get("model_family", defaults.model_name)),
            max_length=classifier_cfg.get("tokenizer_max_length", defaults.max_length),
            learning_rate=classifier_cfg.get("learning_rate", defaults.learning_rate),
            batch_size=classifier_cfg.get("batch_size", defaults.batch_size),
            epochs=classifier_cfg.get("epochs", defaults.epochs),
            seed=seed,
            selection_metric=str(
                classifier_cfg.get("selection_metric", defaults.selection_metric)
            ),
            weight_decay=classifier_cfg.get("weight_decay", defaults.weight_decay),
            warmup_ratio=classifier_cfg.get("warmup_ratio", defaults.warmup_ratio),
            max_grad_norm=max_grad_norm,
            loss_weighting=str(
                classifier_cfg.get("loss_weighting", defaults.loss_weighting)
            ),
            model_revision=classifier_cfg.get("model_revision", defaults.model_revision),
        )

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> Self:
        with Path(path).open(encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        project = config.get("project") or {}
        seed = project.get("seed", 42)
        return cls.from_mapping(config.get("classifier") or {}, seed=seed)

def inverse_sqrt_sample_weights(
    records: list[dict[str, str]],
) -> list[float]:
    """Compute sampling weights that favor minority classes."""
    if not records:
        raise ValueError("Training records cannot be empty")

    labels = [record.get("label") for record in records]

    # isinstance first, so unhashable values raise ValueError, not TypeError.
    if any(
        not isinstance(label, str) or label not in LABEL2ID
        for label in labels
    ):
        raise ValueError("Invalid training label")

    counts = Counter(labels)

    return [
        1.0 / (counts[label] ** 0.5)
        for label in labels
    ]

def compute_class_weights(
    records: list[dict[str, str]],
    *,
    strategy: str = "inverse-sqrt",
) -> list[float]:
    """Compute per-class loss weights ordered by ``LABELS``, mean-normalized to 1.0."""
    if strategy not in ("inverse-sqrt", "inverse-freq"):
        raise ValueError(f"Unsupported class-weight strategy: {strategy!r}")
    if not records:
        raise ValueError("Training records cannot be empty")

    labels = [record.get("label") for record in records]
    if any(
        not isinstance(label, str) or label not in LABEL2ID
        for label in labels
    ):
        raise ValueError("Invalid training label")

    counts = Counter(labels)
    raw: list[float] = []
    for label in LABELS:
        count = counts.get(label, 0)
        if count == 0:
            raw.append(0.0)
        elif strategy == "inverse-sqrt":
            raw.append(1.0 / math.sqrt(count))
        else:
            raw.append(1.0 / count)

    present = [value for value in raw if value > 0.0]
    mean_weight = sum(present) / len(present)
    return [value / mean_weight for value in raw]


def create_linear_warmup_scheduler(
    optimizer: Any,
    *,
    total_steps: int,
    warmup_ratio: float,
) -> Any:
    """Linear LR warmup over ``warmup_ratio`` of steps followed by linear decay."""
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps must be a positive integer")
    if (
        not _is_real_number(warmup_ratio)
        or not math.isfinite(warmup_ratio)
        or not 0.0 <= warmup_ratio < 1.0
    ):
        raise ValueError("warmup_ratio must be in [0.0, 1.0)")

    import torch

    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        remaining = max(1, total_steps - warmup_steps)
        progress = max(0, current_step - warmup_steps)
        return max(0.0, 1.0 - float(progress) / float(remaining))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def create_model(config: TrainingConfig) -> Any:
    """Initialize an uncalibrated five-class classifier."""
    from transformers import AutoModelForSequenceClassification

    kwargs: dict[str, Any] = {
        "num_labels": len(LABELS),
        "id2label": ID2LABEL,
        "label2id": LABEL2ID,
    }
    if config.model_revision is not None:
        kwargs["revision"] = config.model_revision
    return AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        **kwargs,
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


def _check_label_ids(y_true: list[int], y_pred: list[int]) -> None:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError(
            "True and predicted labels must have equal nonzero lengths"
        )

    if any(label not in ID2LABEL for label in y_true + y_pred):
        raise ValueError("Invalid classifier class ID")


def per_class_metrics(
    y_true: list[int], y_pred: list[int]
) -> dict[str, dict[str, float | int]]:
    """Precision, recall, F1, support and prediction count for every class.

    Absent classes score 0, so a collapsed model cannot look better than it is.
    """
    _check_label_ids(y_true, y_pred)

    metrics = {}

    for class_id, label in ID2LABEL.items():
        tp = sum(a == class_id and b == class_id for a, b in zip(y_true, y_pred))
        fp = sum(a != class_id and b == class_id for a, b in zip(y_true, y_pred))
        fn = sum(a == class_id and b != class_id for a, b in zip(y_true, y_pred))

        metrics[label] = {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": (2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0,
            "support": tp + fn,
            "predicted": tp + fp,
        }

    return metrics


def macro_f1(
    y_true: list[int],
    y_pred: list[int],
    class_ids: tuple[int, ...] | None = None,
) -> float:
    """Macro-F1 over ``class_ids`` (default: all five classes).

    Use ``MORAL_CLASS_IDS`` for the Milestone 2 4-class moral-verdict score;
    INFO examples still count as errors for the moral classes they are
    confused with.
    """
    metrics = per_class_metrics(y_true, y_pred)
    ids = tuple(range(len(LABELS))) if class_ids is None else class_ids

    return sum(metrics[ID2LABEL[class_id]]["f1"] for class_id in ids) / len(ids)


def confusion_matrix(
    y_true: list[int], y_pred: list[int]
) -> dict[str, dict[str, int]]:
    """Counts by true label (rows) and predicted label (columns)."""
    _check_label_ids(y_true, y_pred)

    matrix = {true: dict.fromkeys(LABELS, 0) for true in LABELS}

    for a, b in zip(y_true, y_pred):
        matrix[ID2LABEL[a]][ID2LABEL[b]] += 1

    return matrix


def train_one_epoch(
    model: Any,
    loader: Any,
    optimizer: Any,
    device: str,
    *,
    class_weights: Any = None,
    scheduler: Any = None,
    max_grad_norm: float | None = None,
) -> float:
    """Train the model for one epoch with optional weighted loss, clipping, and LR schedule."""
    if max_grad_norm is not None and (
        not _is_real_number(max_grad_norm)
        or not math.isfinite(max_grad_norm)
        or max_grad_norm <= 0
    ):
        raise ValueError("max_grad_norm must be positive or None")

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
        if class_weights is not None:
            import torch

            step_loss = torch.nn.functional.cross_entropy(
                result.logits,
                batch["labels"],
                weight=class_weights,
            )
        else:
            step_loss = result.loss

        step_loss.backward()
        if max_grad_norm is not None:
            import torch

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        n = batch["labels"].shape[0]
        loss_sum += step_loss.item() * n
        count += n

    if count == 0:
        raise ValueError("Training loader cannot be empty")

    return loss_sum / count


def evaluate_one_epoch(
    model: Any,
    loader: Any,
    device: str,
    *,
    return_outputs: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return uncalibrated validation metrics (and, optionally, every output).

    Outputs are one row per validation example, in loader order: true label,
    predicted label and the five raw logits.
    """
    import torch

    model.eval()

    loss_sum = 0.0
    count = 0
    actual, predicted, logits = [], [], []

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
            if return_outputs:
                logits.extend(output.logits.float().cpu().tolist())

    if count == 0:
        raise ValueError("Validation loader cannot be empty")

    metrics = {
        "loss": loss_sum / count,
        "accuracy": sum(
            a == b for a, b in zip(actual, predicted)
        ) / count,
        "macro_f1_moral": macro_f1(actual, predicted, MORAL_CLASS_IDS),
        "macro_f1_all": macro_f1(actual, predicted),
        "per_class": per_class_metrics(actual, predicted),
        "confusion": confusion_matrix(actual, predicted),
    }

    if not return_outputs:
        return metrics

    outputs = [
        {
            "index": index,
            "label": ID2LABEL[true],
            "prediction": ID2LABEL[pred],
            "logits": row,
        }
        for index, (true, pred, row) in enumerate(zip(actual, predicted, logits))
    ]
    return metrics, outputs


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

    if not isinstance(metadata, dict):
        raise TypeError("Checkpoint metadata must be a JSON object")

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
        or dict(model.config.label2id) != LABEL2ID
        or model.config.num_labels != len(LABELS)
    ):
        raise ValueError(
            "Checkpoint model output classes are incompatible"
        )

    return model, tokenizer, metadata


def _write_json(path: Path, data: Any) -> None:
    """Write via a temporary file, so a disconnect never leaves half a file."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _replace_best_checkpoint(
    output_dir: Path,
    model: Any,
    tokenizer: Any,
    config: TrainingConfig,
    history: list[dict[str, Any]],
    run_info: dict[str, Any] | None,
) -> None:
    """Save into a fresh folder, then swap it in, so no stale files remain."""
    staging = output_dir / "best.saving"
    best = output_dir / "best"

    if staging.exists():
        shutil.rmtree(staging)

    save_checkpoint(model, tokenizer, staging, config, history, run_info)

    if best.exists():
        shutil.rmtree(best)

    staging.rename(best)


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
    *,
    class_weights: Any = None,
    scheduler: Any = None,
    max_grad_norm: float | None = None,
) -> list[dict[str, Any]]:
    """Train, validate every epoch and keep the best checkpoint.

    ``config.selection_metric`` (default: 4-class moral macro-F1) decides the
    best epoch. After every epoch, ``history.json`` and the validation outputs
    (``validation_outputs/epoch_N.jsonl``) are written, so metrics can be
    recomputed and a Colab disconnect does not lose finished epochs.
    """
    output_dir = Path(output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}"
        )

    outputs_dir = output_dir / "validation_outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_score = -1.0

    for epoch in range(1, config.epochs + 1):
        if class_weights is None and scheduler is None and max_grad_norm is None:
            loss = train_one_epoch(
                model, train_loader, optimizer, device
            )
        else:
            loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                class_weights=class_weights,
                scheduler=scheduler,
                max_grad_norm=max_grad_norm,
            )
        validation, outputs = evaluate_one_epoch(
            model, val_loader, device, return_outputs=True
        )

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": loss,
            "val_loss": validation["loss"],
            "val_accuracy": validation["accuracy"],
            "val_macro_f1_moral": validation["macro_f1_moral"],
            "val_macro_f1_all": validation["macro_f1_all"],
            "val_per_class": validation["per_class"],
            "val_confusion": validation["confusion"],
        }

        history.append(row)

        with (outputs_dir / f"epoch_{epoch}.jsonl").open(
            "w", encoding="utf-8"
        ) as file:
            for item in outputs:
                file.write(json.dumps(item) + "\n")

        print(
            f"Epoch {epoch}/{config.epochs}: "
            f"train_loss={loss:.4f}, "
            f"val_loss={validation['loss']:.4f}, "
            f"val_accuracy={validation['accuracy']:.4f}, "
            f"val_macro_f1_moral={validation['macro_f1_moral']:.4f}, "
            f"val_macro_f1_all={validation['macro_f1_all']:.4f}"
        )

        score = row[config.selection_metric]

        if score > best_score:
            best_score = score
            row["selected_as_best"] = True

            _replace_best_checkpoint(
                output_dir, model, tokenizer, config, history, run_info
            )

        _write_json(output_dir / "history.json", history)

    return history
