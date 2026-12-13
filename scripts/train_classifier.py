"""Run CLF-02 with CLF-01-prepared JSONL records: {text, label}."""

import argparse
import hashlib
import json
import random
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

from asshole_ai_detector.classifier.data import (
    load_classifier_records,
    text_fingerprint,
)
from asshole_ai_detector.classifier.training import (
    DEFAULT_CONFIG_PATH, 
    LABEL2ID,
    LABELS,
    LOSS_WEIGHTINGS,
    TrainingConfig,
    collate_batch,
    compute_class_weights,
    create_linear_warmup_scheduler,
    create_model,
    inverse_sqrt_sample_weights,
    run_training,
)


def load_jsonl(path: Path) -> list[dict[str, str]]:
    """Read prepared classifier examples."""
    records = []

    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            row = json.loads(line)

            if not isinstance(row, dict):
                raise TypeError(
                    f"{path}:{line_number}: expected JSON object"
                )

            text, label = row.get("text"), row.get("label")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"{path}:{line_number}: missing text"
                )

            if not isinstance(label, str) or label not in LABEL2ID:
                raise ValueError(
                    f"{path}:{line_number}: "
                    f"invalid prepared label {label!r}"
                )

            records.append({
                "text": text,
                "label": label,
            })

    if not records:
        raise ValueError(f"No usable examples in {path}")

    return records


def sha256_file(path: Path) -> str:
    """Fingerprint a prepared dataset file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def check_no_exact_overlap(
    train: list[dict],
    validation: list[dict],
) -> None:
    """Reject exact story overlap between train and validation.

    Uses the CLF-01 fingerprint (HTML entities, case and whitespace normalized),
    so trivially different copies of a story are caught too.
    """
    train_texts = {
        text_fingerprint(item["text"])
        for item in train
    }
    validation_texts = {
        text_fingerprint(item["text"])
        for item in validation
    }

    overlap = train_texts & validation_texts

    if overlap:
        raise ValueError(
            f"Train/validation text overlap: "
            f"{len(overlap)} duplicates"
        )


CHECKED_OVERLAP = "checked_exact_ids_and_text"


def read_prepared_manifest(
    prepared_dir: Path, *, allow_unchecked_overlap: bool = False
) -> dict[str, Any]:
    """Provenance from the CLF-01 manifest, for ``training_metadata.json``.

    Fails unless the Golden/development overlap check was run during CLF-01
    preparation, or the caller explicitly accepts unchecked data.
    """
    manifest = json.loads(
        (prepared_dir / "classifier_manifest.json").read_text(encoding="utf-8")
    )
    overlap = manifest.get("aita_overlap") or {}

    if overlap.get("status") != CHECKED_OVERLAP:
        message = (
            "CLF-01 data was prepared without the AITA Golden/development "
            "overlap check (status: "
            f"{overlap.get('status')!r}); rerun prepare_classifier_data.py "
            "with --aita-prepared-dir"
        )
        if not allow_unchecked_overlap:
            raise ValueError(message)
        print(f"WARNING: {message}")

    return {
        "prepared_manifest_id": manifest.get("manifest_id"),
        "aita_overlap": overlap,
    }


def resolve_device(requested: str, torch_module: Any) -> str:
    """Resolve ``auto``/``cuda``/``cpu`` device with fail-fast CUDA check."""
    if requested == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch_module.cuda.is_available():
        raise RuntimeError(
            "CUDA not detected. Pass --device cpu or attach a GPU runtime."
        )
    return requested


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a five-class RoBERTa verdict classifier"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML config (defaults to configs/default.yaml)",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        required=False,
    )
    parser.add_argument(
        "--val-jsonl",
        type=Path,
        required=False,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/classifier/roberta-initial"),
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--model-revision", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=None,
        help="Gradient clipping norm (pass 0 to disable clipping)",
    )

    parser.add_argument(
        "--prepared-data-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--sampling",
        choices=("natural", "inverse-sqrt"),
        default="natural",
        help="Training sampling strategy",
    )
    parser.add_argument(
        "--loss-weighting",
        choices=LOSS_WEIGHTINGS,
        default=None,
        help="Class-weighted cross-entropy loss strategy",
    )
    parser.add_argument(
        "--selection-metric",
        choices=("val_macro_f1_moral", "val_macro_f1_all"),
        default=None,
        help="Best-checkpoint metric (default from config: val_macro_f1_moral)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to train on: auto, cuda, cuda:N, or cpu",
    )
    parser.add_argument(
        "--allow-unchecked-aita-overlap",
        action="store_true",
        help="Train even if CLF-01 data skipped the Golden/dev overlap check",
    )

    args = parser.parse_args()

    defaults = TrainingConfig.from_yaml(args.config)
    max_grad_norm: float | None
    if args.max_grad_norm is None:
        max_grad_norm = defaults.max_grad_norm
    elif args.max_grad_norm == 0:
        max_grad_norm = None
    else:
        max_grad_norm = args.max_grad_norm

    config = TrainingConfig(
        model_name=defaults.model_name if args.model_name is None else args.model_name,
        model_revision=(
            defaults.model_revision
            if args.model_revision is None
            else args.model_revision
        ),
        epochs=defaults.epochs if args.epochs is None else args.epochs,
        batch_size=defaults.batch_size if args.batch_size is None else args.batch_size,
        learning_rate=(
            defaults.learning_rate
            if args.learning_rate is None
            else args.learning_rate
        ),
        max_length=defaults.max_length if args.max_length is None else args.max_length,
        seed=defaults.seed if args.seed is None else args.seed,
        selection_metric=(
            defaults.selection_metric
            if args.selection_metric is None
            else args.selection_metric
        ),
        weight_decay=(
            defaults.weight_decay if args.weight_decay is None else args.weight_decay
        ),
        warmup_ratio=(
            defaults.warmup_ratio if args.warmup_ratio is None else args.warmup_ratio
        ),
        max_grad_norm=max_grad_norm,
        loss_weighting=(
            defaults.loss_weighting
            if args.loss_weighting is None
            else args.loss_weighting
        ),
    )

    import torch
    import transformers
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from transformers import AutoTokenizer

    if args.prepared_data_dir is not None:
        if args.train_jsonl or args.val_jsonl:
            parser.error("Choose either prepared-data-dir or JSONL paths")

        provenance = read_prepared_manifest(
            args.prepared_data_dir,
            allow_unchecked_overlap=args.allow_unchecked_aita_overlap,
        )
        train_path = args.prepared_data_dir / "classifier_train.jsonl"
        val_path = args.prepared_data_dir / "classifier_validation.jsonl"

        train_records = [
            {"text": row.text, "label": row.label}
            for row in load_classifier_records(args.prepared_data_dir, "train")
        ]

        val_records = [
            {"text": row.text, "label": row.label}
            for row in load_classifier_records(args.prepared_data_dir, "validation")
        ]
    else:
        if args.train_jsonl is None or args.val_jsonl is None:
            parser.error("Provide both train-jsonl and val-jsonl")

        train_path = args.train_jsonl
        val_path = args.val_jsonl
        # Raw JSONL has no CLF-01 manifest: overlap with AITA is unknown.
        print("WARNING: JSONL input has no CLF-01 manifest; AITA overlap not verified")
        provenance = {
            "prepared_manifest_id": None,
            "aita_overlap": {"status": "unknown_jsonl_input"},
        }

        train_records = load_jsonl(train_path)
        val_records = load_jsonl(val_path)

    check_no_exact_overlap(train_records, val_records)

    random.seed(config.seed)
    torch.manual_seed(config.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = resolve_device(args.device, torch)

    tokenizer_kwargs: dict[str, Any] = {}
    if config.model_revision is not None:
        tokenizer_kwargs["revision"] = config.model_revision
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        **tokenizer_kwargs,
    )
    model = create_model(config).to(device)

    collator = partial(
        collate_batch,
        tokenizer=tokenizer,
        config=config,
    )

    sampler = None

    if args.sampling == "inverse-sqrt":
        weights = inverse_sqrt_sample_weights(train_records)

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_records),
            replacement=True,
            generator=torch.Generator().manual_seed(config.seed),
        )

    train_loader = DataLoader(
        train_records,
        batch_size=config.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        collate_fn=collator,
        # Seeded shuffling for natural sampling too (the sampler has its own).
        generator=torch.Generator().manual_seed(config.seed),
    )

    val_loader = DataLoader(
        val_records,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    class_weight_values: list[float] | None = None
    class_weight_tensor: Any = None
    if config.loss_weighting != "none":
        class_weight_values = compute_class_weights(
            train_records, strategy=config.loss_weighting
        )
        class_weight_tensor = torch.tensor(
            class_weight_values,
            dtype=torch.float32,
            device=device,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    total_steps = max(1, len(train_loader) * config.epochs)
    scheduler = create_linear_warmup_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_ratio=config.warmup_ratio,
    )

    print(
        f"Device: {device} | "
        f"train: {len(train_records)} | "
        f"validation: {len(val_records)}"
    )

    for name, records in (
        ("train", train_records),
        ("val", val_records),
    ):
        counts = Counter(
            item["label"]
            for item in records
        )
        distribution = {
            label: counts[label]
            for label in LABELS
        }

        print(f"{name} distribution: {distribution}")

    run_info = {
        "config_path": str(args.config),
        "train_sha256": sha256_file(train_path),
        "val_sha256": sha256_file(val_path),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "device": device,
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.startswith("cuda")
            else None
        ),
        "model_revision": getattr(
            model.config,
            "_commit_hash",
            config.model_revision,
        ),
        "sampling_strategy": args.sampling,
        "loss_weighting": config.loss_weighting,
        "class_weights": class_weight_values,
        "weight_decay": config.weight_decay,
        "warmup_ratio": config.warmup_ratio,
        "max_grad_norm": config.max_grad_norm,
        "selection_metric": config.selection_metric,
        **provenance,
    }

    history = run_training(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        config=config,
        output_dir=args.output_dir,
        run_info=run_info,
        class_weights=class_weight_tensor,
        scheduler=scheduler,
        max_grad_norm=config.max_grad_norm,
    )

    print(
        f"Finished {len(history)} epochs; "
        f"best checkpoint: {args.output_dir / 'best'}"
    )


if __name__ == "__main__":
    main()
