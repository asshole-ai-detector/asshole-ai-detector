
"""Run CLF-02 with CLF-01-prepared JSONL records: {text, label}."""

import argparse
import hashlib
import json
import random
from collections import Counter
from functools import partial
from pathlib import Path

from asshole_ai_detector.classifier.data import load_classifier_records
from asshole_ai_detector.classifier.training import (
    LABEL2ID,
    LABELS,
    TrainingConfig,
    collate_batch,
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
    """Reject exact story overlap between train and validation."""

    def fingerprint(text: str) -> str:
        return hashlib.sha256(
            text.strip().casefold().encode("utf-8")
        ).hexdigest()

    train_texts = {
        fingerprint(item["text"])
        for item in train
    }
    validation_texts = {
        fingerprint(item["text"])
        for item in validation
    }

    overlap = train_texts & validation_texts

    if overlap:
        raise ValueError(
            f"Train/validation text overlap: "
            f"{len(overlap)} duplicates"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a five-class RoBERTa"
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
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)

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

    args = parser.parse_args()

    import torch
    import transformers
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from transformers import AutoTokenizer

    config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        seed=args.seed,
    )

    if args.prepared_data_dir is not None:
        if args.train_jsonl or args.val_jsonl:
            parser.error("Choose either prepared-data-dir or JSONL paths")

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

        train_records = load_jsonl(train_path)
        val_records = load_jsonl(val_path)

    check_no_exact_overlap(train_records, val_records)

    random.seed(config.seed)
    torch.manual_seed(config.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name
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
    )

    val_loader = DataLoader(
        val_records,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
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
        "train_sha256": sha256_file(train_path),
        "val_sha256": sha256_file(val_path),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "device": device,
        "gpu": (
            torch.cuda.get_device_name(0)
            if device == "cuda"
            else None
        ),
        "model_revision": getattr(
            model.config,
            "_commit_hash",
            None,
        ),
        "sampling_strategy": args.sampling,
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
    )

    print(
        f"Finished {len(history)} epochs; "
        f"best checkpoint: {args.output_dir / 'best'}"
    )


if __name__ == "__main__":
    main()
