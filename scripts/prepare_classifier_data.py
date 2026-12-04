"""Download pinned Scruples Anecdotes splits and prepare CLF-01 training artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from asshole_ai_detector.classifier.data import (
    LABELS,
    SOURCE_DATASET,
    SOURCE_REVISION,
    TOKENIZER_MAX_LENGTH,
    aita_text_fingerprint,
    export_scruples,
    prepare_scruples,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/clf-01-scruples-v1")
    )
    parser.add_argument(
        "--aita-prepared-dir",
        type=Path,
        help=(
            "Optional verified DATA-05 export; exclude its Golden/dev IDs "
            "and exact texts"
        ),
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    source = config["data_sources"]["scruples"]
    clf = config["classifier"]
    if source != {"hf_dataset": SOURCE_DATASET, "revision": SOURCE_REVISION}:
        raise ValueError("Scruples source/revision differs from pinned CLF-01 contract")
    if (
        tuple(clf["labels"]) != LABELS
        or clf["tokenizer_max_length"] != TOKENIZER_MAX_LENGTH
    ):
        raise ValueError(
            "Classifier label order or RoBERTa token limit differs from CLF-01"
        )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")

    excluded_ids = excluded_fingerprints = manifest_id = None
    if args.aita_prepared_dir is not None:
        from asshole_ai_detector.data.pipeline import load_prepared

        aita = load_prepared(args.aita_prepared_dir, strict=True)
        protected = [*aita.splits.held_out, *aita.splits.development]
        excluded_ids = {case.post_id for case in protected}
        excluded_fingerprints = {
            aita_text_fingerprint(f"{case.title}\n{case.text}")
            for case in protected
        }
        manifest_id = aita.splits.manifest.manifest_id

    from datasets import load_dataset

    # Explicit file-to-split mapping: the upstream 'dev' JSONL is validation.
    data = load_dataset(
        SOURCE_DATASET,
        revision=SOURCE_REVISION,
        data_files={
            "train": "train.scruples-anecdotes.jsonl",
            "validation": "dev.scruples-anecdotes.jsonl",
            "test": "test.scruples-anecdotes.jsonl",
        },
    )
    prepared = prepare_scruples(
        data,
        source_revision=SOURCE_REVISION,
        protected_post_ids=excluded_ids,
        protected_text_fingerprints=excluded_fingerprints,
        aita_manifest_id=manifest_id,
    )
    export_scruples(prepared, args.output_dir)
    print(f"Prepared CLF-01 data in {args.output_dir}")
    print(json.dumps({
        "counts": {
            split: prepared.report["splits"][split]["class_counts"]
            for split in ("train", "validation", "test")
        },
        "rejections": {
            split: prepared.report["splits"][split]["reject_reasons"]
            for split in ("train", "validation", "test")
        },
        "warnings": prepared.report["warnings"],
    }, indent=2))


if __name__ == "__main__":
    main()
