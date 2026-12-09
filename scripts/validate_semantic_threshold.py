"""RAG-04: validate the near-duplicate threshold on reviewed development pairs.

Use a preprocessing run WITHOUT ``--semantic-dedup`` (otherwise the check is
circular). Needs ``uv sync --group data --group rag``.

1. Build candidate pairs (PRIVATE file with narratives, for reviewers):
       uv run python scripts/validate_semantic_threshold.py candidates \
           --data-dir artifacts/data-exact --review artifacts/semantic_review.json
2. Label every pair in the review file "duplicate" or "not_duplicate".
3. Evaluate the threshold on the labelled pairs:
       uv run python scripts/validate_semantic_threshold.py evaluate \
           --data-dir artifacts/data-exact --review artifacts/semantic_review.json

Step 3 writes ``semantic_threshold_validation.json`` (IDs, labels and scores
only) into the data folder and prints the summary.
"""

import argparse
import json
from pathlib import Path

import yaml

from asshole_ai_detector.data.pipeline import load_prepared
from asshole_ai_detector.data.semantic_provenance import tuning_inventory
from asshole_ai_detector.data.semantic_validation import (
    DEFAULT_SAMPLE_SIZE,
    build_review_candidates,
    ensure_not_semantically_filtered,
    evaluate_reviewed_pairs,
)
from asshole_ai_detector.rag.embeddings import EmbeddingConfig, load_qwen3_embedder


def _write_new(path: Path, data: dict) -> None:
    if path.exists():
        raise FileExistsError(f"{path} already exists; move it before re-running")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG-04 threshold validation")
    parser.add_argument("step", choices=("register", "candidates", "evaluate"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data-exact"))
    parser.add_argument(
        "--review", type=Path, default=Path("artifacts/semantic_review.json")
    )
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prepared = load_prepared(args.data_dir)
    ensure_not_semantically_filtered(prepared.report)
    development = prepared.splits.development
    inventory = tuning_inventory(prepared)
    inventory_path = args.data_dir / "semantic_tuning_inventory.json"
    if inventory_path.exists():
        if json.loads(inventory_path.read_text(encoding="utf-8")) != inventory:
            raise ValueError("Persisted tuning inventory differs from this export")
    elif args.step in ("register", "candidates"):
        # Reserve development before any pair is exposed, including failed reviews.
        _write_new(inventory_path, inventory)
    else:
        raise ValueError("Create candidates and their tuning inventory first")
    if args.step == "register":
        print(f"Tuning inventory saved to: {inventory_path}")
        return
    embedder = load_qwen3_embedder(EmbeddingConfig.from_mapping(config["rag"]))

    if args.step == "candidates":
        review = build_review_candidates(
            development,
            embedder,
            sample_size=args.sample_size,
            seed=config["project"]["seed"],
        )
        review["tuning_inventory_id"] = inventory["inventory_id"]
        _write_new(args.review, review)
        print(f"{len(review['candidates'])} pairs to label in: {args.review}")
        print("PRIVATE: contains narratives; keep it out of Git.")
        return

    threshold = (
        args.threshold
        if args.threshold is not None
        else float(config["splits"]["near_duplicate_cosine_threshold"])
    )
    review = json.loads(args.review.read_text(encoding="utf-8"))
    if review.get("tuning_inventory_id") != inventory["inventory_id"]:
        raise ValueError("Review belongs to a different tuning inventory")
    result = evaluate_reviewed_pairs(review, development, embedder, threshold=threshold)
    result["tuning_inventory_id"] = inventory["inventory_id"]
    output = args.data_dir / "semantic_threshold_validation.json"
    _write_new(output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, indent=2))
    print(f"\nFull results saved to: {output}")


if __name__ == "__main__":
    main()
