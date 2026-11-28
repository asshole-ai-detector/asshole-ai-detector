"""RAG-04: validate the near-duplicate threshold on development pairs (Section 3.6).

Run after ``scripts/prepare_data.py``; reads only the development partition:
    uv sync --group data --group rag
    uv run python scripts/validate_semantic_threshold.py --data-dir artifacts/data

Writes ``semantic_threshold_validation.json`` (post IDs and scores only) next to
the data and prints the summary.
"""

import argparse
import json
from pathlib import Path

import yaml

from asshole_ai_detector.data.pipeline import load_prepared
from asshole_ai_detector.data.semantic_validation import validate_threshold
from asshole_ai_detector.rag.embeddings import EmbeddingConfig, load_qwen3_embedder


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG-04 threshold validation")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(config["splits"]["near_duplicate_cosine_threshold"])
    )
    seed = args.seed if args.seed is not None else config["project"]["seed"]

    output = args.data_dir / "semantic_threshold_validation.json"
    if output.exists():
        raise FileExistsError(f"{output} already exists; move it before re-running")
    development = load_prepared(args.data_dir).splits.development
    embedder = load_qwen3_embedder(EmbeddingConfig.from_mapping(config["rag"]))
    result = validate_threshold(development, embedder, threshold=threshold, seed=seed)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    summary = {k: v for k, v in result.items() if not k.endswith("_pairs")}
    print(json.dumps(summary, indent=2))
    print(f"\nFull results saved to: {output}")


if __name__ == "__main__":
    main()
