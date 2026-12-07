"""Experimental RAG-04 two-stage duplicate verifier (does NOT change splits).

Scores the private human-review pairs with Qwen3-Reranker-0.6B in BOTH directions
and compares results to the saved embedding-cosine baseline. Output has no
story text. Read docs/data/semantic_pair_verifier_experiment.md before using.

Example (Colab GPU, run from project root):
    uv run python scripts/experiment_semantic_verifier.py \
      --review artifacts/colab-semantic-review.json \
      --baseline artifacts/colab-data-exact/semantic_threshold_validation.json \
      --output artifacts/pair-verifier-trial.json
"""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from asshole_ai_detector.data.pair_verifier_experiment import (
    check_review_and_baseline,
    experiment_summary,
)

MODEL = "Qwen/Qwen3-Reranker-0.6B"
INSTRUCTION = (
    "Decide whether the two descriptions refer to the SAME SPECIFIC real-world "
    "incident/conflict, even if details are summarized or wording is changed. "
    "They are NOT the same if they merely share a topic or scenario. "
    "Look for matching participants, central actions, and outcomes."
)


def read_json(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return obj


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True, help="PRIVATE labelled review JSON, not the CSV")
    parser.add_argument("--baseline", type=Path, required=True, help="Saved cosine evaluation JSON with pairs")
    parser.add_argument("--output", type=Path, default=Path("artifacts/pair-verifier-trial.json"))
    parser.add_argument("--embedding-floor", type=float, default=0.55,
                        help="Exploratory candidate gate (not an approved production cutoff)")
    parser.add_argument("--verifier-threshold", type=float, default=0.5,
                        help="Initial reranker sigmoid score cutoff, NOT calibrated")
    parser.add_argument("--revision", default=None, help="Optional fixed Hugging Face model commit SHA")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without loading a model")
    args = parser.parse_args()

    if args.batch_size < 1 or args.max_length < 64:
        parser.error("--batch-size must be positive and --max-length must be >=64")
    if not 0 <= args.embedding_floor <= 1 or not 0 <= args.verifier_threshold <= 1:
        parser.error("Thresholds must be between 0 and 1")
    if not args.dry_run and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite previous trial: {args.output}")

    review = read_json(args.review)
    baseline = read_json(args.baseline)
    rows = check_review_and_baseline(review, baseline)
    print(f"Matched {len(rows)} reviewed pairs to baseline, labels: "
          f"{sum(r['label'] == 'duplicate' for r in rows)} duplicates / "
          f"{sum(r['label'] == 'not_duplicate' for r in rows)} non-duplicates")
    if args.dry_run:
        print("Inputs valid. No GPU/model was used.")
        return

    import torch
    from huggingface_hub import HfApi
    from sentence_transformers import CrossEncoder

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA not detected. In Colab: Runtime -> Change runtime type -> T4 GPU")

    # Resolve a fixed model commit before loading; record it for reproduction.
    revision = args.revision or HfApi().model_info(MODEL).sha
    if not revision:
        raise RuntimeError("Could not resolve a stable model revision")
    print(f"Loading {MODEL} @ {revision} on {args.device}")
    start = time.perf_counter()
    model = CrossEncoder(
        MODEL,
        revision=revision,
        prompts={"duplicate": INSTRUCTION},
        default_prompt_name="duplicate",
        max_length=args.max_length,
        device=args.device,
    )

    # Direction matters to a reranker; the min of both is a conservative
    # exploratory score. No names/narratives are saved in the result.
    inputs = []
    for row in rows:
        left = f"{row['title']}\n{row['text']}"
        right = f"{row['other_title']}\n{row['other_text']}"
        inputs.extend(((left, right), (right, left)))

    scores = model.predict(
        inputs,
        activation_fn=torch.nn.Sigmoid(),
        batch_size=args.batch_size,
        show_progress_bar=True,
    )
    scores = [float(score) for score in scores]
    if len(scores) != 2 * len(rows):
        raise RuntimeError("Reranker returned unexpected number of scores")

    safe_rows = []
    for idx, row in enumerate(rows):
        forward, reverse = scores[2 * idx : 2 * idx + 2]
        safe_rows.append(
            {
                "pair_id": row["pair_id"],
                "kind": row["kind"],
                "label": row["label"],
                "embedding_similarity": row["embedding_similarity"],
                "verifier_forward": forward,
                "verifier_reverse": reverse,
                "verifier_score": min(forward, reverse),
            }
        )

    summary = experiment_summary(
        safe_rows,
        original_threshold=float(baseline["threshold"]),
        embedding_floor=args.embedding_floor,
        verifier_threshold=args.verifier_threshold,
    )
    report = {
        "status": "EXPLORATORY_NOT_VALIDATED",
        "created_utc": datetime.now(UTC).isoformat(),
        "model": MODEL,
        "model_revision": revision,
        "instruction": INSTRUCTION,
        "scoring": "sigmoid(Qwen3 reranker logit difference), min(forward, reverse)",
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "device": args.device,
        "elapsed_seconds_including_model_load": round(time.perf_counter() - start, 3),
        "human_review_sha256": digest(args.review),
        "baseline_sha256": digest(args.baseline),
        "cosine_threshold": float(baseline["threshold"]),
        "embedding_floor": args.embedding_floor,
        "reranker_threshold": args.verifier_threshold,
        "summary": summary,
        "pairs": safe_rows,  # IDs, labels, and scores only -- NO narratives
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"model_revision": revision, "summary": summary}, indent=2))
    print(f"PRIVATE experiment results saved to {args.output}")
    print("Do NOT treat a score threshold chosen from these same 90 pairs as independent validation.")


if __name__ == "__main__":
    main()
