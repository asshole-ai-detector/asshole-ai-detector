"""Experimental RAG-04 Qwen reranker pair verifier; NOT production dedup.

Fresh GPU inference:
  uv run python scripts/experiment_semantic_verifier.py \\
    --review artifacts/semantic_review.json \\
    --baseline artifacts/data-exact/semantic_threshold_validation.json \\
    --output artifacts/pair-verifier-average.json --aggregation average

Offline rescore of saved forward/reverse outputs (NO GPU/model download):
  uv run python scripts/experiment_semantic_verifier.py \\
    --rescore-from artifacts/pair-verifier-trial.json \\
    --labels-from-review artifacts/semantic_review_revised.json \\
    --output artifacts/pair-verifier-average-revised.json --aggregation average

For research comparison, GPU mode deliberately scores ALL reviewed pairs; the
stage-one cosine gate is applied only in metric calculation. A real production
pipeline must shortlist candidates BEFORE invoking the expensive reranker.
"""

import argparse
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from asshole_ai_detector.data.pair_verifier_experiment import (
    AGGREGATIONS,
    aggregate_pairs,
    check_review_and_baseline,
    experiment_summary,
    relabel_pairs_from_review,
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


def write_new(path: Path, report: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite previous trial: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # x mode protects against accidentally replacing an earlier trial.
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
        file.write("\n")


def make_summary(
    rows: list[dict[str, Any]], *, cosine_threshold: float,
    embedding_floor: float, verifier_threshold: float,
) -> dict[str, Any]:
    return experiment_summary(
        rows,
        original_threshold=cosine_threshold,
        embedding_floor=embedding_floor,
        verifier_threshold=verifier_threshold,
    )


def offline_rescore(args: argparse.Namespace) -> dict[str, Any]:
    """Use cached model scores; optionally apply a revised PRIVATE review."""
    previous = read_json(args.rescore_from)
    if not isinstance(previous.get("pairs"), list):
        raise TypeError("Saved trial must contain a pairs list")
    if (
        "cosine_threshold" not in previous
        or "embedding_floor" not in previous
        or (args.verifier_threshold is None and "reranker_threshold" not in previous)
    ):
        raise ValueError("Saved trial lacks its original thresholds")
    changed_ids: list[str] = []
    pairs = previous["pairs"]
    if args.labels_from_review:
        review = read_json(args.labels_from_review)
        pairs, changed_ids = relabel_pairs_from_review(pairs, review)

    floor = previous["embedding_floor"] if args.embedding_floor is None else args.embedding_floor
    cutoff = previous["reranker_threshold"] if args.verifier_threshold is None else args.verifier_threshold
    updated_pairs = aggregate_pairs(pairs, method=args.aggregation)
    result = dict(previous)
    result.update(
        {
            "status": "EXPLORATORY_NOT_VALIDATED",
            "created_utc": datetime.now(UTC).isoformat(),
            "source_report_sha256": digest(args.rescore_from),
            "score_aggregation": args.aggregation,
            "scoring": f"sigmoid(Qwen3 reranker logit difference), {args.aggregation}(forward, reverse)",
            "embedding_floor": floor,
            "reranker_threshold": cutoff,
            "pairs": updated_pairs,
            "summary": make_summary(
                updated_pairs,
                cosine_threshold=float(previous["cosine_threshold"]),
                embedding_floor=float(floor),
                verifier_threshold=float(cutoff),
            ),
            "rescore_only_no_model_inference": True,
            "annotation_revision": {
                "review_file_supplied": args.labels_from_review is not None,
                "changed_pair_ids": changed_ids,
                "warning": "Corrections after inspecting model errors are exploratory; verify independently.",
            },
        }
    )
    if args.labels_from_review:
        result["human_review_sha256"] = digest(args.labels_from_review)
    return result


def inference(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.review is None or args.baseline is None:
        raise ValueError("Fresh inference requires both --review and --baseline")
    review = read_json(args.review)
    baseline = read_json(args.baseline)
    rows = check_review_and_baseline(review, baseline)
    if "threshold" not in baseline:
        raise ValueError("Baseline report must include a numeric threshold in [0, 1]")
    raw_threshold = baseline["threshold"]
    if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, (int, float)):
        raise TypeError("Baseline report threshold must be numeric")
    cosine_threshold = float(raw_threshold)
    if not math.isfinite(cosine_threshold) or not 0 <= cosine_threshold <= 1:
        raise ValueError("Baseline report threshold must be a finite value in [0, 1]")
    print(
        f"Matched {len(rows)} reviewed pairs; "
        f"{sum(r['label'] == 'duplicate' for r in rows)} duplicates / "
        f"{sum(r['label'] == 'not_duplicate' for r in rows)} non-duplicates"
    )
    if args.dry_run:
        print("Inputs valid. No GPU/model was used.")
        return None

    import torch
    from huggingface_hub import HfApi
    from sentence_transformers import CrossEncoder

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA not detected. In Colab: Runtime -> Change runtime type -> T4 GPU")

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
    inputs = []
    for row in rows:
        left = f"{row['title']}\n{row['text']}"
        right = f"{row['other_title']}\n{row['other_text']}"
        inputs.extend(((left, right), (right, left)))

    # Scores ALL reviewed pairs for comparative research; gate is simulated in metrics.
    predictions = model.predict(
        inputs,
        activation_fn=torch.nn.Sigmoid(),
        batch_size=args.batch_size,
        show_progress_bar=True,
    )
    scores = [float(score) for score in predictions]
    if len(scores) != 2 * len(rows):
        raise RuntimeError("Reranker returned unexpected number of scores")

    score_rows = [
        {
            "pair_id": row["pair_id"],
            "kind": row["kind"],
            "label": row["label"],
            "embedding_similarity": row["embedding_similarity"],
            "verifier_forward": scores[2 * idx],
            "verifier_reverse": scores[2 * idx + 1],
            "post_id": row["post_id"],
            "other_id": row["other_id"],
            "tuning_inventory_id": row["tuning_inventory_id"],
        }
        for idx, row in enumerate(rows)
    ]
    final_rows = aggregate_pairs(score_rows, method=args.aggregation)
    floor = 0.55 if args.embedding_floor is None else args.embedding_floor
    cutoff = 0.5 if args.verifier_threshold is None else args.verifier_threshold
    return {
        "status": "EXPLORATORY_NOT_VALIDATED",
        "created_utc": datetime.now(UTC).isoformat(),
        "model": MODEL,
        "model_revision": revision,
        "instruction": INSTRUCTION,
        "score_aggregation": args.aggregation,
        "scoring": f"sigmoid(Qwen3 reranker logit difference), {args.aggregation}(forward, reverse)",
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "device": args.device,
        "elapsed_seconds_including_model_load": round(time.perf_counter() - start, 3),
        "human_review_sha256": digest(args.review),
        "baseline_sha256": digest(args.baseline),
        "tuning_inventory_id": review["tuning_inventory_id"],
        "cosine_threshold": cosine_threshold,
        "embedding_floor": floor,
        "reranker_threshold": cutoff,
        "summary": make_summary(
            final_rows,
            cosine_threshold=cosine_threshold,
            embedding_floor=floor,
            verifier_threshold=cutoff,
        ),
        "rescore_only_no_model_inference": False,
        "pairs": final_rows,  # IDs, labels, scores ONLY; no story text.
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, help="PRIVATE labelled review JSON, not CSV")
    parser.add_argument("--baseline", type=Path, help="Baseline cosine report JSON with pairs")
    parser.add_argument("--rescore-from", type=Path, help="Saved pair-verifier report: no GPU needed")
    parser.add_argument("--labels-from-review", type=Path, help="Optional corrected PRIVATE review JSON (rescore only)")
    parser.add_argument("--aggregation", choices=AGGREGATIONS, default="average")
    parser.add_argument("--output", type=Path, default=Path("artifacts/pair-verifier-trial.json"))
    parser.add_argument("--embedding-floor", type=float, default=None)
    parser.add_argument("--verifier-threshold", type=float, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without loading a model")
    args = parser.parse_args()

    if args.batch_size < 1 or args.max_length < 64:
        parser.error("--batch-size must be positive and --max-length must be >=64")
    for name in ("embedding_floor", "verifier_threshold"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    if args.rescore_from:
        if args.review or args.baseline or args.dry_run or args.revision:
            parser.error("--rescore-from cannot be combined with --review, --baseline, --dry-run or --revision")
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite previous trial: {args.output}")
        report = offline_rescore(args)
    else:
        if args.labels_from_review:
            parser.error("--labels-from-review requires --rescore-from")
        if not args.dry_run and args.output.exists():
            raise FileExistsError(f"Refusing to overwrite previous trial: {args.output}")
        report = inference(args)
    if report is None:  # dry-run
        return
    write_new(args.output, report)
    print(json.dumps({"model_revision": report.get("model_revision"), "summary": report["summary"]}, indent=2))
    print(f"Private experimental result saved to {args.output}")
    print("Do not present any sample-tuned values as independent validation.")


if __name__ == "__main__":
    main()
