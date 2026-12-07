"""Pure scoring/metric helpers for the experimental RAG-04 pair verifier.

This is NOT the production deduplication decision path. The current 90 human-
labelled pairs are exploratory/development data, not an untouched test set.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

LABELS = {"duplicate", "not_duplicate"}


def check_review_and_baseline(
    review: Mapping[str, Any], baseline: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """Match every human-labelled review candidate to its saved cosine score.

    Never silently join only the intersection of two exports; that would give
    inaccurate performance numbers if one export were changed or regenerated.
    """
    candidates = review.get("candidates")
    pairs = baseline.get("pairs")
    if not isinstance(candidates, list) or not isinstance(pairs, list):
        raise TypeError("Review requires candidates and baseline requires pairs")
    if not candidates or len(candidates) != len(pairs):
        raise ValueError("Baseline and human review have different pair counts")
    if not review.get("tuning_inventory_id") or review.get("tuning_inventory_id") != baseline.get("tuning_inventory_id"):
        raise ValueError("Review and baseline come from different tuning inventories")
    baseline_by_id = {p["pair_id"]: p for p in pairs}
    ids = [p["pair_id"] for p in candidates]
    if len(set(ids)) != len(ids) or len(baseline_by_id) != len(pairs):
        raise ValueError("Repeated pair IDs")
    if set(ids) != set(baseline_by_id):
        raise ValueError("Review and baseline pair IDs do not match")
    checked = []
    for candidate in candidates:
        other = baseline_by_id[candidate["pair_id"]]
        if candidate["label"] not in LABELS or candidate["label"] != other["label"]:
            raise ValueError(f"Invalid or mismatched label for {candidate['pair_id']}")
        if candidate["kind"] != other["kind"]:
            raise ValueError(f"Mismatched pair type for {candidate['pair_id']}")
        for field in ("post_id", "other_id"):
            if candidate[field] != other[field]:
                raise ValueError(f"Mismatched {field} for {candidate['pair_id']}")
        score = float(other["similarity"])
        if not math.isfinite(score) or not -1 <= score <= 1:
            raise ValueError(f"Invalid cosine similarity for {candidate['pair_id']}")
        checked.append(
            {
                "pair_id": candidate["pair_id"],
                "kind": candidate["kind"],
                "label": candidate["label"],
                "embedding_similarity": score,
                "title": candidate["title"],
                "text": candidate["text"],
                "other_title": candidate["other_title"],
                "other_text": candidate["other_text"],
            }
        )
    return checked


def metrics(rows: Sequence[Mapping[str, Any]], predicts_duplicate: Callable[[Mapping[str, Any]], bool]) -> dict[str, Any]:
    """Count classification outcomes; avoid undefined precision as 100%."""
    tp = fp = fn = tn = 0
    for row in rows:
        pred = predicts_duplicate(row)
        if row["label"] not in LABELS:
            raise ValueError("Unexpected label")
        if pred and row["label"] == "duplicate":
            tp += 1
        elif pred:
            fp += 1
        elif row["label"] == "duplicate":
            fn += 1
        else:
            tn += 1
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "duplicate_recall": tp / (tp + fn) if tp + fn else None,
        "duplicate_precision": tp / (tp + fp) if tp + fp else None,
        "non_duplicate_false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def best_zero_fp_cutoff_on_sample(
    rows: Sequence[Mapping[str, Any]], embedding_floor: float
) -> float:
    """EXPLORATORY only: smallest verifier threshold avoiding sampled negatives.

    Does not establish validation or a transferable calibrated threshold.
    """
    negatives = [
        float(row["verifier_score"])
        for row in rows
        if row["label"] == "not_duplicate"
        and row["embedding_similarity"] >= embedding_floor
    ]
    return math.nextafter(max(negatives), math.inf) if negatives else 0.0


def experiment_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    original_threshold: float,
    embedding_floor: float,
    verifier_threshold: float,
) -> dict[str, Any]:
    for threshold in (original_threshold, verifier_threshold, embedding_floor):
        if not 0 <= threshold <= 1:
            raise ValueError("All thresholds must be between 0 and 1")
    candidate_count = sum(r["embedding_similarity"] >= embedding_floor for r in rows)
    exploratory = best_zero_fp_cutoff_on_sample(rows, embedding_floor)

    def gated(r: Mapping[str, Any], threshold: float) -> bool:
        return (
            r["embedding_similarity"] >= embedding_floor
            and r["verifier_score"] >= threshold
        )

    return {
        "sample_size": len(rows),
        "label_counts": {
            label: sum(row["label"] == label for row in rows)
            for label in ("duplicate", "not_duplicate")
        },
        "baseline": metrics(rows, lambda r: r["embedding_similarity"] >= original_threshold),
        "verifier_alone": metrics(rows, lambda r: r["verifier_score"] >= verifier_threshold),
        "two_stage": metrics(rows, lambda r: gated(r, verifier_threshold)),
        "stage_one_candidate_count": candidate_count,
        "stage_one_duplicate_recall": (
            sum(r["embedding_similarity"] >= embedding_floor for r in rows if r["label"] == "duplicate")
            / sum(r["label"] == "duplicate" for r in rows)
            if any(r["label"] == "duplicate" for r in rows) else None
        ),
        "exploratory_zero_fp_threshold_on_same_sample": exploratory,
        "exploratory_zero_fp_metrics_on_same_sample": metrics(rows, lambda r: gated(r, exploratory)),
        "warning": (
            "The reviewed 90-pair development sample has already influenced the experiment. "
            "Choosing a threshold here is tuning, not independent validation. "
            "Re-label and evaluate a fresh development sample before production use."
        ),
    }
