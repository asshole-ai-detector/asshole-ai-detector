"""Pure tests; don't require torch, GPU, Qwen weights, or private narratives."""

from math import inf, nextafter

import pytest

from asshole_ai_detector.data.pair_verifier_experiment import (
    best_zero_fp_cutoff_on_sample,
    check_review_and_baseline,
    experiment_summary,
    metrics,
)


def _rows():
    return [
        {"pair_id": "a", "label": "duplicate", "embedding_similarity": 0.65, "verifier_score": 0.9},
        {"pair_id": "b", "label": "duplicate", "embedding_similarity": 0.94, "verifier_score": 0.1},
        {"pair_id": "c", "label": "not_duplicate", "embedding_similarity": 0.77, "verifier_score": 0.4},
        {"pair_id": "d", "label": "not_duplicate", "embedding_similarity": 0.20, "verifier_score": 0.9},
    ]


def test_baseline_and_gated_two_stage_metrics():
    result = experiment_summary(_rows(), original_threshold=0.95, embedding_floor=0.6, verifier_threshold=0.5)
    assert result["baseline"]["fn"] == 2
    assert result["two_stage"]["tp"] == 1
    assert result["two_stage"]["fp"] == 0
    assert result["two_stage"]["fn"] == 1
    assert result["stage_one_candidate_count"] == 3


def test_candidate_floor_limits_maximum_recall():
    result = experiment_summary(_rows(), original_threshold=0.95, embedding_floor=0.7, verifier_threshold=0.5)
    assert result["stage_one_duplicate_recall"] == 0.5
    assert result["two_stage"]["tp"] == 0


def test_threshold_search_is_strictly_above_max_negative():
    cutoff = best_zero_fp_cutoff_on_sample(_rows(), embedding_floor=0.6)
    assert cutoff == nextafter(0.4, inf)
    result = experiment_summary(_rows(), original_threshold=0.95, embedding_floor=0.6, verifier_threshold=0.5)
    assert result["exploratory_zero_fp_metrics_on_same_sample"]["fp"] == 0


def test_undefined_precision_is_none():
    result = metrics(_rows(), lambda _: False)
    assert result["duplicate_precision"] is None


def test_reject_mismatched_review_baseline():
    review = {"tuning_inventory_id": "inv1", "candidates": [{
        "pair_id": "a", "label": "duplicate", "kind": "edited_copy",
        "post_id": "x", "other_id": None,
        "title": "story", "text": "full story", "other_title": "story", "other_text": "short story",
    }]}
    base = {"tuning_inventory_id": "inv1", "pairs": [{
        "pair_id": "a", "label": "not_duplicate", "kind": "edited_copy",
        "post_id": "x", "other_id": None, "similarity": 0.7,
    }]}
    with pytest.raises(ValueError, match="label"):
        check_review_and_baseline(review, base)
    base["pairs"][0]["label"] = "duplicate"
    assert len(check_review_and_baseline(review, base)) == 1
    base["tuning_inventory_id"] = "wrong"
    with pytest.raises(ValueError, match="inventories"):
        check_review_and_baseline(review, base)
