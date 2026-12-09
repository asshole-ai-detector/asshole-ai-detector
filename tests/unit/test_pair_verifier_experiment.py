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

# New tests for bidirectional aggregation and GPU-free report reuse.
from math import nan

from asshole_ai_detector.data.pair_verifier_experiment import (
    aggregate_pairs,
    aggregate_verifier_score,
    relabel_pairs_from_review,
)


@pytest.mark.parametrize(
    ("method", "expected"),
    [("min", 0.1), ("average", 0.5), ("max", 0.9)],
)
def test_aggregation_modes(method, expected):
    assert aggregate_verifier_score(0.1, 0.9, method=method) == pytest.approx(expected)
    assert aggregate_verifier_score(0.9, 0.1, method=method) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("forward", "reverse", "method"),
    [(nan, 0.1, "average"), (0.1, -0.1, "average"), (1.1, 0.2, "min"),
     (0.1, 0.9, "sum")],
)
def test_reject_invalid_aggregation_scores(forward, reverse, method):
    with pytest.raises(ValueError):
        aggregate_verifier_score(forward, reverse, method=method)


def _scored_pairs():
    return [
        {"pair_id": "p1", "kind": "nearest_neighbour", "label": "duplicate",
         "post_id": "post1", "other_id": "other1", "tuning_inventory_id": "inv1",
         "embedding_similarity": 0.64, "verifier_forward": 0.98,
         "verifier_reverse": 0.18, "verifier_score": 0.18},
        {"pair_id": "p2", "kind": "nearest_neighbour", "label": "duplicate",
         "post_id": "post2", "other_id": "other2", "tuning_inventory_id": "inv1",
         "embedding_similarity": 0.78, "verifier_forward": 0.8,
         "verifier_reverse": 0.7, "verifier_score": 0.7},
    ]


def test_aggregation_does_not_mutate_saved_scores():
    original = _scored_pairs()
    revised = aggregate_pairs(original, method="average")
    assert original[0]["verifier_score"] == 0.18
    assert revised[0]["verifier_score"] == pytest.approx(0.58)
    assert revised[1]["verifier_score"] == pytest.approx(0.75)
    assert revised[0]["post_id"] == "post1"
    assert revised[0]["other_id"] == "other1"
    assert revised[0]["tuning_inventory_id"] == "inv1"
    assert original != revised
    with pytest.raises(ValueError, match="Repeated"):
        aggregate_pairs(original + [original[0]])


def test_revised_human_labels_and_pair_validation():
    original = _scored_pairs()
    review = {
        "tuning_inventory_id": "inv1",
        "candidates": [
            {"pair_id": "p1", "kind": "nearest_neighbour", "post_id": "post1",
             "other_id": "other1", "label": "not_duplicate"},
            {"pair_id": "p2", "kind": "nearest_neighbour", "post_id": "post2",
             "other_id": "other2", "label": "duplicate"},
        ],
    }
    updated, changed = relabel_pairs_from_review(original, review)
    assert changed == ["p1"]
    assert original[0]["label"] == "duplicate"
    assert updated[0]["label"] == "not_duplicate"

    # Reject a regenerated review pointing to a different nearest neighbour.
    bad_other = {
        "tuning_inventory_id": "inv1",
        "candidates": [
            {**review["candidates"][0], "other_id": "different_neighbour"},
            review["candidates"][1],
        ],
    }
    with pytest.raises(ValueError, match="other_id"):
        relabel_pairs_from_review(original, bad_other)

    # Reject mismatched post_id.
    bad_post = {
        "tuning_inventory_id": "inv1",
        "candidates": [
            {**review["candidates"][0], "post_id": "different_post"},
            review["candidates"][1],
        ],
    }
    with pytest.raises(ValueError, match="post_id"):
        relabel_pairs_from_review(original, bad_post)

    # Reject mismatched or missing tuning_inventory_id.
    with pytest.raises(ValueError, match="tuning inventories"):
        relabel_pairs_from_review(original, {**review, "tuning_inventory_id": "inv2"})
    with pytest.raises(ValueError, match="tuning_inventory_id"):
        relabel_pairs_from_review(original, {"candidates": review["candidates"]})

    # Reject legacy saved pairs missing identity/inventory metadata.
    legacy = [{k: v for k, v in row.items() if k not in ("post_id", "other_id")} for row in original]
    with pytest.raises(ValueError, match="Missing post_id"):
        relabel_pairs_from_review(legacy, review)

    # Allow other_id=None on matching edited_copy pairs.
    edited_pair = [{
        "pair_id": "e1", "kind": "edited_copy", "label": "duplicate",
        "post_id": "post1", "other_id": None, "tuning_inventory_id": "inv1",
        "embedding_similarity": 0.9, "verifier_forward": 0.9,
        "verifier_reverse": 0.9, "verifier_score": 0.9,
    }]
    edited_review = {
        "tuning_inventory_id": "inv1",
        "candidates": [{
            "pair_id": "e1", "kind": "edited_copy", "post_id": "post1",
            "other_id": None, "label": "not_duplicate",
        }],
    }
    edited_updated, edited_changed = relabel_pairs_from_review(edited_pair, edited_review)
    assert edited_changed == ["e1"]
    assert edited_updated[0]["other_id"] is None

    review["candidates"][0]["kind"] = "edited_copy"
    with pytest.raises(ValueError, match="kind"):
        relabel_pairs_from_review(original, review)
    review["candidates"] = review["candidates"][:1]
    with pytest.raises(ValueError, match="exactly match"):
        relabel_pairs_from_review(original, review)


def test_cli_offline_rescore_does_not_load_model(tmp_path):
    """The core workflow can run on a CPU-only laptop, with saved model scores."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    old = {
        "status": "EXPLORATORY_NOT_VALIDATED",
        "model": "Qwen/Qwen3-Reranker-0.6B",
        "model_revision": "pinned-test-revision",
        "tuning_inventory_id": "inv1",
        "cosine_threshold": 0.95,
        "embedding_floor": 0.55,
        "reranker_threshold": 0.5,
        "pairs": _scored_pairs(),
    }
    review = {
        "tuning_inventory_id": "inv1",
        "candidates": [
            {"pair_id": "p1", "kind": "nearest_neighbour", "post_id": "post1",
             "other_id": "other1", "label": "not_duplicate"},
            {"pair_id": "p2", "kind": "nearest_neighbour", "post_id": "post2",
             "other_id": "other2", "label": "duplicate"},
        ],
    }
    old_path = tmp_path / "old.json"
    label_path = tmp_path / "labels.json"
    new_path = tmp_path / "average.json"
    old_path.write_text(json.dumps(old))
    label_path.write_text(json.dumps(review))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.run(
        [sys.executable, str(root / "scripts/experiment_semantic_verifier.py"),
         "--rescore-from", str(old_path), "--labels-from-review", str(label_path),
         "--aggregation", "average", "--output", str(new_path)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "saved" in proc.stdout
    result = json.loads(new_path.read_text())
    assert result["rescore_only_no_model_inference"] is True
    assert result["score_aggregation"] == "average"
    assert result["annotation_revision"]["changed_pair_ids"] == ["p1"]
    assert result["pairs"][0]["verifier_score"] == pytest.approx(0.58)
    assert result["pairs"][0]["post_id"] == "post1"
    assert result["pairs"][0]["other_id"] == "other1"
    assert result["pairs"][0]["tuning_inventory_id"] == "inv1"
    assert result["summary"]["two_stage"]["tp"] == 1
    assert result["summary"]["two_stage"]["fp"] == 1
    assert json.loads(old_path.read_text()) == old


def test_cli_offline_rescore_rejects_missing_reranker_threshold(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    old = {
        "cosine_threshold": 0.95,
        "embedding_floor": 0.55,
        "pairs": _scored_pairs(),
    }
    old_path = tmp_path / "missing_cutoff.json"
    old_path.write_text(json.dumps(old))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.run(
        [sys.executable, str(root / "scripts/experiment_semantic_verifier.py"),
         "--rescore-from", str(old_path), "--output", str(tmp_path / "out.json")],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "ValueError: Saved trial lacks its original thresholds" in proc.stderr


def test_cli_dry_run_validates_baseline_threshold(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    review = {
        "tuning_inventory_id": "inv1",
        "candidates": [{
            "pair_id": "a", "label": "duplicate", "kind": "edited_copy",
            "post_id": "x", "other_id": None,
            "title": "story", "text": "full story", "other_title": "story", "other_text": "short story",
        }],
    }
    baseline = {
        "tuning_inventory_id": "inv1",
        "pairs": [{
            "pair_id": "a", "label": "duplicate", "kind": "edited_copy",
            "post_id": "x", "other_id": None, "similarity": 0.7,
        }],
    }
    review_path = tmp_path / "review.json"
    baseline_path = tmp_path / "baseline.json"
    review_path.write_text(json.dumps(review))
    baseline_path.write_text(json.dumps(baseline))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")

    # Missing baseline threshold must fail during --dry-run (not after GPU inference).
    bad = subprocess.run(
        [sys.executable, str(root / "scripts/experiment_semantic_verifier.py"),
         "--review", str(review_path), "--baseline", str(baseline_path), "--dry-run"],
        cwd=root, env=env, capture_output=True, text=True, check=False,
    )
    assert bad.returncode != 0
    assert "Baseline report must include a numeric threshold" in bad.stderr

    # Out-of-range threshold must also fail during --dry-run.
    baseline["threshold"] = 1.5
    baseline_path.write_text(json.dumps(baseline))
    out_of_range = subprocess.run(
        [sys.executable, str(root / "scripts/experiment_semantic_verifier.py"),
         "--review", str(review_path), "--baseline", str(baseline_path), "--dry-run"],
        cwd=root, env=env, capture_output=True, text=True, check=False,
    )
    assert out_of_range.returncode != 0
    assert "finite value in [0, 1]" in out_of_range.stderr

    # Valid threshold passes --dry-run without loading a model.
    baseline["threshold"] = 0.95
    baseline_path.write_text(json.dumps(baseline))
    good = subprocess.run(
        [sys.executable, str(root / "scripts/experiment_semantic_verifier.py"),
         "--review", str(review_path), "--baseline", str(baseline_path), "--dry-run"],
        cwd=root, env=env, capture_output=True, text=True, check=True,
    )
    assert "Inputs valid." in good.stdout


def test_cli_refuses_existing_output_before_loading_model(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    review_path = tmp_path / "review.json"
    baseline_path = tmp_path / "baseline.json"
    existing_out = tmp_path / "already_exists.json"
    review_path.write_text(json.dumps({"tuning_inventory_id": "inv1", "candidates": []}))
    baseline_path.write_text(json.dumps({"tuning_inventory_id": "inv1", "threshold": 0.95, "pairs": []}))
    existing_out.write_text("{}")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.run(
        [sys.executable, str(root / "scripts/experiment_semantic_verifier.py"),
         "--review", str(review_path), "--baseline", str(baseline_path),
         "--output", str(existing_out)],
        cwd=root, env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0
    assert "FileExistsError: Refusing to overwrite previous trial" in proc.stderr
    assert existing_out.read_text() == "{}"
