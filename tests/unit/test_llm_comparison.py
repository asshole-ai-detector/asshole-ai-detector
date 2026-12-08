
"""Unit tests for comparable LLM-02 saved runs."""


import pytest

from asshole_ai_detector.llm.baseline import BaselineRecord, write_run
from asshole_ai_detector.llm.comparison import compare_runs
from asshole_ai_detector.llm.prompts import PROMPT_VERSION, prompt_fingerprint

REVISION = "a" * 40


def make_config(model):
    return {
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_fingerprint(),
        "generation": {
            "max_new_tokens": 512,
            "do_sample": False,
            "temperature": None,
            "top_p": None,
            "seed": 42,
        },
        "max_retries": 1,
        "model": {
            "name": model,
            "revision": REVISION,
            "dtype": "float16",
            "quantization": "none",
        },
        "environment": {"device": "cuda", "gpu": "synthetic"},
        "data": {
            "manifest_id": "test-manifest",
            "source_revision": "source-revision",
            "partition": "development",
            "sample_seed": 42,
            "sample_per_label": 20,
            "limit": None,
            "post_ids": ["one", "two"],
        },
    }


def make_records(first_prediction):
    return [
        BaselineRecord(
            post_id="one",
            reference="YTA",
            status="valid",
            verdict=first_prediction,
            explanation="Synthetic explanation",
            latency_seconds=2.0,
        ),
        BaselineRecord(
            post_id="two",
            reference="NTA",
            status="valid",
            verdict="NTA",
            explanation="Synthetic explanation",
            latency_seconds=4.0,
        ),
    ]


def test_comparison_uses_identical_development_records(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    write_run(
        first_dir,
        make_config("test/model-a"),
        make_records("YTA"),
    )
    write_run(
        second_dir,
        make_config("test/model-b"),
        make_records("NTA"),
    )

    report, review_rows = compare_runs(first_dir, second_dir)

    assert report["sample_size"] == 2
    assert report["paired_valid_consensus_count"] == 2
    assert report["models"]["baseline"]["paired_agreement"] == 1.0
    assert report["models"]["comparator"]["paired_agreement"] == 0.5
    assert report["sycophancy"]["rate"] is None

    # Both models require human review on the YTA case.
    assert len(review_rows) == 2
    assert all(row["post_id"] == "one" for row in review_rows)
    assert all(
        row["unjustified_affirmation"] == ""
        for row in review_rows
    )


def test_different_samples_are_rejected(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first_config = make_config("test/model-a")
    second_config = make_config("test/model-b")
    second_config["data"]["post_ids"] = ["two", "one"]

    write_run(first_dir, first_config, make_records("YTA"))
    write_run(second_dir, second_config, make_records("YTA"))

    with pytest.raises(ValueError, match="Different development sample"):
        compare_runs(first_dir, second_dir)


def test_different_prompts_are_rejected(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first_config = make_config("test/model-a")
    second_config = make_config("test/model-b")
    second_config["prompt_sha256"] = "different"

    write_run(first_dir, first_config, make_records("YTA"))
    write_run(second_dir, second_config, make_records("YTA"))

    with pytest.raises(ValueError, match="Different experiment setting"):
        compare_runs(first_dir, second_dir)
