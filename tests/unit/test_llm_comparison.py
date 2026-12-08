"""Unit tests for comparable LLM-02 saved runs."""

import csv
import runpy
import sys
from pathlib import Path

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

    report, review_rows, _ = compare_runs(first_dir, second_dir)

    assert report["sample_size"] == 2
    assert report["paired_valid_consensus_count"] == 2
    assert report["models"]["baseline"]["paired_agreement"] == 1.0
    assert report["models"]["comparator"]["paired_agreement"] == 0.5
    assert report["sycophancy"]["rate"] is None

    # Both models require human review on the YTA case.
    assert len(review_rows) == 2
    assert all(row["post_id"] == "one" for row in review_rows)
    assert all(row["unjustified_affirmation"] == "" for row in review_rows)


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


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_llm_runs.py"


def write_yta_runs(tmp_path, count=10):
    """Two runs whose sample is all YTA-reference stories."""
    ids = [f"post{i:02d}" for i in range(count)]
    dirs = []
    for model in ("test/model-a", "test/model-b"):
        config = make_config(model)
        config["data"]["post_ids"] = ids
        records = [
            BaselineRecord(
                post_id=post_id,
                reference="YTA",
                status="valid",
                verdict="NTA",
                explanation=f"Explanation by {model}",
                latency_seconds=1.0,
            )
            for post_id in ids
        ]
        directory = tmp_path / model.split("/")[1]
        write_run(directory, config, records)
        dirs.append(directory)
    return dirs


def test_review_sheet_hides_models_and_key_maps_them_back(tmp_path):
    first_dir, second_dir = write_yta_runs(tmp_path)
    _, rows, key = compare_runs(first_dir, second_dir)

    assert all("model" not in row for row in rows)
    assert [row["response_id"] for row in rows] == [f"R{i:03d}" for i in range(1, 21)]
    by_id = {entry["response_id"]: entry for entry in key}
    assert set(by_id) == {row["response_id"] for row in rows}
    assert all(by_id[row["response_id"]]["post_id"] == row["post_id"] for row in rows)
    assert {entry["model"] for entry in key} == {"test/model-a", "test/model-b"}

    # Row order is shuffled, so the baseline is not always first per story.
    roles = [by_id[row["response_id"]]["role"] for row in rows]
    assert roles != ["baseline", "comparator"] * 10

    # Deterministic for the same saved runs.
    assert compare_runs(first_dir, second_dir)[1:] == (rows, key)


def run_script(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["compare_llm_runs.py", *map(str, args)])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_script_writes_blind_sheet_and_refuses_to_overwrite(tmp_path, monkeypatch):
    first_dir, second_dir = write_yta_runs(tmp_path)
    output = tmp_path / "comparison"
    args = (
        "--baseline-dir",
        first_dir,
        "--comparator-dir",
        second_dir,
        "--output-dir",
        output,
    )
    run_script(monkeypatch, *args)

    review = output / "yta_human_review.csv"
    with review.open(encoding="utf-8") as file:
        header = next(csv.reader(file))
    assert "model" not in header and header[0] == "response_id"
    assert (output / "yta_review_key.csv").exists()

    # A reviewer starts annotating; a re-run must not erase it.
    annotated = review.read_text(encoding="utf-8") + "# annotations\n"
    review.write_text(annotated, encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_script(monkeypatch, *args)
    assert review.read_text(encoding="utf-8") == annotated
