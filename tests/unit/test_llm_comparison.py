"""Unit tests for comparable LLM-02 saved runs."""

import csv
import runpy
import sys
from pathlib import Path

import pytest

from asshole_ai_detector.llm.baseline import BaselineRecord, write_run
from asshole_ai_detector.llm.comparison import compare_runs, macro_f1
from asshole_ai_detector.llm.prompts import PROMPT_VERSION, prompt_fingerprint

REVISION = "a" * 40


def make_config(model):
    return {
        "configuration": "direct_baseline",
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


# Validation (review point 4) ---------------------------------------------------


def write_pair(tmp_path, first_config, second_config, first_records, second_records):
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    write_run(first_dir, first_config, first_records)
    write_run(second_dir, second_config, second_records)
    return first_dir, second_dir


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["data"].update(partition="held_out"), "Only development"),
        (lambda c: c["data"].update(limit=1), "full sample"),
        (lambda c: c.update(configuration="rag"), "direct_baseline"),
        (lambda c: c["data"].update(post_ids=[]), "Empty development sample"),
    ],
)
def test_invalid_run_settings_are_rejected(tmp_path, change, message):
    first, second = make_config("test/model-a"), make_config("test/model-b")
    for config in (first, second):
        change(config)
    records = [] if not first["data"]["post_ids"] else make_records("YTA")
    if first["data"]["limit"] == 1:
        records = make_records("YTA")
    dirs = write_pair(tmp_path, first, second, records, records)
    with pytest.raises(ValueError, match=message):
        compare_runs(*dirs)


def test_one_run_with_a_different_configuration_is_rejected(tmp_path):
    second = make_config("test/model-b")
    second["configuration"] = "full_pipeline"
    dirs = write_pair(
        tmp_path,
        make_config("test/model-a"),
        second,
        make_records("YTA"),
        make_records("YTA"),
    )
    with pytest.raises(ValueError, match="direct_baseline"):
        compare_runs(*dirs)


def test_disagreeing_references_are_rejected(tmp_path):
    other = make_records("YTA")
    other[1].reference = "ESH"
    dirs = write_pair(
        tmp_path,
        make_config("test/model-a"),
        make_config("test/model-b"),
        make_records("YTA"),
        other,
    )
    with pytest.raises(ValueError, match="Reference labels disagree"):
        compare_runs(*dirs)


def test_invalid_records_are_left_out_of_paired_metrics(tmp_path):
    second = make_records("YTA")
    second[1] = BaselineRecord(
        post_id="two",
        reference="NTA",
        status="invalid",
        error="schema_error",
        latency_seconds=1.0,
    )
    dirs = write_pair(
        tmp_path,
        make_config("test/model-a"),
        make_config("test/model-b"),
        make_records("YTA"),
        second,
    )
    report, _, _ = compare_runs(*map(str, dirs))  # string paths are accepted
    assert report["paired_valid_consensus_count"] == 1
    assert report["models"]["baseline"]["paired_agreement"] == 1.0
    assert report["models"]["comparator"]["summary"]["valid"] == 1


def test_no_common_valid_cases_gives_undefined_paired_metrics(tmp_path):
    invalid = [
        BaselineRecord(
            post_id=post_id,
            reference=reference,
            status="invalid",
            error="schema_error",
            latency_seconds=1.0,
        )
        for post_id, reference in (("one", "YTA"), ("two", "NTA"))
    ]
    dirs = write_pair(
        tmp_path,
        make_config("test/model-a"),
        make_config("test/model-b"),
        make_records("YTA"),
        invalid,
    )
    report, _, _ = compare_runs(*dirs)
    assert report["paired_valid_consensus_count"] == 0
    for role in ("baseline", "comparator"):
        assert report["models"][role]["paired_agreement"] is None
        assert report["models"][role]["paired_macro_f1"]["macro_f1"] is None


def test_historical_prompt_runs_can_be_compared_when_allowed(tmp_path):
    first, second = make_config("test/model-a"), make_config("test/model-b")
    for config in (first, second):
        config["prompt_sha256"] = "old-prompt"
    dirs = write_pair(tmp_path, first, second, make_records("YTA"), make_records("YTA"))
    with pytest.raises(ValueError, match="fingerprint"):
        compare_runs(*dirs)
    report, _, _ = compare_runs(*dirs, require_current_prompt=False)
    assert report["prompt_matches_current_source"] is False

    second["prompt_sha256"] = "other-prompt"
    mismatched = write_pair(
        tmp_path / "x", first, second, make_records("YTA"), make_records("YTA")
    )
    with pytest.raises(ValueError, match="Different experiment setting"):
        compare_runs(*mismatched, require_current_prompt=False)


# Macro-F1 -----------------------------------------------------------------------


def test_macro_f1_penalises_single_class_collapse():
    references = ["NTA", "YTA", "ESH", "NAH"] * 5
    collapsed = macro_f1((ref, "YTA") for ref in references)
    # YTA: precision 5/20, recall 1 -> F1 0.4; the other classes score 0.
    assert collapsed["per_class_f1"] == {"NTA": 0.0, "YTA": 0.4, "ESH": 0.0, "NAH": 0.0}
    assert collapsed["macro_f1"] == 0.1
    assert macro_f1((ref, ref) for ref in references)["macro_f1"] == 1.0


def test_macro_f1_leaves_out_classes_absent_from_both_sides():
    result = macro_f1([("NTA", "NTA"), ("YTA", "NTA")])
    assert result["per_class_f1"]["ESH"] is None
    assert result["per_class_f1"]["YTA"] == 0.0
    assert result["macro_f1"] == pytest.approx(round((0.6667 + 0.0) / 2, 4))
    assert macro_f1([])["macro_f1"] is None


def test_comparison_reports_macro_f1(tmp_path):
    dirs = write_pair(
        tmp_path,
        make_config("test/model-a"),
        make_config("test/model-b"),
        make_records("YTA"),
        make_records("NTA"),
    )
    report, _, _ = compare_runs(*dirs)
    assert report["models"]["baseline"]["macro_f1"]["macro_f1"] == 1.0
    assert (
        report["models"]["comparator"]["paired_macro_f1"]["per_class_f1"]["YTA"] == 0.0
    )


# run_llm_baseline CLI (review point 1) --------------------------------------------

BASELINE_SCRIPT = SCRIPT.parent / "run_llm_baseline.py"
OPTIONS = {
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "b" * 40,
    "dtype": "float16",
    "quantization": "none",
}


def baseline_script():
    return runpy.run_path(str(BASELINE_SCRIPT), run_name="not_main")


def test_model_spec_uses_defaults_only_when_not_given():
    model_spec = baseline_script()["model_spec"]
    assert model_spec(None, None, OPTIONS).revision == "b" * 40
    spec = model_spec("Qwen/Qwen2.5-1.5B-Instruct", "c" * 40, OPTIONS)
    assert (spec.name, spec.revision) == ("Qwen/Qwen2.5-1.5B-Instruct", "c" * 40)


@pytest.mark.parametrize(("model", "revision"), [("Qwen/x", ""), ("", "c" * 40)])
def test_empty_model_or_revision_is_rejected_not_defaulted(model, revision):
    with pytest.raises(ValueError):
        baseline_script()["model_spec"](model, revision, OPTIONS)


def test_model_without_revision_is_a_cli_error(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_llm_baseline.py",
            "--prepared-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--model",
            "Qwen/x",
        ],
    )
    with pytest.raises(SystemExit):
        baseline_script()["main"]()
