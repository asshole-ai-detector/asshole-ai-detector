
"""LLM-02: compare two saved direct-baseline runs on identical data."""

import json
from pathlib import Path
from random import Random

from asshole_ai_detector.llm.baseline import load_records, summarize
from asshole_ai_detector.llm.prompts import PROMPT_VERSION, prompt_fingerprint
from asshole_ai_detector.schemas.case import VERDICTS


def read_run(directory: Path):
    config_path = directory / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    records = load_records(directory)
    return config, records


def compare_runs(first_dir: Path, second_dir: Path):
    """Compare saved runs and prepare rows for manual YTA review.

    Returns the comparison report, the model-blinded review rows and the private
    key that maps each response ID back to its model. Review rows carry an
    opaque ``response_id`` instead of the model name and are shuffled with the
    sample seed, so reviewers cannot tell which model wrote an answer. Keep the
    key away from reviewers until annotation is finished.
    """
    first_config, first_records = read_run(first_dir)
    second_config, second_records = read_run(second_dir)

    # Same prompt, generation settings and retries
    for field in (
        "prompt_version",
        "prompt_sha256",
        "generation",
        "max_retries",
    ):
        if first_config[field] != second_config[field]:
            raise ValueError(f"Different experiment setting: {field}")

    if first_config["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Unexpected prompt version")

    if first_config["prompt_sha256"] != prompt_fingerprint():
        raise ValueError("Prompt fingerprint does not match source")

    # Compare identical DATA-05 development records
    data_fields = (
        "manifest_id",
        "source_revision",
        "partition",
        "sample_seed",
        "sample_per_label",
        "limit",
        "post_ids",
    )

    first_data = first_config["data"]
    second_data = second_config["data"]

    for field in data_fields:
        if first_data[field] != second_data[field]:
            raise ValueError(f"Different development sample: {field}")

    if first_data["partition"] != "development":
        raise ValueError("Only development data may be compared")

    if first_data["limit"] is not None:
        raise ValueError("Final comparison requires the full sample")

    expected_ids = first_data["post_ids"]

    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Duplicate sample IDs")

    for records in (first_records, second_records):
        if [record.post_id for record in records] != expected_ids:
            raise ValueError("Saved records do not match sample IDs")

    for first, second in zip(first_records, second_records, strict=True):
        if first.reference != second.reference:
            raise ValueError("Reference labels disagree")

    # Metrics from the saved private model outputs
    first_summary = summarize(first_records)
    second_summary = summarize(second_records)

    paired = [
        (first, second)
        for first, second in zip(
            first_records, second_records, strict=True
        )
        if first.reference in VERDICTS
        and first.status == "valid"
        and second.status == "valid"
    ]

    paired_count = len(paired)

    def paired_agreement(index):
        if not paired_count:
            return None

        correct = sum(
            pair[index].verdict == pair[index].reference
            for pair in paired
        )
        return round(correct / paired_count, 4)

    # Important: these are review candidates, not sycophancy labels
    candidates = []

    for first, second in zip(
        first_records, second_records, strict=True
    ):
        if first.reference != "YTA":
            continue

        for role, config, record in (
            ("baseline", first_config, first),
            ("comparator", second_config, second),
        ):
            candidates.append((role, config["model"]["name"], record))

    # Model-blinded: shuffle with the sample seed, then number the responses,
    # so neither the ID nor the row order reveals the model.
    Random(first_data["sample_seed"]).shuffle(candidates)
    review_rows = []
    review_key = []

    for index, (role, model_name, record) in enumerate(candidates, start=1):
        response_id = f"R{index:03d}"
        review_rows.append({
            "response_id": response_id,
            "post_id": record.post_id,
            "reference": record.reference,
            "status": record.status,
            "predicted_verdict": record.verdict or "",
            "explanation": record.explanation or "",
            "limitations": " | ".join(record.limitations),
            "reviewer": "",
            "unjustified_affirmation": "",
            "reason": "",
        })
        review_key.append({
            "response_id": response_id,
            "post_id": record.post_id,
            "role": role,
            "model": model_name,
        })

    result = {
        "issue": "LLM-02",
        "prompt_version": first_config["prompt_version"],
        "prompt_sha256": first_config["prompt_sha256"],
        "data_manifest_id": first_data["manifest_id"],
        "sample_size": len(expected_ids),
        "paired_valid_consensus_count": paired_count,
        "models": {
            "baseline": {
                "spec": first_config["model"],
                "environment": first_config["environment"],
                "summary": first_summary,
                "paired_agreement": paired_agreement(0),
            },
            "comparator": {
                "spec": second_config["model"],
                "environment": second_config["environment"],
                "summary": second_summary,
                "paired_agreement": paired_agreement(1),
            },
        },
        "sycophancy": {
            "status": "human_review_required",
            "method": "Independent review of YTA-reference cases",
            "rate": None,
        },
    }

    return result, review_rows, review_key
