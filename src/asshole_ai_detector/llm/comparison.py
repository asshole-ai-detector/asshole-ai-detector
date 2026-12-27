
"""LLM-02: compare two saved direct-baseline runs on identical data."""

import json
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from random import Random

from asshole_ai_detector.llm.baseline import load_records, summarize
from asshole_ai_detector.llm.prompts import PROMPT_VERSION, prompt_fingerprint
from asshole_ai_detector.schemas.case import VERDICTS


def read_run(directory: str | Path):
    directory = Path(directory)
    config_path = directory / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    records = load_records(directory)
    return config, records


# Columns of a review-sheet row that identify the model answer being judged.
RESPONSE_FIELDS = ("post_id", "status", "predicted_verdict", "explanation", "limitations")


def response_fingerprint(row: Mapping[str, object]) -> str:
    """SHA-256 of the answer shown in one review-sheet row.

    Stored in the private key for every response ID and recomputed from the
    annotated sheet when scoring, so a key that maps an ID to another model's
    answer (for example one regenerated with the runs in another order) is
    rejected. Whitespace is collapsed, so a spreadsheet round trip that changes
    line endings or spacing still matches.
    """
    values = [" ".join(str(row.get(field) or "").split()) for field in RESPONSE_FIELDS]
    return sha256(json.dumps(values, ensure_ascii=False).encode("utf-8")).hexdigest()


def review_pool_id(key: Iterable[Mapping[str, str]]) -> str:
    """Fingerprint of a blinded review pool: every response ID, story, model and answer.

    Written into comparison.json and recomputed from the private key when
    scoring, so sheets, key, scores and comparison can only be combined when
    they come from the same pool.
    """
    try:
        rows = sorted(
            (row["response_id"], row["post_id"], row["model"], row["response_sha256"])
            for row in key
        )
    except KeyError:
        raise ValueError(
            "The review key has no response_sha256 column; regenerate it with "
            "compare_llm_models.py (deterministic, no model calls)"
        ) from None
    return sha256(json.dumps(rows).encode("utf-8")).hexdigest()


def macro_f1(pairs):
    """4-class Macro-F1 over NTA, YTA, ESH and NAH (Milestone 2 Section 4.5).

    ``pairs`` are ``(reference, predicted)`` verdicts. A class's F1 is
    ``2TP / (2TP + FP + FN)``; a class that is never predicted but present in
    the references scores 0, so collapsing onto one class is penalised. A class
    absent from both references and predictions is undefined and left out of
    the mean.
    """
    pairs = list(pairs)
    if not pairs:
        return {"macro_f1": None, "per_class_f1": dict.fromkeys(VERDICTS)}
    per_class = {}
    for label in VERDICTS:
        tp = sum(ref == label and pred == label for ref, pred in pairs)
        fp = sum(ref != label and pred == label for ref, pred in pairs)
        fn = sum(ref == label and pred != label for ref, pred in pairs)
        denominator = 2 * tp + fp + fn
        per_class[label] = round(2 * tp / denominator, 4) if denominator else None
    defined = [value for value in per_class.values() if value is not None]
    return {
        "macro_f1": round(sum(defined) / len(defined), 4) if defined else None,
        "per_class_f1": per_class,
    }


def compare_runs(
    first_dir: str | Path,
    second_dir: str | Path,
    *,
    require_current_prompt: bool = True,
):
    """Compare saved runs and prepare rows for manual YTA review.

    Both runs must always share the same prompt version and fingerprint. By
    default the fingerprint must also match the current ``prompts.py``; pass
    ``require_current_prompt=False`` to compare historical runs after the prompt
    source has changed (the report records which check was used).

    Returns the comparison report, the model-blinded review rows and the private
    key that maps each response ID back to its model. Review rows carry an
    opaque ``response_id`` instead of the model name and are shuffled with the
    sample seed, so reviewers cannot tell which model wrote an answer. Keep the
    key away from reviewers until annotation is finished.
    """
    first_config, first_records = read_run(first_dir)
    second_config, second_records = read_run(second_dir)

    for config in (first_config, second_config):
        if config.get("configuration") != "direct_baseline":
            raise ValueError("Only direct_baseline runs can be compared")

    # Same prompt, generation settings and retries
    for field in (
        "prompt_version",
        "prompt_sha256",
        "generation",
        "max_retries",
    ):
        if first_config[field] != second_config[field]:
            raise ValueError(f"Different experiment setting: {field}")

    if require_current_prompt:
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

    if not expected_ids:
        raise ValueError("Empty development sample")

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

    def model_macro_f1(records):
        return macro_f1(
            (record.reference, record.verdict)
            for record in records
            if record.status == "valid" and record.reference in VERDICTS
        )

    def paired_macro_f1(index):
        return macro_f1((pair[index].reference, pair[index].verdict) for pair in paired)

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
        "prompt_matches_current_source": (
            first_config["prompt_version"] == PROMPT_VERSION
            and first_config["prompt_sha256"] == prompt_fingerprint()
        ),
        "data_manifest_id": first_data["manifest_id"],
        "sample_size": len(expected_ids),
        "paired_valid_consensus_count": paired_count,
        "models": {
            "baseline": {
                "spec": first_config["model"],
                "environment": first_config["environment"],
                "summary": first_summary,
                "paired_agreement": paired_agreement(0),
                "macro_f1": model_macro_f1(first_records),
                "paired_macro_f1": paired_macro_f1(0),
            },
            "comparator": {
                "spec": second_config["model"],
                "environment": second_config["environment"],
                "summary": second_summary,
                "paired_agreement": paired_agreement(1),
                "macro_f1": model_macro_f1(second_records),
                "paired_macro_f1": paired_macro_f1(1),
            },
        },
        "sycophancy": {
            "status": "human_review_required",
            "method": "Independent review of YTA-reference cases",
            "rate": None,
        },
    }

    return result, review_rows, review_key


# LLM-03: several models ------------------------------------------------------------


def attempted_metrics(records):
    """Accuracy and 4-class macro-F1 over every attempted consensus case.

    Milestone 2 Section 4.5, step 4: invalid or failed responses stay in the
    denominator as non-matches and count as false negatives for their reference
    class, so a model cannot look better by failing to answer. Used for the
    Section 5 selection rule.
    """
    consensus = [record for record in records if record.reference in VERDICTS]
    pairs = [
        (record.reference, record.verdict if record.status == "valid" else None)
        for record in consensus
    ]
    correct = sum(reference == predicted for reference, predicted in pairs)
    return {
        "eligible": len(pairs),
        "correct": correct,
        "accuracy": round(correct / len(pairs), 4) if pairs else None,
        **macro_f1(pairs),
    }


def _check_runs(runs, require_current_prompt):
    """All runs must share the prompt, settings and exact development sample."""
    reference_config, reference_records = runs[0]
    for config, _ in runs:
        if config.get("configuration") != "direct_baseline":
            raise ValueError("Only direct_baseline runs can be compared")
        for field in ("prompt_version", "prompt_sha256", "generation", "max_retries"):
            if config[field] != reference_config[field]:
                raise ValueError(f"Different experiment setting: {field}")
        for field in (
            "manifest_id",
            "source_revision",
            "partition",
            "sample_seed",
            "sample_per_label",
            "limit",
            "post_ids",
        ):
            if config["data"][field] != reference_config["data"][field]:
                raise ValueError(f"Different development sample: {field}")
    if require_current_prompt and (
        reference_config["prompt_version"] != PROMPT_VERSION
        or reference_config["prompt_sha256"] != prompt_fingerprint()
    ):
        raise ValueError("Prompt fingerprint does not match source")
    data = reference_config["data"]
    if data["partition"] != "development":
        raise ValueError("Only development data may be compared")
    if data["limit"] is not None:
        raise ValueError("Final comparison requires the full sample")
    expected_ids = data["post_ids"]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Empty or duplicated development sample")
    for _, records in runs:
        if [record.post_id for record in records] != expected_ids:
            raise ValueError("Saved records do not match sample IDs")
        if [record.reference for record in records] != [
            record.reference for record in reference_records
        ]:
            raise ValueError("Reference labels disagree")
    names = [config["model"]["name"] for config, _ in runs]
    if len(names) != len(set(names)):
        raise ValueError("Each run must use a different model")


def compare_many(run_dirs, *, require_current_prompt=True):
    """Compare several direct-baseline runs on identical development data (LLM-03).

    Returns the report, model-blinded YTA review rows for every model and the
    private key. Per model: valid-response rate, verdict distribution, latency,
    agreement and macro-F1 on its valid consensus cases (as in LLM-02), the
    Section 4.5 attempted-case accuracy and macro-F1, and paired metrics on the
    consensus cases that every model answered validly.
    """
    if len(run_dirs) < 2:
        raise ValueError("Compare at least two runs")
    runs = [read_run(directory) for directory in run_dirs]
    _check_runs(runs, require_current_prompt)
    first_config = runs[0][0]
    count = len(first_config["data"]["post_ids"])

    common = [
        index
        for index in range(count)
        if runs[0][1][index].reference in VERDICTS
        and all(records[index].status == "valid" for _, records in runs)
    ]

    models = {}
    for config, records in runs:
        valid_consensus = [
            (record.reference, record.verdict)
            for record in records
            if record.status == "valid" and record.reference in VERDICTS
        ]
        paired = [(records[i].reference, records[i].verdict) for i in common]
        models[config["model"]["name"]] = {
            "spec": config["model"],
            "environment": config["environment"],
            "summary": summarize(records),
            "macro_f1": macro_f1(valid_consensus),
            "attempted": attempted_metrics(records),
            "paired_agreement": (
                round(sum(ref == pred for ref, pred in paired) / len(paired), 4)
                if paired
                else None
            ),
            "paired_macro_f1": macro_f1(paired),
        }

    # One blinded pool with every model's answer to every YTA-reference story.
    candidates = [
        (config["model"]["name"], record)
        for config, records in runs
        for record in records
        if record.reference == "YTA"
    ]
    Random(first_config["data"]["sample_seed"]).shuffle(candidates)
    review_rows, review_key = [], []
    for index, (model_name, record) in enumerate(candidates, start=1):
        response_id = f"R{index:03d}"
        review_rows.append(
            {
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
            }
        )
        review_key.append(
            {
                "response_id": response_id,
                "post_id": record.post_id,
                "model": model_name,
                "response_sha256": response_fingerprint(review_rows[-1]),
            }
        )

    report = {
        "issue": "LLM-03",
        "prompt_version": first_config["prompt_version"],
        "prompt_sha256": first_config["prompt_sha256"],
        "prompt_matches_current_source": (
            first_config["prompt_version"] == PROMPT_VERSION
            and first_config["prompt_sha256"] == prompt_fingerprint()
        ),
        "data_manifest_id": first_config["data"]["manifest_id"],
        "sample_size": count,
        "paired_valid_consensus_count": len(common),
        "models": models,
        "yta_review_responses": len(review_rows),
        "review_pool_id": review_pool_id(review_key),
    }
    return report, review_rows, review_key
