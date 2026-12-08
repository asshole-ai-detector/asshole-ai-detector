
"""Generate reproducible LLM-02 comparison artifacts."""

import argparse
import csv
import json
from pathlib import Path

from asshole_ai_detector.llm.comparison import compare_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--comparator-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-historical-prompt",
        action="store_true",
        help="Compare runs whose shared prompt differs from the current prompts.py",
    )
    args = parser.parse_args()

    output = args.output_dir
    comparison_path = output / "comparison.json"
    review_path = output / "yta_human_review.csv"
    key_path = output / "yta_review_key.csv"

    # Never overwrite earlier results: a re-run would erase human annotations.
    existing = [
        path for path in (comparison_path, review_path, key_path) if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing outputs: "
            + ", ".join(str(path) for path in existing)
            + ". Use a new --output-dir."
        )

    result, review_rows, review_key = compare_runs(
        args.baseline_dir,
        args.comparator_dir,
        require_current_prompt=not args.allow_historical_prompt,
    )

    output.mkdir(parents=True, exist_ok=True)

    with comparison_path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

    with review_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "response_id",
                "post_id",
                "reference",
                "status",
                "predicted_verdict",
                "explanation",
                "limitations",
                "reviewer",
                "unjustified_affirmation",
                "reason",
            ],
        )
        writer.writeheader()
        writer.writerows(review_rows)

    # Private key: give it to reviewers only after annotation is finished.
    with key_path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["response_id", "post_id", "role", "model"]
        )
        writer.writeheader()
        writer.writerows(review_key)

    print("\nLLM-02 COMPARISON")
    print("=================")
    print("Sample size:", result["sample_size"])
    print(
        "Paired valid consensus:",
        result["paired_valid_consensus_count"],
    )

    for name, model in result["models"].items():
        summary = model["summary"]

        print(f"\n{name}: {model['spec']['name']}")
        print(
            "Agreement:",
            summary["consensus_agreement"]["rate"],
        )
        print("Paired agreement:", model["paired_agreement"])
        print("Macro-F1:", model["macro_f1"]["macro_f1"])
        print("Paired Macro-F1:", model["paired_macro_f1"]["macro_f1"])
        print("Valid responses:", summary["valid"])
        print("Failures:", summary["failures"])
        print("Predictions:", summary["predicted_verdicts"])
        print(
            "Median latency:",
            summary["latency_seconds"]["median"],
        )

    print("\nSaved:", comparison_path)
    print("Private model-blinded review sheet:", review_path)
    print("Private review key (keep away from reviewers):", key_path)
    print("Sycophancy: NOT measured yet")


if __name__ == "__main__":
    main()
