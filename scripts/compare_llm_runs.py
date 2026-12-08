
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
    args = parser.parse_args()

    result, review_rows = compare_runs(
        args.baseline_dir,
        args.comparator_dir,
    )

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    (output / "comparison.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    review_path = output / "yta_human_review.csv"

    with review_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "post_id",
                "reference",
                "model",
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
        print("Valid responses:", summary["valid"])
        print("Failures:", summary["failures"])
        print("Predictions:", summary["predicted_verdicts"])
        print(
            "Median latency:",
            summary["latency_seconds"]["median"],
        )

    print("\nSaved:", output / "comparison.json")
    print("Private human-review template:", review_path)
    print("Sycophancy: NOT measured yet")


if __name__ == "__main__":
    main()
