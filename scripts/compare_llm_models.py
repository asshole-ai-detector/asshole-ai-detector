"""LLM-03: compare several saved direct-baseline runs and prepare the blinded YTA review.

Writes comparison.json, one review sheet per annotator (identical blinded rows)
and the private key. Every output is private (it contains model answers about
Reddit stories); keep it under artifacts/ or the shared Drive, never in Git.
"""

import argparse
import csv
import json
from pathlib import Path

from asshole_ai_detector.llm.comparison import compare_many

REVIEW_FIELDS = [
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
]
ANNOTATOR_SHEETS = ("yta_review_annotator_1.csv", "yta_review_annotator_2.csv")
KEY_FILE = "yta_review_key.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, action="append", required=True,
        help="A saved run folder; repeat for every model (the first is the reference)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-historical-prompt",
        action="store_true",
        help="Compare runs whose shared prompt differs from the current prompts.py",
    )
    args = parser.parse_args()

    paths = [args.output_dir / name for name in ("comparison.json", *ANNOTATOR_SHEETS, KEY_FILE)]
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        # A re-run must never erase annotations.
        raise FileExistsError(f"Refusing to overwrite: {', '.join(existing)}. Use a new --output-dir.")

    report, rows, key = compare_many(
        args.run_dir, require_current_prompt=not args.allow_historical_prompt
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "comparison.json").open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for name in ANNOTATOR_SHEETS:
        with (args.output_dir / name).open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    # Private key: share it only after both annotators and the adjudication are done.
    with (args.output_dir / KEY_FILE).open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["response_id", "post_id", "model", "response_sha256"]
        )
        writer.writeheader()
        writer.writerows(key)

    print(f"Sample: {report['sample_size']} stories; paired valid consensus: "
          f"{report['paired_valid_consensus_count']}")
    header = f"{'model':<36} {'valid':>6} {'acc(att)':>9} {'F1(att)':>8} {'F1(valid)':>9} {'median s':>9} {'p95 s':>7}"
    print(header)
    for name, model in report["models"].items():
        summary = model["summary"]
        print(
            f"{name:<36} {summary['valid_rate']!s:>6} {model['attempted']['accuracy']!s:>9} "
            f"{model['attempted']['macro_f1']!s:>8} {model['macro_f1']['macro_f1']!s:>9} "
            f"{summary['latency_seconds']['median']!s:>9} {summary['latency_seconds']['p95']!s:>7}"
        )
        print(f"  predicted: {summary['predicted_verdicts']}  failures: {summary['failures']}")
    print(f"\n{report['yta_review_responses']} blinded YTA responses in {', '.join(ANNOTATOR_SHEETS)}")
    print(f"Private key (keep away from annotators): {args.output_dir / KEY_FILE}")


if __name__ == "__main__":
    main()
