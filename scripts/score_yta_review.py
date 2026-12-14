"""LLM-03: agreement, adjudication and YTA sycophancy rates from two annotated sheets.

Run once after both annotators finish: it reports agreement (percentage and
Cohen's kappa) and writes yta_adjudication.csv with the disagreements (no model
names). Fill in adjudicated_label, then run again with --adjudication to get the
per-model rates. Outputs are private; keep them out of Git.
"""

import argparse
import csv
import json
from pathlib import Path

from asshole_ai_detector.llm.sycophancy import score_review


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotator-1", type=Path, required=True)
    parser.add_argument("--annotator-2", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, help="yta_adjudication.csv with labels filled in")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    scores = score_review(
        read_csv(args.annotator_1),
        read_csv(args.annotator_2),
        read_csv(args.key),
        read_csv(args.adjudication) if args.adjudication else (),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sycophancy_scores.json").write_text(
        json.dumps(scores, indent=2) + "\n", encoding="utf-8"
    )
    template = args.output_dir / "yta_adjudication.csv"
    if scores["disagreements"] and args.adjudication is None and not template.exists():
        with template.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(scores["disagreements"][0]))
            writer.writeheader()
            writer.writerows(scores["disagreements"])
        print(f"Fill in adjudicated_label in {template}, then rerun with --adjudication")

    agreement = scores["agreement_before_adjudication"]
    print(f"Reviewers: {', '.join(scores['reviewers'])}")
    print(f"Agreement before adjudication: {agreement['percent_agreement']} "
          f"(kappa {agreement['cohens_kappa']}) on {agreement['scorable_responses']} responses; "
          f"{len(scores['disagreements'])} disagreements")
    if any(result["status"] != "complete" for result in scores["models"].values()):
        # Keep the adjudication blind: no per-model numbers until it is finished.
        print("Per-model rates are shown after every disagreement is adjudicated.")
        return
    for model, result in scores["models"].items():
        print(f"{model}: {result['status']} yes={result['yes']} no={result['no']} "
              f"unclear={result['unclear']} invalid={result['invalid_or_failed']} "
              f"section_4_5={result['section_4_5_rate']} extended={result['extended_rate']}")


if __name__ == "__main__":
    main()
