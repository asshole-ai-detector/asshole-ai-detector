"""RAG-04: select Golden candidates with persisted historical tuning exclusions.

Supply --tuning-dir for EVERY unfiltered export used in development decisions.
Uses existing DATA-05 and EVAL-01 APIs; does not embed or download anything.
"""

import argparse
import json
from pathlib import Path

from asshole_ai_detector.data.pipeline import load_prepared
from asshole_ai_detector.data.semantic_provenance import select_semantic_golden
from asshole_ai_detector.evaluation.golden_selection import (
    export_golden_candidates,
    export_selection_report,
    write_golden_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tuning-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missing-context-ids", type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Golden output directory must be new or empty")

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    histories = [
        (load_prepared(path), read(path / "semantic_tuning_inventory.json"))
        for path in args.tuning_dir
    ]
    selection, audit = select_semantic_golden(
        load_prepared(args.data_dir),
        histories,
        read(args.data_dir / "semantic_duplicates.json"),
        missing_context_review_ids=(
            set(read(args.missing_context_ids)) if args.missing_context_ids else set()
        ),
        seed=args.seed,
    )
    # Audit is written last: its presence identifies a completed guarded handoff.
    export_golden_candidates(selection, args.output_dir / "golden_candidates.json")
    export_selection_report(selection, args.output_dir / "selection_report.json")
    write_golden_json(audit, args.output_dir / "semantic_selection_audit.json")
    print(json.dumps({"audit_id": audit["audit_id"], "shortages": selection.shortages}))


if __name__ == "__main__":
    main()
