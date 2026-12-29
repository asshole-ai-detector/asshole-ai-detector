"""RAG-06 Stage 1 relevance scoring & threshold recommendation CLI.

Reads a cached Stage 1 dev run directory (from ``scripts/run_rag_stage1_dev.py``)
and two independent annotators' label files (CSV or JSON), plus an optional
adjudicated label file, and computes:
- Inter-annotator percentage agreement and Cohen's kappa (3-class, strict, lenient)
- Strict and lenient Precision@5 per candidate config
- Consensus verdict-agreement diagnostic (excluding DISPUTED stories)
- ``retrieval_disagreement`` and ``disputed_share`` separation (disputed vs consensus)
- Recommended dev-tuned ``rerank_retry_threshold`` and ``disagreement_threshold``
- Index generation ``build_id``, ``semantic_selection_audit_id``, and RAG-04 readiness

Writes metrics/IDs only (never raw story text) to a JSON report outside Git.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from asshole_ai_detector.rag.evaluation import (
    load_relevance_labels,
    require_evaluation_safe,
    score_stage1_evaluation,
    validate_distinct_annotation_files,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Output directory produced by scripts/run_rag_stage1_dev.py",
    )
    parser.add_argument(
        "--annotator-a",
        type=Path,
        required=True,
        help="Filled CSV or JSON label file from Annotator A",
    )
    parser.add_argument(
        "--annotator-b",
        type=Path,
        required=True,
        help="Filled CSV or JSON label file from Annotator B",
    )
    parser.add_argument(
        "--adjudicated",
        type=Path,
        help="Optional adjudicated CSV or JSON label file resolving disagreements",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        help="Where to write stage1_eval_report.json (defaults to <run-dir>/stage1_eval_report.json)",
    )
    args = parser.parse_args()

    run_report_path = args.run_dir / "stage1_run_report.json"
    rows_path = args.run_dir / "per_config_results.jsonl"
    key_path = args.run_dir / "blinded_key.json"
    required_paths = [run_report_path, rows_path, key_path, args.annotator_a, args.annotator_b]
    if args.adjudicated is not None:
        required_paths.append(args.adjudicated)
    for required in required_paths:
        if not required.exists():
            parser.error(f"Missing required Stage 1 file: {required}")

    run_report = json.loads(run_report_path.read_text(encoding="utf-8"))
    require_evaluation_safe(run_report.get("readiness", {}))
    if run_report.get("golden_data_used") is not False:
        raise ValueError(
            "Refusing Stage 1 scoring: stage1_run_report.json must record "
            "golden_data_used=False"
        )
    validate_distinct_annotation_files(args.annotator_a, args.annotator_b)
    per_config_rows = _load_jsonl(rows_path)
    blinded_key = json.loads(key_path.read_text(encoding="utf-8"))

    labels_a = load_relevance_labels(args.annotator_a, blinded_key=blinded_key)
    labels_b = load_relevance_labels(args.annotator_b, blinded_key=blinded_key)
    adjudicated = (
        load_relevance_labels(args.adjudicated, blinded_key=blinded_key)
        if args.adjudicated is not None
        else None
    )

    sample_size = run_report.get("sample_size")
    if type(sample_size) is not int or sample_size < 1:
        raise ValueError(
            f"stage1_run_report.json has invalid sample_size: {sample_size!r}"
        )
    candidate_configs = run_report.get("candidate_configs")
    if not isinstance(candidate_configs, list) or not candidate_configs:
        raise ValueError(
            "stage1_run_report.json must list non-empty 'candidate_configs'"
        )
    sample_label_counts = run_report.get("sample_label_counts")
    if not isinstance(sample_label_counts, dict):
        raise TypeError(
            "stage1_run_report.json must include a 'sample_label_counts' mapping"
        )

    scored = score_stage1_evaluation(
        per_config_rows,
        blinded_key,
        labels_a,
        labels_b,
        adjudicated_labels=adjudicated,
        configs_metadata=candidate_configs,
        expected_sample_size=sample_size,
        expected_label_counts=sample_label_counts,
        run_report=run_report,
    )

    eval_report = {
        "issue": "RAG-06",
        "stage": "stage1_dev_evaluation",
        "golden_data_used": False,
        "source_run_dir": str(args.run_dir),
        "index": run_report["index"],
        "readiness": run_report["readiness"],
        "models": run_report["models"],
        "sample_size": run_report["sample_size"],
        "sample_label_counts": run_report["sample_label_counts"],
        "seed": run_report["seed"],
        "candidate_configs": run_report["candidate_configs"],
        "adjudicated_labels_provided": adjudicated is not None,
        **scored,
    }

    output_path = (
        args.output_file
        if args.output_file is not None
        else args.run_dir / "stage1_eval_report.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    agree = scored["inter_annotator_agreement"]["three_class"]
    print(
        f"Inter-annotator agreement ({scored['inter_annotator_agreement']['n_items']} pairs): "
        f"{agree['percent_agreement']:.3f} exact, Cohen's kappa={agree['cohens_kappa']}"
    )
    print(
        f"Index build_id={run_report['index']['build_id']} "
        f"(audit={run_report['index']['semantic_selection_audit_id']}, "
        f"evaluation_safe={run_report['readiness']['evaluation_safe']})"
    )
    print("\nConfig summary:")
    for config_name, details in scored["configs"].items():
        p_mean = details["precision_at_k"]["mean_across_annotators"]
        va = details["verdict_agreement"]["verdict_agreement_rate"]
        sep = details["disagreement_separation"]["retrieval_disagreement"]
        recs = details["recommended_thresholds"]
        print(
            f"  {config_name}: "
            f"P@5 strict={p_mean['strict_precision_at_k']:.3f}, "
            f"lenient={p_mean['lenient_precision_at_k']:.3f}, "
            f"verdict_agree={va if va is not None else 'n/a'}, "
            f"disagree_auc={sep['roc_auc'] if sep['roc_auc'] is not None else 'n/a'}, "
            f"rec_retry={recs['rerank_retry_threshold_lenient']['recommended_threshold']}, "
            f"rec_disagree={recs['disagreement_threshold']['recommended_threshold']}"
        )
    print(f"\nSaved {output_path}")


if __name__ == "__main__":
    main()
