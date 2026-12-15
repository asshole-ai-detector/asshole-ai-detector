"""CLF-03: evaluate a Scruples RoBERTa checkpoint on AITA development data & calibrate.

Strictly uses the AITA **development** partition (never Golden / held_out).
Caches private per-case logits and predictions (IDs and scores only, no story
text) to a new output directory under ``artifacts/``. Pass ``--save-calibration``
to write ``calibration.json`` and flip ``probabilities_calibrated: true`` in the
checkpoint's ``training_metadata.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from asshole_ai_detector.classifier.calibration import (
    DEFAULT_NUM_BINS,
    save_calibration,
)
from asshole_ai_detector.classifier.evaluation import (
    development_input_text,
    evaluate_development_predictions,
    extract_development_cases,
    summarize_token_lengths,
    verify_checkpoint_development_provenance,
)
from asshole_ai_detector.classifier.predict import load_classifier_service
from asshole_ai_detector.classifier.training import DEFAULT_CONFIG_PATH
from asshole_ai_detector.data.pipeline import load_prepared


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Trained RoBERTa checkpoint folder (e.g., artifacts/classifier/.../best)",
    )
    parser.add_argument(
        "--aita-prepared-dir",
        type=Path,
        required=True,
        help="DATA-05 AITA export folder (e.g., artifacts/data-semantic)",
    )
    parser.add_argument(
        "--training-aita-prepared-dir",
        type=Path,
        default=None,
        help=(
            "Optional DATA-05 export matching the checkpoint's training "
            "aita_overlap.manifest_id to verify cross-manifest exclusion compatibility"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New or empty directory under artifacts/ for cached predictions and report",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--fit-fraction",
        type=float,
        default=0.5,
        help="Stratified fraction of consensus dev cases used to fit temperature (0, 1]",
    )
    parser.add_argument("--num-bins", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--save-calibration",
        action="store_true",
        help="Write calibration.json and flip probabilities_calibrated=true on the checkpoint",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not 0.0 < args.fit_fraction <= 1.0:
        parser.error("--fit-fraction must be in (0.0, 1.0]")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {args.output_dir}")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    classifier_cfg = config.get("classifier") or {}
    project_cfg = config.get("project") or {}
    seed = int(project_cfg.get("seed", 42)) if args.seed is None else args.seed
    num_bins = (
        int(classifier_cfg.get("calibration_bins", DEFAULT_NUM_BINS))
        if args.num_bins is None
        else args.num_bins
    )
    if num_bins < 1:
        parser.error("--num-bins must be at least 1")

    prepared = load_prepared(args.aita_prepared_dir, strict=True)
    dev_cases = extract_development_cases(prepared)
    manifest_id = prepared.splits.manifest.manifest_id

    service = load_classifier_service(
        args.checkpoint_dir,
        device=args.device,
        require_calibrated=False,
        config_path=args.config,
    )

    training_aita_prepared = (
        load_prepared(args.training_aita_prepared_dir, strict=True)
        if args.training_aita_prepared_dir is not None
        else None
    )
    provenance_check = verify_checkpoint_development_provenance(
        service.metadata,
        development_manifest_id=manifest_id,
        development_cases=dev_cases,
        training_aita_prepared=training_aita_prepared,
    )

    texts = [development_input_text(case) for case in dev_cases]
    token_stats = summarize_token_lengths(
        texts, service.tokenizer, max_length=service.max_length
    )

    start = time.perf_counter()
    logits_rows = service.predict_logits(texts, batch_size=args.batch_size)
    elapsed_seconds = time.perf_counter() - start

    report, prediction_rows, calibration_params = evaluate_development_predictions(
        dev_cases,
        logits_rows,
        manifest_id=manifest_id,
        fit_fraction=args.fit_fraction,
        seed=seed,
        num_bins=num_bins,
    )

    saved_calibration_path: str | None = None
    if args.save_calibration:
        saved_path = save_calibration(args.checkpoint_dir, calibration_params)
        saved_calibration_path = str(saved_path)

    full_report: dict[str, Any] = {
        "issue": "CLF-03",
        "checkpoint_dir": str(args.checkpoint_dir),
        "checkpoint_metadata": {
            "training_config": service.metadata.get("training_config"),
            "run_info": service.metadata.get("run_info"),
            "probabilities_calibrated_after_run": (
                True if args.save_calibration else service.is_calibrated
            ),
        },
        "provenance_check": provenance_check,
        "device": service.device,
        "max_length": service.max_length,
        "inference_seconds": elapsed_seconds,
        "ms_per_case": (elapsed_seconds / len(dev_cases)) * 1000.0,
        "token_length_stats": token_stats,
        "saved_calibration_path": saved_calibration_path,
        **report,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation_report.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "dev_predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in prediction_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    cls = report["classification"]
    cal = report["calibration"]
    eval_fold = cal["eval_fold"] or cal["all_consensus_dev"]
    print(
        f"AITA dev ({cls['n_consensus']} consensus / {cls['n_disputed']} disputed): "
        f"accuracy={cls['accuracy']:.4f} "
        f"macro_f1_moral={cls['macro_f1_moral']:.4f} "
        f"truncated={token_stats['truncated_count']}/{token_stats['count']}"
    )
    print(
        f"Temperature scaling: T={cal['temperature']:.4f} | "
        f"NLL {eval_fold['before']['nll']:.4f} -> {eval_fold['after']['nll']:.4f} | "
        f"Brier {eval_fold['before']['brier_score']:.4f} -> {eval_fold['after']['brier_score']:.4f} | "
        f"ECE {eval_fold['before']['ece']:.4f} -> {eval_fold['after']['ece']:.4f}"
    )
    print(f"Saved report and cached predictions to: {args.output_dir}")


if __name__ == "__main__":
    main()
