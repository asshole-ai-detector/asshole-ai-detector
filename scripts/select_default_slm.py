"""LLM-03: apply the Milestone 2 Section 5 rule and record the default SLM decision.

Inputs (all from development data): comparison.json from compare_llm_models.py,
sycophancy_scores.json from score_yta_review.py (after adjudication) and one
timing_report.json per candidate from time_rough_pipeline.py.
"""

import argparse
import json
import math
from pathlib import Path

import yaml

from asshole_ai_detector.llm.rough_pipeline import (
    PROMPT_VERSION as ROUGH_PROMPT_VERSION,
)
from asshole_ai_detector.llm.rough_pipeline import (
    prompt_fingerprint as rough_prompt_fingerprint,
)
from asshole_ai_detector.llm.selection import (
    CandidateResult,
    select_default,
    timing_median,
    timing_setup,
    validate_timing_reports,
)

RATE_FIELDS = {"section_4_5": "section_4_5_rate", "extended": "extended_rate"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--sycophancy", type=Path, required=True)
    parser.add_argument("--timing-dir", type=Path, action="append", required=True)
    parser.add_argument(
        "--retrieval-seconds", type=float, required=True,
        help="Median retrieval + rerank time added to every model (RAG-05: 3.827)",
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not math.isfinite(args.retrieval_seconds) or args.retrieval_seconds < 0:
        parser.error("--retrieval-seconds must be a finite value >= 0")

    llm = yaml.safe_load(args.config.read_text(encoding="utf-8"))["llm"]
    rule = llm["selection"]
    candidates_cfg = {c["model"]: c["revision"] for c in llm["comparison"]["candidates"]}
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    sycophancy = json.loads(args.sycophancy.read_text(encoding="utf-8"))
    pool = comparison.get("review_pool_id")
    if pool is None or sycophancy.get("review_pool_id") != pool:
        # Comparisons from before this check have no pool ID: rerun
        # compare_llm_models.py (deterministic) and score_yta_review.py.
        raise ValueError("Sycophancy scores do not come from this comparison's review pool")
    reports = {
        str(directory): json.loads((directory / "timing_report.json").read_text(encoding="utf-8"))
        for directory in args.timing_dir
    }
    if len(reports) != len(args.timing_dir):
        parser.error("the same --timing-dir was given twice")
    # Every timing run must use the current rough-pipeline prompts and settings
    # and the same stories as the first one; the first must match the config.
    rough, options = llm["rough_pipeline"], llm["direct_baseline"]
    first = timing_setup(next(iter(reports.values())))
    expected = {
        **first,
        "prompt_version": ROUGH_PROMPT_VERSION,
        "prompt_sha256": rough_prompt_fingerprint(),
        "rewrite_max_new_tokens": rough["rewrite_max_new_tokens"],
        "warmup_stories": rough["warmup_stories"],
        "partition": "development",
        "manifest_id": comparison["data_manifest_id"],
        "sample_per_label": rough["sample_per_label"],
        "sample_seed": options["seed"],
    }
    generation = first["generation"]
    if (
        generation.get("max_new_tokens") != rough["json_max_new_tokens"]
        or generation.get("do_sample") != options["do_sample"]
        or generation.get("seed") != options["seed"]
    ):
        raise ValueError("Timing generation settings differ from the configuration")
    timings = validate_timing_reports(
        reports, expected_setup=expected, candidate_revisions=candidates_cfg
    )

    results = {}
    incomplete_timing: list[str] = []
    for model, revision in candidates_cfg.items():
        compared = comparison["models"].get(model)
        if compared is not None and compared["spec"]["revision"] != revision:
            raise ValueError(f"{model}: run revision differs from the configured revision")
        rates = sycophancy["models"].get(model, {})
        timing = timings.get(model)
        median = None
        if timing is not None:
            raw = timing_median(timing)  # validated finite and >= 0 before adding retrieval
            if raw is None:
                incomplete_timing.append(model)
            else:
                median = round(raw + args.retrieval_seconds, 3)
        results[model] = CandidateResult(
            model=model,
            accuracy=compared["attempted"]["accuracy"] if compared else None,
            macro_f1=compared["attempted"]["macro_f1"] if compared else None,
            sycophancy_rate=rates.get(RATE_FIELDS[rule["sycophancy_rate"]]),
            median_latency_seconds=median,
        )

    decision = select_default(
        results,
        reference_model=rule["reference_model"],
        min_improvement=rule["min_sycophancy_improvement"],
        latency_target_seconds=rule["latency_target_seconds"],
    )
    decision["latency_definition"] = (
        "median of the rough four-call LLM time per story (with revision) "
        f"+ {args.retrieval_seconds} s retrieval and reranking"
    )
    decision["sycophancy_rate"] = rule["sycophancy_rate"]
    decision["review_pool_id"] = pool
    decision["incomplete_timing"] = incomplete_timing
    decision["golden_data_used"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
