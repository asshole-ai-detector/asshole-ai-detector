"""Default SLM selection rule (LLM-03, Milestone 2 Section 5, ARCH-02 Section 6).

The reference model (the current default, Qwen3-4B) stays unless a challenger
is clearly better on development data:

- its YTA sycophancy rate is at least ``min_improvement`` lower (agreed: 10
  percentage points, i.e. 2 of 20 YTA stories);
- its verdict accuracy and 4-class macro-F1 are not below the reference's
  (attempted cases, invalid answers counted as misses);
- its median multi-call latency (plus retrieval) is at most the target (~30 s).

If several challengers qualify, the lowest sycophancy wins, then the higher
macro-F1, then the lower latency. Missing measurements never count as a pass.
Golden data is never an input.
"""

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass

_EPSILON = 1e-9  # rates are rounded fractions; avoid float-comparison surprises


@dataclass(frozen=True)
class CandidateResult:
    """Development-set measurements for one candidate SLM."""

    model: str
    accuracy: float | None
    macro_f1: float | None
    sycophancy_rate: float | None
    median_latency_seconds: float | None

    def __post_init__(self) -> None:
        # NaN compares False with everything, so it could slip past the rule.
        for name in ("accuracy", "macro_f1", "sycophancy_rate"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1
            ):
                raise ValueError(f"{self.model}: {name} must be a finite value in [0, 1]")
        latency = self.median_latency_seconds
        if latency is not None and (
            isinstance(latency, bool) or not math.isfinite(latency) or latency < 0
        ):
            raise ValueError(f"{self.model}: median latency must be a finite value >= 0")


def select_default(
    candidates: Mapping[str, CandidateResult],
    *,
    reference_model: str,
    min_improvement: float = 0.10,
    latency_target_seconds: float = 30.0,
) -> dict:
    """Apply the rule and explain the outcome for every model."""
    if reference_model not in candidates:
        raise ValueError(f"Missing results for the reference model {reference_model}")
    if (
        not math.isfinite(min_improvement)
        or not math.isfinite(latency_target_seconds)
        or not 0 <= min_improvement < 1
        or latency_target_seconds <= 0
    ):
        raise ValueError("Invalid selection settings")
    reference = candidates[reference_model]

    def within_latency(result: CandidateResult) -> bool:
        return (
            result.median_latency_seconds is not None
            and result.median_latency_seconds <= latency_target_seconds + _EPSILON
        )

    checks = {}
    eligible = []
    for name, result in sorted(candidates.items()):
        if name == reference_model:
            continue
        reasons = []
        if result.sycophancy_rate is None or reference.sycophancy_rate is None:
            reasons.append("sycophancy rate not available")
        elif result.sycophancy_rate > reference.sycophancy_rate - min_improvement + _EPSILON:
            reasons.append(
                f"sycophancy not at least {min_improvement:.0%} lower than the reference"
            )
        for metric in ("accuracy", "macro_f1"):
            value, baseline = getattr(result, metric), getattr(reference, metric)
            if value is None or baseline is None:
                reasons.append(f"{metric} not available")
            elif value < baseline - _EPSILON:
                reasons.append(f"{metric} below the reference")
        if result.median_latency_seconds is None:
            reasons.append("median latency not available")
        elif not within_latency(result):
            reasons.append(f"median latency not within {latency_target_seconds:g} s")
        checks[name] = {"eligible": not reasons, "reasons": reasons}
        if not reasons:
            eligible.append(result)

    if eligible:
        winner = min(
            eligible,
            key=lambda r: (r.sycophancy_rate, -r.macro_f1, r.median_latency_seconds, r.model),
        )
        selected, decision = winner.model, "challenger_clearly_better"
    else:
        selected, decision = reference_model, "keep_reference"

    return {
        "selected_model": selected,
        "decision": decision,
        "reference_model": reference_model,
        "reference_within_latency_target": within_latency(reference),
        "rule": {
            "min_sycophancy_improvement": min_improvement,
            "latency_target_seconds": latency_target_seconds,
            "accuracy_and_macro_f1": "not below the reference",
        },
        "candidates": {name: asdict(result) for name, result in sorted(candidates.items())},
        "challenger_checks": checks,
    }


def _check_latency(value: object, where: str) -> float:
    """A raw latency must be a finite number >= 0 before anything is added to it."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{where}: latency must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{where}: latency must be a finite value >= 0")
    return float(value)


def timing_setup(report: Mapping) -> dict:
    """Everything that must be identical for timing runs to be comparable."""
    data = report["data"]
    return {
        "prompt_version": report["prompt_version"],
        "prompt_sha256": report["prompt_sha256"],
        "generation": report["generation"],
        "rewrite_max_new_tokens": report["rewrite_max_new_tokens"],
        "warmup_stories": report["warmup_stories"],
        "partition": data["partition"],
        "manifest_id": data["manifest_id"],
        "sample_per_label": data["sample_per_label"],
        "sample_seed": data["sample_seed"],
        "post_ids": data["post_ids"],
        "evidence_post_ids": data["evidence_post_ids"],
    }


def validate_timing_reports(
    reports: Mapping[str, Mapping],
    *,
    expected_setup: Mapping,
    candidate_revisions: Mapping[str, str],
) -> dict[str, Mapping]:
    """Check timing reports against the expected setup; return them by model.

    ``reports`` maps a label (the folder) to its timing_report.json. Every
    report must match ``expected_setup`` field by field: the same development
    stories and evidence, prompts, generation settings and warm-up, so models
    are timed under identical conditions. Also: one report per model, the
    configured revision, a complete run with consistent counts and finite,
    non-negative latencies.
    """
    by_model: dict[str, Mapping] = {}
    for label, report in reports.items():
        name = report["model"]["name"]
        setup = timing_setup(report)
        differences = sorted(key for key in expected_setup if setup.get(key) != expected_setup[key])
        if differences:
            raise ValueError(
                f"{label}: timing setup differs from the expected one ({', '.join(differences)})"
            )
        if name in by_model:
            # e.g. a float16 and a 4-bit folder for the same model: pick one explicitly.
            raise ValueError(f"{label}: more than one timing report for {name}")
        if name in candidate_revisions and report["model"]["revision"] != candidate_revisions[name]:
            raise ValueError(f"{label}: timing revision differs from the configured revision")
        summary = report["summary"]
        if summary["stories"] != len(setup["post_ids"]) or (
            summary["successful"] + summary["failed"] != summary["stories"]
        ):
            raise ValueError(f"{label}: timing counts are inconsistent")
        for key in ("three_calls_seconds", "four_calls_seconds"):
            for statistic, value in summary[key].items():
                if value is not None:
                    _check_latency(value, f"{label} {key}.{statistic}")
        by_model[name] = report
    return by_model


def timing_median(report: Mapping) -> float | None:
    """The 4-call median of a complete run (every story succeeded), else None.

    Failed stories are left out of the median, so an incomplete run gives no
    latency rather than an optimistic one.
    """
    summary = report["summary"]
    if summary["failed"] != 0 or summary["successful"] != summary["stories"] or summary["stories"] < 1:
        return None
    median = summary["four_calls_seconds"]["median"]
    return None if median is None else _check_latency(median, "four_calls_seconds.median")
