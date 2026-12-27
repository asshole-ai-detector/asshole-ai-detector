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
