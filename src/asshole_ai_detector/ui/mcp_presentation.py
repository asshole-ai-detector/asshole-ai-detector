"""Display helpers for validated UI-03 tool outputs, independent of Streamlit."""

from asshole_ai_detector.schemas.annotation import Verdict
from asshole_ai_detector.schemas.case import (
    VERDICTS,
    AITAComment,
    Probability,
    VerdictDistribution,
)
from asshole_ai_detector.schemas.tools import (
    ClassifyVerdictOutput,
    RetrievedCaseEvidence,
    RetrieveSimilarCasesOutput,
)

type ProbabilityRows = tuple[tuple[Verdict, Probability], ...]
type MetricRows = tuple[tuple[str, str], ...]

UNAVAILABLE = "Unavailable"


def classifier_probability_rows(result: ClassifyVerdictOutput) -> ProbabilityRows:
    """Keep the original five-class scale while displaying INFO separately."""
    return tuple((label, result.probabilities[label]) for label in VERDICTS)


def clarification_probability(result: ClassifyVerdictOutput) -> Probability:
    return result.probabilities["INFO"]


def format_probability(value: Probability | None) -> str:
    if value is None:
        return UNAVAILABLE
    return f"{value:.1%}"


def format_margin(result: ClassifyVerdictOutput) -> str:
    """The backend's top two classes can include INFO."""
    return f"{result.top_two_margin * 100:.1f} percentage points"


def format_entropy(result: ClassifyVerdictOutput) -> str:
    return f"{result.entropy:.3f} nats"


def distribution_rows(
    distribution: VerdictDistribution | None,
) -> ProbabilityRows | None:
    """Use the same verdict order for a case and the aggregate neighbor pool."""
    if distribution is None:
        return None
    return tuple((label, distribution[label]) for label in VERDICTS)


def format_score(value: Probability | None) -> str:
    """Significant digits keep small positive scores distinct from zero."""
    return UNAVAILABLE if value is None else f"{value:.3g}"


def retrieval_metrics(result: RetrieveSimilarCasesOutput) -> MetricRows:
    """Display backend statistics from the full neighbor pool."""
    return (
        ("Retrieval confidence", format_score(result.retrieval_confidence)),
        ("Best relevance score", format_score(result.best_reranker_score)),
        ("Neighbors considered", str(result.neighbors_considered)),
        ("Disputed share", format_probability(result.disputed_share)),
        ("Retrieval disagreement", format_score(result.retrieval_disagreement)),
        ("Retry performed", "Yes" if result.retry_performed else "No"),
    )


def retrieval_warning(
    result: RetrieveSimilarCasesOutput, *, weak_below: Probability | None
) -> str | None:
    """Flag missing or weak evidence (Milestone 2, Sections 3.5 and 4.1).

    ``weak_below`` is the configured retrieval threshold, compared with the best
    reranker score exactly as the retrieval retry rule does. With ``None`` (threshold
    unavailable) that comparison is skipped; the other checks still apply.
    """
    if not result.retrieved_cases:
        return "No precedent cases are available. Missing evidence does not imply agreement."
    if result.retrieval_confidence == 0:
        return "Weak evidence. Retrieval confidence is zero."
    if weak_below is not None and result.best_reranker_score < weak_below:
        return (
            "Weak evidence. The best relevance score "
            f"({format_score(result.best_reranker_score)}) is below the retrieval "
            f"threshold ({format_score(weak_below)}). Do not read it as agreement."
        )
    if (
        result.neighbor_verdict_distribution is None
        or result.retrieval_disagreement is None
    ):
        return (
            "Neighbor verdict statistics are unavailable. Agreement cannot be inferred."
        )
    return None


def displayed_cases(
    result: RetrieveSimilarCasesOutput,
) -> tuple[RetrievedCaseEvidence, ...]:
    """Preserve the backend's evidence selection and order."""
    return tuple(result.retrieved_cases[:5])


def case_metrics(case: RetrievedCaseEvidence) -> MetricRows:
    return (
        ("Relevance score", format_score(case.reranker_score)),
        ("Community consensus", case.derived_fields.consensus_label),
    )


def displayed_comments(case: RetrievedCaseEvidence) -> tuple[AITAComment, ...]:
    """Keep the supplied excerpts, identifiers and order intact."""
    return tuple(case.selected_comments[:3])
