"""Synthetic shared-contract examples for the UI-03 presentation helpers."""

import math

import pytest

from asshole_ai_detector.schemas.case import AITAComment, DerivedFields
from asshole_ai_detector.schemas.tools import (
    ClassifyVerdictOutput,
    RetrievedCaseEvidence,
    RetrieveSimilarCasesOutput,
)
from asshole_ai_detector.ui import mcp_presentation as view


@pytest.mark.parametrize("info_leads", [True, False])
def test_classifier_keeps_original_scale_and_separates_info(info_leads):
    probabilities = {
        "INFO": 0.5 if info_leads else 0.25,
        "NAH": 0.05,
        "ESH": 0.15,
        "YTA": 0.05,
        "NTA": 0.25 if info_leads else 0.5,
    }
    entropy = -sum(p * math.log(p) for p in probabilities.values())
    result = ClassifyVerdictOutput(
        probabilities=probabilities,
        predicted_class="INFO" if info_leads else "NTA",
        top_two_margin=0.25,
        entropy=entropy,
    )
    rows = view.classifier_probability_rows(result)
    assert rows == (
        ("NTA", probabilities["NTA"]),
        ("YTA", 0.05),
        ("ESH", 0.15),
        ("NAH", 0.05),
    )
    assert view.clarification_probability(result) == probabilities["INFO"]
    assert view.format_probability(view.clarification_probability(result)) == (
        "50.0%" if info_leads else "25.0%"
    )
    assert view.format_margin(result) == "25.0 percentage points"
    assert view.format_entropy(result) == f"{entropy:.3f} nats"
    assert result.probabilities == probabilities


def test_tied_classifier_has_zero_margin_and_unnormalized_entropy():
    result = ClassifyVerdictOutput(
        probabilities={"NTA": 0.2, "YTA": 0.2, "ESH": 0.2, "NAH": 0.2, "INFO": 0.2},
        predicted_class="NTA",
        top_two_margin=0,
        entropy=math.log(5),
    )
    assert view.format_margin(result) == "0.0 percentage points"
    assert view.format_entropy(result) == "1.609 nats"


def make_case(post_id: str, score: float) -> RetrievedCaseEvidence:
    comments = [
        AITAComment(
            comment_id=f"{post_id}#{rank}",
            rank=rank,
            verdict=verdict,
            text=f"Synthetic excerpt {rank}",
        )
        for rank, verdict in [
            (1, "YTA"),
            (3, "NTA"),
            (4, "YTA"),
            (6, "ESH"),
            (7, "NTA"),
        ]
    ]
    return RetrievedCaseEvidence(
        post_id=post_id,
        title=f"Synthetic precedent {post_id}",
        text="Two neighbors disagree about a shared fence.",
        url=f"https://example.invalid/{post_id}",
        derived_fields=DerivedFields.from_comments(comments),
        reranker_score=score,
        selected_comments=[comments[3], comments[0], comments[1]],
    )


@pytest.mark.parametrize("retried", [True, False])
def test_neighbor_pool_and_displayed_cases_remain_distinct(retried):
    cases = [make_case("second", 0.71), make_case("first", 0.31)]
    result = RetrieveSimilarCasesOutput(
        retrieved_cases=cases,
        neighbor_verdict_distribution={
            "NAH": 0.25,
            "ESH": 0.25,
            "NTA": 0.25,
            "YTA": 0.25,
        },
        retrieval_disagreement=1,
        disputed_share=0.3,
        retrieval_confidence=0.62,
        best_reranker_score=0.91,
        neighbors_considered=10,
        retry_performed=retried,
    )
    assert dict(view.retrieval_metrics(result)) == {
        "Retrieval confidence": "0.62",
        "Best relevance score": "0.91",
        "Neighbors considered": "10",
        "Disputed share": "30.0%",
        "Retrieval disagreement": "1",
        "Retry performed": "Yes" if retried else "No",
    }
    assert view.distribution_rows(result.neighbor_verdict_distribution) == (
        ("NTA", 0.25),
        ("YTA", 0.25),
        ("ESH", 0.25),
        ("NAH", 0.25),
    )
    case = view.displayed_cases(result)[0]
    assert view.distribution_rows(case.derived_fields.verdict_distribution) == (
        ("NTA", 0.4),
        ("YTA", 0.4),
        ("ESH", 0.2),
        ("NAH", 0.0),
    )
    assert dict(view.case_metrics(case)) == {
        "Relevance score": "0.71",
        "Community consensus": "DISPUTED",
    }
    assert view.retrieval_warning(result, weak_below=0.5) is None


def test_case_limit_preserves_supplied_order_and_original_pool():
    ids = ["f", "b", "a", "e", "c", "d"]
    result = RetrieveSimilarCasesOutput(
        retrieved_cases=[make_case(post_id, 0.5) for post_id in ids],
        neighbors_considered=6,
        retrieval_confidence=0.5,
        best_reranker_score=0.5,
        disputed_share=1,
    )
    assert [case.post_id for case in view.displayed_cases(result)] == ids[:5]
    assert [case.post_id for case in result.retrieved_cases] == ids
    assert dict(view.retrieval_metrics(result))["Neighbors considered"] == "6"


def test_three_selected_excerpts_keep_ids_text_and_backend_order():
    case = make_case("sample", 0.7)
    excerpts = view.displayed_comments(case)
    assert [(c.comment_id, c.text) for c in excerpts] == [
        ("sample#6", "Synthetic excerpt 6"),
        ("sample#1", "Synthetic excerpt 1"),
        ("sample#3", "Synthetic excerpt 3"),
    ]
    assert list(excerpts) == case.selected_comments


def test_empty_retrieval_distinguishes_zero_from_unavailable():
    result = RetrieveSimilarCasesOutput(
        retrieval_confidence=0, best_reranker_score=0, neighbors_considered=0
    )
    assert view.displayed_cases(result) == ()
    assert "No precedent cases" in view.retrieval_warning(result, weak_below=0.5)
    assert view.distribution_rows(result.neighbor_verdict_distribution) is None
    metrics = dict(view.retrieval_metrics(result))
    assert metrics["Retrieval confidence"] == metrics["Best relevance score"] == "0"
    assert (
        metrics["Disputed share"] == metrics["Retrieval disagreement"] == "Unavailable"
    )


@pytest.mark.parametrize("score", [0.0, 0.7])
def test_zero_confidence_and_missing_statistics_have_distinct_warnings(score):
    result = RetrieveSimilarCasesOutput(
        retrieved_cases=[make_case("sample", score)],
        retrieval_confidence=score,
        best_reranker_score=score,
        neighbors_considered=1,
        disputed_share=1,
    )
    warning = view.retrieval_warning(result, weak_below=0.5)
    assert (
        "confidence is zero" if score == 0 else "statistics are unavailable"
    ) in warning
    assert view.distribution_rows(result.neighbor_verdict_distribution) is None
    assert dict(view.retrieval_metrics(result))["Disputed share"] == "100.0%"


@pytest.mark.parametrize("confidence", [1e-8, 0.01, 0.49, 0.5, 0.99])
def test_best_score_below_threshold_is_weak_and_zero_statistics_are_valid(confidence):
    case = RetrievedCaseEvidence(
        post_id="case1",
        title="Synthetic case",
        text="A disagreement about watering plants.",
        url="https://example.invalid/case1",
        derived_fields=DerivedFields(
            verdict_distribution={"NAH": 1, "ESH": 0, "NTA": 0, "YTA": 0},
            top_verdict="NAH",
            consensus_label="NAH",
            n_valid=5,
        ),
        reranker_score=confidence,
        selected_comments=[
            AITAComment(
                comment_id="case1#2", rank=2, verdict="NAH", text="Synthetic comment."
            )
        ],
    )
    result = RetrieveSimilarCasesOutput(
        retrieved_cases=[case],
        neighbors_considered=1,
        retrieval_confidence=confidence,
        best_reranker_score=confidence,
        neighbor_verdict_distribution=case.derived_fields.verdict_distribution,
        retrieval_disagreement=0,
        disputed_share=0,
    )
    metrics = dict(view.retrieval_metrics(result))
    assert float(metrics["Retrieval confidence"]) == confidence
    assert metrics["Disputed share"] == "0.0%"
    assert metrics["Retrieval disagreement"] == "0"
    assert dict(view.case_metrics(case))["Community consensus"] == "NAH"
    assert len(view.displayed_comments(case)) == 1
    warning = view.retrieval_warning(result, weak_below=0.5)
    if confidence < 0.5:
        assert "Weak evidence" in warning and "threshold (0.5)" in warning
    else:
        assert warning is None


def test_weak_evidence_uses_best_score_not_mean_confidence():
    result = RetrieveSimilarCasesOutput(
        retrieved_cases=[make_case("sample", 0.6)],
        neighbors_considered=5,
        retrieval_confidence=0.3,
        best_reranker_score=0.6,
        neighbor_verdict_distribution={"NTA": 1, "YTA": 0, "ESH": 0, "NAH": 0},
        retrieval_disagreement=0,
        disputed_share=1,
    )
    assert view.retrieval_warning(result, weak_below=0.5) is None
    assert "Weak evidence" in view.retrieval_warning(result, weak_below=0.61)


def test_unavailable_threshold_skips_only_the_score_comparison():
    result = RetrieveSimilarCasesOutput(
        retrieved_cases=[make_case("sample", 0.1)],
        neighbors_considered=1,
        retrieval_confidence=0.1,
        best_reranker_score=0.1,
        disputed_share=1,
    )
    assert "statistics are unavailable" in view.retrieval_warning(
        result, weak_below=None
    )
    empty = RetrieveSimilarCasesOutput(
        retrieval_confidence=0, best_reranker_score=0, neighbors_considered=0
    )
    assert "No precedent cases" in view.retrieval_warning(empty, weak_below=None)
