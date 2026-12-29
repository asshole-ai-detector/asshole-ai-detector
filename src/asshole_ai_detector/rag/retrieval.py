"""Dense retrieval, reranking, and evidence selection (RAG-03 / RAG-06).

Implements the Milestone 2 Section 3.5 ``retrieve_similar_cases`` pipeline:
1. Lowercased query truncated to 1,024 tokens (700 head + 324 tail) with the
   query-only instruction prefix when using ``Embedder``.
2. Dense top-k lookup in ChromaDB (initial 30, dev-selected 20 in
   ``configs/default.yaml``) + case-store resolution.
3. Qwen3-Reranker-0.6B scoring -> keep top-k (initial 15, dev-selected 10 in
   ``configs/default.yaml``).
4. Relevance-weighted four-verdict neighbor distribution (NTA/YTA/ESH/NAH),
   ``disputed_share``, and normalized 4-class Shannon entropy
   (``retrieval_disagreement``).
5. Verdict-balanced evidence selection (up to 5 cases, up to 3 comments/case
   with one comment per distinct verdict, <=60 words each, ``post_id#rank``).
6. ``retrieval_confidence`` computed strictly as the mean reranker score of the
   top-5 reranked neighbors (not the displayed verdict-balanced subset).
7. At most one deterministic retry from structured ``relationship`` /
   ``trigger`` / ``actions`` fields when empty or best score < threshold.

Offline index ingestion lives in ``rag/index.py`` and is strictly separate from
runtime retrieval.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path
from typing import Any, Literal, Protocol, Self

import yaml

from asshole_ai_detector.rag.embeddings import (
    DEFAULT_CONFIG_PATH,
    Embedder,
    cap_tokens,
)
from asshole_ai_detector.rag.reranker import RerankedHit, ScorePairs, rerank
from asshole_ai_detector.schemas.case import (
    VERDICTS,
    AITACase,
    AITAComment,
    VerdictDistribution,
)
from asshole_ai_detector.schemas.tools import (
    RetrievalParameters,
    RetrievedCaseEvidence,
    RetrieveSimilarCasesInput,
    RetrieveSimilarCasesOutput,
)

EMBEDDING_DIMENSIONS = 1024
DEFAULT_TOP_K = 20
DEFAULT_RERANK_TOP_K = 10
DEFAULT_EVIDENCE_CASES = 5
DEFAULT_COMMENTS_PER_CASE = 3
DEFAULT_COMMENT_WORD_LIMIT = 60
DEFAULT_RERANK_RETRY_THRESHOLD = 0.5
CONFIDENCE_TOP_N = 5
COSINE_DISTANCE_TOLERANCE = 1e-5


class VectorIndex(Protocol):
    """Minimal interface supported by a ChromaDB collection."""

    def count(self) -> int: ...

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str],
    ) -> dict[str, Any]: ...


class MissingCaseError(LookupError):
    """An indexed post ID has no corresponding stored case."""


@dataclass(frozen=True)
class DenseHit:
    """One result from dense vector retrieval."""

    post_id: str
    cosine_distance: float
    case: AITACase


@dataclass(frozen=True)
class RetrievalConfig:
    """Runtime retrieval defaults from ``rag`` in configs/default.yaml."""

    dense_top_k: int = DEFAULT_TOP_K
    rerank_top_k: int = DEFAULT_RERANK_TOP_K
    evidence_cases: int = DEFAULT_EVIDENCE_CASES
    comments_per_case: int = DEFAULT_COMMENTS_PER_CASE
    comment_word_limit: int = DEFAULT_COMMENT_WORD_LIMIT
    rerank_retry_threshold: float = DEFAULT_RERANK_RETRY_THRESHOLD

    def __post_init__(self) -> None:
        for name, value in (
            ("dense_top_k", self.dense_top_k),
            ("rerank_top_k", self.rerank_top_k),
            ("evidence_cases", self.evidence_cases),
            ("comments_per_case", self.comments_per_case),
            ("comment_word_limit", self.comment_word_limit),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not (self.dense_top_k >= self.rerank_top_k >= self.evidence_cases):
            raise ValueError(
                "Expected dense_top_k >= rerank_top_k >= evidence_cases"
            )
        if self.comments_per_case > 3:
            raise ValueError("comments_per_case cannot exceed 3 (schema contract)")
        if self.comment_word_limit > 60:
            raise ValueError("comment_word_limit cannot exceed 60 (schema contract)")
        if (
            isinstance(self.rerank_retry_threshold, bool)
            or not isfinite(self.rerank_retry_threshold)
            or not 0.0 <= self.rerank_retry_threshold <= 1.0
        ):
            raise ValueError("rerank_retry_threshold must be in [0, 1]")

    @classmethod
    def from_mapping(cls, rag: Mapping[str, Any]) -> Self:
        """Build from the ``rag`` section, ignoring unrelated keys."""
        defaults = cls()
        return cls(
            dense_top_k=int(rag.get("dense_top_k", defaults.dense_top_k)),
            rerank_top_k=int(rag.get("rerank_top_k", defaults.rerank_top_k)),
            evidence_cases=int(rag.get("evidence_cases", defaults.evidence_cases)),
            comments_per_case=int(
                rag.get("comments_per_case", defaults.comments_per_case)
            ),
            comment_word_limit=int(
                rag.get("comment_word_limit", defaults.comment_word_limit)
            ),
            rerank_retry_threshold=float(
                rag.get("rerank_retry_threshold", defaults.rerank_retry_threshold)
            ),
        )

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> Self:
        with Path(path).open(encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        return cls.from_mapping(config.get("rag", {}))

    def to_parameters(self) -> RetrievalParameters:
        return RetrievalParameters(
            dense_top_k=self.dense_top_k,
            rerank_top_k=self.rerank_top_k,
            evidence_top_k=self.evidence_cases,
            reranker_threshold=self.rerank_retry_threshold,
        )


def retrieve_dense(
    query: str,
    *,
    embed_query: Callable[[str], Sequence[float]],
    index: VectorIndex,
    get_case: Callable[[str], AITACase | None],
    top_k: int = DEFAULT_TOP_K,
) -> list[DenseHit]:
    """Retrieve AITA cases using an existing cosine ChromaDB index.

    The ``embed_query`` function must use the RAG-01 query format, model
    revision, and tokenization settings used for indexing.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    available = index.count()

    if available == 0:
        return []

    # RAG-01 handles the instruction prefix and token truncation.
    normalized_query = query.strip().lower()
    embedding = [float(value) for value in embed_query(normalized_query)]

    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError("Query embedding must have 1024 dimensions")

    if not all(isfinite(value) for value in embedding):
        raise ValueError("Query embedding contains invalid numbers")

    norm = sqrt(sum(value * value for value in embedding))

    if abs(norm - 1.0) > 0.001:
        raise ValueError("Query embedding must be L2-normalized")

    response = index.query(
        query_embeddings=[embedding],
        n_results=min(top_k, available),
        include=["distances"],
    )

    ids_batches = response.get("ids") or []
    distance_batches = response.get("distances") or []

    if not ids_batches:
        return []

    if not distance_batches:
        raise ValueError("Vector index returned no distances")

    ids = ids_batches[0]
    distances = distance_batches[0]

    if len(ids) != len(distances):
        raise ValueError("Index returned mismatched IDs and distances")

    if len(ids) != len(set(ids)):
        raise ValueError("Index returned duplicate post IDs")

    hits = []

    for post_id, raw_distance in zip(ids, distances, strict=True):
        distance = float(raw_distance)

        if not isfinite(distance) or distance < -COSINE_DISTANCE_TOLERANCE:
            raise ValueError("Invalid cosine distance from index")

        # ChromaDB may return tiny negative values due to float rounding.
        distance = max(distance, 0.0)

        case = get_case(post_id)

        if case is None:
            raise MissingCaseError(f"Missing stored case for post_id: {post_id}")

        if case.post_id != post_id:
            raise ValueError(
                f"Stored case ID does not match index ID: {post_id}"
            )

        hits.append(
            DenseHit(
                post_id=post_id,
                cosine_distance=distance,
                case=case,
            )
        )

    return sorted(
        hits,
        key=lambda hit: (hit.cosine_distance, hit.post_id),
    )


# RAG-06: statistics, evidence selection, confidence, and deterministic retry ---


def truncate_comment_words(
    text: str, word_limit: int = DEFAULT_COMMENT_WORD_LIMIT
) -> str:
    """Truncate a comment to at most ``word_limit`` whitespace-separated words."""
    if type(word_limit) is not int or word_limit < 1:
        raise ValueError("word_limit must be a positive integer")
    words = text.split()
    if not words:
        raise ValueError("Comment text cannot be empty")
    if len(words) <= word_limit:
        return text.strip()
    return " ".join(words[:word_limit])


def select_case_comments(
    case: AITACase,
    *,
    max_comments: int = DEFAULT_COMMENTS_PER_CASE,
    word_limit: int = DEFAULT_COMMENT_WORD_LIMIT,
) -> list[AITAComment]:
    """Select up to 3 comments: highest-ranked per distinct verdict, <=60 words.

    Preserves canonical ``comment_id == f"{post_id}#{rank}"``.
    """
    if type(max_comments) is not int or not 1 <= max_comments <= 3:
        raise ValueError("max_comments must be an integer between 1 and 3")
    if type(word_limit) is not int or not 1 <= word_limit <= 60:
        raise ValueError("word_limit must be an integer between 1 and 60")

    selected: list[AITAComment] = []
    seen_verdicts: set[str] = set()
    for comment in sorted(case.valid_comments, key=lambda item: item.rank):
        if comment.verdict in seen_verdicts:
            continue
        seen_verdicts.add(comment.verdict)
        selected.append(
            AITAComment(
                comment_id=f"{case.post_id}#{comment.rank}",
                rank=comment.rank,
                verdict=comment.verdict,
                text=truncate_comment_words(comment.text, word_limit=word_limit),
            )
        )
        if len(selected) == max_comments:
            break
    return selected


def compute_neighbor_statistics(
    reranked: Sequence[RerankedHit],
) -> tuple[VerdictDistribution | None, float | None, float | None]:
    """Compute relevance-weighted 4-verdict distribution, disagreement, and disputed_share.

    Covers NTA, YTA, ESH, and NAH only (INFO is handled by the classifier).
    Returns ``(None, None, None)`` when ``reranked`` is empty. When all reranker
    scores are zero, ``disputed_share`` is still computed while the weighted
    distribution and normalized entropy are ``None``.
    """
    if not reranked:
        return None, None, None

    disputed_count = sum(
        1
        for hit in reranked
        if hit.case.derived_fields.consensus_label == "DISPUTED"
    )
    disputed_share = disputed_count / len(reranked)

    total_weight = sum(hit.rerank_score for hit in reranked)
    if total_weight <= 0.0:
        return None, None, disputed_share

    weighted = {
        verdict: sum(
            hit.rerank_score * hit.case.derived_fields.verdict_distribution[verdict]
            for hit in reranked
        )
        / total_weight
        for verdict in VERDICTS
    }
    norm = sum(weighted.values())
    distribution: VerdictDistribution = {
        verdict: min(1.0, max(0.0, weighted[verdict] / norm))
        for verdict in VERDICTS
    }

    raw_entropy = -sum(
        prob * math.log(prob) for prob in distribution.values() if prob > 0.0
    )
    normalized_entropy = min(1.0, max(0.0, raw_entropy / math.log(len(VERDICTS))))
    return distribution, normalized_entropy, disputed_share


def compute_retrieval_confidence(
    reranked: Sequence[RerankedHit],
    *,
    top_n: int = CONFIDENCE_TOP_N,
) -> tuple[float, float]:
    """Compute ``(retrieval_confidence, best_reranker_score)`` from reranked hits.

    ``retrieval_confidence`` is strictly the mean reranker score of the top-5
    reranked neighbors (or fewer if fewer than 5 neighbors were returned), NOT
    the verdict-balanced displayed evidence subset.
    """
    if type(top_n) is not int or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    if not reranked:
        return 0.0, 0.0

    ordered = sorted(reranked, key=lambda hit: (-hit.rerank_score, hit.dense_rank))
    best_score = float(ordered[0].rerank_score)
    top_slice = ordered[:top_n]
    mean_score = sum(hit.rerank_score for hit in top_slice) / len(top_slice)
    # Guard float rounding so confidence never exceeds best_score.
    return min(best_score, max(0.0, float(mean_score))), best_score


def select_balanced_evidence(
    reranked: Sequence[RerankedHit],
    *,
    evidence_top_k: int = DEFAULT_EVIDENCE_CASES,
    comments_per_case: int = DEFAULT_COMMENTS_PER_CASE,
    comment_word_limit: int = DEFAULT_COMMENT_WORD_LIMIT,
) -> list[RetrievedCaseEvidence]:
    """Select up to ``evidence_top_k`` verdict-balanced cases from reranked hits.

    Pass 1: take the highest-scoring post for each distinct ``top_verdict``
    present in ``reranked`` (up to 4 moral verdicts, capped at ``evidence_top_k``).
    Pass 2: fill remaining slots up to ``evidence_top_k`` with the highest-scoring
    unused posts. The selected cases are returned in descending reranker-score
    order (ties broken by ``dense_rank``).
    """
    if type(evidence_top_k) is not int or evidence_top_k < 1:
        raise ValueError("evidence_top_k must be a positive integer")
    if not reranked:
        return []

    ordered = sorted(reranked, key=lambda hit: (-hit.rerank_score, hit.dense_rank))
    selected: list[RerankedHit] = []
    seen_verdicts: set[str] = set()
    selected_ids: set[str] = set()

    for hit in ordered:
        verdict = hit.case.derived_fields.top_verdict
        if verdict in seen_verdicts:
            continue
        seen_verdicts.add(verdict)
        selected.append(hit)
        selected_ids.add(hit.post_id)
        if len(selected) == evidence_top_k:
            break

    if len(selected) < evidence_top_k:
        for hit in ordered:
            if hit.post_id in selected_ids:
                continue
            selected.append(hit)
            selected_ids.add(hit.post_id)
            if len(selected) == evidence_top_k:
                break

    selected.sort(key=lambda hit: (-hit.rerank_score, hit.dense_rank))

    return [
        RetrievedCaseEvidence(
            post_id=hit.case.post_id,
            title=hit.case.title,
            text=hit.case.text,
            url=hit.case.url,
            date=hit.case.date,
            derived_fields=hit.case.derived_fields,
            reranker_score=hit.rerank_score,
            selected_comments=select_case_comments(
                hit.case,
                max_comments=comments_per_case,
                word_limit=comment_word_limit,
            ),
        )
        for hit in selected
    ]


def build_retry_query(
    relationship: str | None,
    trigger: str | None,
    actions: Sequence[str],
) -> str | None:
    """Deterministically build a structured retry query without an LLM call.

    Uses only the supplied ``relationship``, ``trigger``, and ``actions`` fields
    from ``neutralize_narrative``. Returns ``None`` when no structured fields
    are populated.
    """
    parts: list[str] = []
    if relationship is not None and relationship.strip():
        parts.append(f"relationship: {relationship.strip()}")
    if trigger is not None and trigger.strip():
        parts.append(f"trigger: {trigger.strip()}")
    clean_actions = [item.strip() for item in actions if item and item.strip()]
    if clean_actions:
        parts.append(f"actions: {'; '.join(clean_actions)}")
    if not parts:
        return None
    return ". ".join(parts)


def build_retrieval_output(
    reranked: Sequence[RerankedHit],
    *,
    evidence_top_k: int = DEFAULT_EVIDENCE_CASES,
    comments_per_case: int = DEFAULT_COMMENTS_PER_CASE,
    comment_word_limit: int = DEFAULT_COMMENT_WORD_LIMIT,
    retry_performed: bool = False,
) -> RetrieveSimilarCasesOutput:
    """Assemble and contract-validate ``RetrieveSimilarCasesOutput`` from reranked hits."""
    if not reranked:
        return RetrieveSimilarCasesOutput(
            retrieved_cases=[],
            neighbor_verdict_distribution=None,
            retrieval_disagreement=None,
            disputed_share=None,
            retrieval_confidence=0.0,
            best_reranker_score=0.0,
            neighbors_considered=0,
            retry_performed=retry_performed,
        )

    distribution, disagreement, disputed_share = compute_neighbor_statistics(reranked)
    confidence, best_score = compute_retrieval_confidence(reranked)
    evidence = select_balanced_evidence(
        reranked,
        evidence_top_k=evidence_top_k,
        comments_per_case=comments_per_case,
        comment_word_limit=comment_word_limit,
    )

    return RetrieveSimilarCasesOutput(
        retrieved_cases=evidence,
        neighbor_verdict_distribution=distribution,
        retrieval_disagreement=disagreement,
        disputed_share=disputed_share,
        retrieval_confidence=confidence,
        best_reranker_score=best_score,
        neighbors_considered=len(reranked),
        retry_performed=retry_performed,
    )


@dataclass(frozen=True)
class _RetrievalTrace:
    """Internal execution trace distinguishing initial vs. retry selection."""

    output: RetrieveSimilarCasesOutput
    initial_hits: list[RerankedHit]
    retry_hits: list[RerankedHit] | None
    selected_attempt: Literal["initial", "retry"]


def _validate_input(
    request: RetrieveSimilarCasesInput | Mapping[str, Any],
    *,
    default_parameters: RetrievalParameters | None = None,
) -> RetrieveSimilarCasesInput:
    """Validate input while filling unset parameters from configured defaults.

    Handles both raw mappings (omitted or partial ``parameters`` dicts) and
    typed ``RetrieveSimilarCasesInput`` objects (where ``model_fields_set``
    tracks which fields were explicitly provided vs. filled by schema defaults).
    """
    base_params = (
        default_parameters.model_dump() if default_parameters is not None else None
    )

    payload: Any
    if isinstance(request, RetrieveSimilarCasesInput):
        payload = request.model_dump()
        if base_params is not None:
            if "parameters" not in request.model_fields_set:
                payload["parameters"] = dict(base_params)
            elif isinstance(request.parameters, RetrievalParameters):
                overrides = request.parameters.model_dump(exclude_unset=True)
                payload["parameters"] = {**base_params, **overrides}
    elif isinstance(request, Mapping):
        payload = dict(request)
        if base_params is not None:
            if "parameters" not in payload:
                payload["parameters"] = dict(base_params)
            elif isinstance(payload["parameters"], Mapping):
                payload["parameters"] = {**base_params, **payload["parameters"]}
            elif isinstance(payload["parameters"], RetrievalParameters):
                overrides = payload["parameters"].model_dump(exclude_unset=True)
                payload["parameters"] = {**base_params, **overrides}
    else:
        payload = request

    validated = RetrieveSimilarCasesInput.model_validate(payload)
    if not validated.neutralized_scenario.strip():
        raise ValueError("neutralized_scenario cannot be blank")
    return validated


def _execute_retrieval(
    request: RetrieveSimilarCasesInput | Mapping[str, Any],
    *,
    index: VectorIndex,
    get_case: Callable[[str], AITACase | None],
    score_pairs: ScorePairs,
    embedder: Embedder | None = None,
    embed_query: Callable[[str], Sequence[float]] | None = None,
    cap_text: Callable[[str], str] | None = None,
    config: RetrievalConfig | None = None,
    comments_per_case: int | None = None,
    comment_word_limit: int | None = None,
) -> _RetrievalTrace:
    """Execute Section 3.5 retrieval and return both validated output and trace."""
    if embedder is not None and embed_query is not None:
        raise ValueError("Pass either embedder or embed_query, not both")
    if embedder is None and embed_query is None:
        raise ValueError("Either embedder or embed_query must be provided")

    active_config = config if config is not None else RetrievalConfig.from_yaml()
    resolved_comments_per_case = (
        active_config.comments_per_case
        if comments_per_case is None
        else comments_per_case
    )
    resolved_comment_word_limit = (
        active_config.comment_word_limit
        if comment_word_limit is None
        else comment_word_limit
    )

    validated = _validate_input(
        request, default_parameters=active_config.to_parameters()
    )
    params = validated.parameters

    if embedder is not None:
        active_embed_query: Callable[[str], Sequence[float]] = (
            lambda text: embedder.embed_queries([text])[0]
        )
        active_cap_text: Callable[[str], str] | None = (
            cap_text
            if cap_text is not None
            else lambda text: cap_tokens(text, embedder.tokenizer, embedder.config)
        )
    else:
        assert embed_query is not None
        active_embed_query = embed_query
        active_cap_text = cap_text

    def run_once(query_text: str) -> list[RerankedHit]:
        dense_hits = retrieve_dense(
            query_text,
            embed_query=active_embed_query,
            index=index,
            get_case=get_case,
            top_k=params.dense_top_k,
        )
        return rerank(
            query_text,
            dense_hits,
            score_pairs=score_pairs,
            top_k=params.rerank_top_k,
            cap_text=active_cap_text,
        )

    initial_hits = run_once(validated.neutralized_scenario)
    initial_confidence, initial_best = compute_retrieval_confidence(initial_hits)

    chosen_hits = initial_hits
    retry_hits: list[RerankedHit] | None = None
    retry_performed = False
    selected_attempt: Literal["initial", "retry"] = "initial"

    needs_retry = (
        not initial_hits or initial_best < params.reranker_threshold
    ) and index.count() > 0

    if needs_retry:
        retry_query = build_retry_query(
            validated.relationship,
            validated.trigger,
            validated.actions,
        )
        if (
            retry_query is not None
            and retry_query.strip().lower()
            != validated.neutralized_scenario.strip().lower()
        ):
            retry_hits = run_once(retry_query)
            retry_performed = True
            retry_confidence, retry_best = compute_retrieval_confidence(retry_hits)
            if (len(retry_hits) > 0, retry_best, retry_confidence) >= (
                len(initial_hits) > 0,
                initial_best,
                initial_confidence,
            ):
                chosen_hits = retry_hits
                selected_attempt = "retry"

    output = build_retrieval_output(
        chosen_hits,
        evidence_top_k=params.evidence_top_k,
        comments_per_case=resolved_comments_per_case,
        comment_word_limit=resolved_comment_word_limit,
        retry_performed=retry_performed,
    )
    return _RetrievalTrace(
        output=output,
        initial_hits=initial_hits,
        retry_hits=retry_hits,
        selected_attempt=selected_attempt,
    )


def retrieve_similar_cases(
    request: RetrieveSimilarCasesInput | Mapping[str, Any],
    *,
    index: VectorIndex,
    get_case: Callable[[str], AITACase | None],
    score_pairs: ScorePairs,
    embedder: Embedder | None = None,
    embed_query: Callable[[str], Sequence[float]] | None = None,
    cap_text: Callable[[str], str] | None = None,
    config: RetrievalConfig | None = None,
    comments_per_case: int | None = None,
    comment_word_limit: int | None = None,
) -> RetrieveSimilarCasesOutput:
    """Execute the full Section 3.5 ``retrieve_similar_cases`` pipeline.

    Supply either ``embedder`` (recommended: automatically applies the 700+324
    token cap and query-only instruction prefix to queries and the 700+324 cap
    to reranker inputs) or a custom ``embed_query`` callable (with optional
    ``cap_text``) for lightweight tests.

    Omitted or partially specified ``parameters`` inherit defaults from
    ``config`` (or ``RetrievalConfig.from_yaml()`` when ``config`` is ``None``)
    for both mapping inputs and typed ``RetrieveSimilarCasesInput`` requests.

    Retry semantics: if no candidates are returned or ``best_reranker_score <
    parameters.reranker_threshold`` (default 0.5) and structured fields
    (``relationship`` / ``trigger`` / ``actions``) produce a distinct query on a
    non-empty index, retrieval runs at most once more with no generative LLM
    call. ``retry_performed`` is set to ``True``, and the higher-scoring attempt
    (ties broken in favor of the retry) is returned so retrying never degrades
    evidence quality.
    """
    return _execute_retrieval(
        request,
        index=index,
        get_case=get_case,
        score_pairs=score_pairs,
        embedder=embedder,
        embed_query=embed_query,
        cap_text=cap_text,
        config=config,
        comments_per_case=comments_per_case,
        comment_word_limit=comment_word_limit,
    ).output


class RetrievalService:
    """Stateful runtime wrapper for ``retrieve_similar_cases`` (no index mutation)."""

    def __init__(
        self,
        *,
        index: VectorIndex,
        get_case: Callable[[str], AITACase | None],
        score_pairs: ScorePairs,
        embedder: Embedder | None = None,
        embed_query: Callable[[str], Sequence[float]] | None = None,
        cap_text: Callable[[str], str] | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        if embedder is not None and embed_query is not None:
            raise ValueError("Pass either embedder or embed_query, not both")
        if embedder is None and embed_query is None:
            raise ValueError("Either embedder or embed_query must be provided")
        self.index = index
        self.get_case = get_case
        self.score_pairs = score_pairs
        self.embedder = embedder
        self.embed_query = embed_query
        self.cap_text = cap_text
        self.config = config if config is not None else RetrievalConfig.from_yaml()

    def retrieve_similar_cases(
        self, request: RetrieveSimilarCasesInput | Mapping[str, Any]
    ) -> RetrieveSimilarCasesOutput:
        """Validate input, run retrieval + reranking + evidence selection, validate output."""
        return retrieve_similar_cases(
            request,
            index=self.index,
            get_case=self.get_case,
            score_pairs=self.score_pairs,
            embedder=self.embedder,
            embed_query=self.embed_query,
            cap_text=self.cap_text,
            config=self.config,
            comments_per_case=self.config.comments_per_case,
            comment_word_limit=self.config.comment_word_limit,
        )
