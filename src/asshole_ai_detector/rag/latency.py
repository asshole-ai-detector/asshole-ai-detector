"""Helpers for the RAG-05 retrieval and reranking latency check (Section 3.8).

The measured path is: query embedding (RAG-01) -> dense search in the RAG-02
Chroma index plus case-store lookup (RAG-03) -> reranker scoring of every
dense candidate. Each stage is timed separately; nothing here tunes thresholds.
"""

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from random import Random
from typing import Any

from asshole_ai_detector.rag.reranker import RerankedHit, ScorePairs, rerank
from asshole_ai_detector.rag.retrieval import (
    EMBEDDING_DIMENSIONS,
    DenseHit,
    VectorIndex,
    retrieve_dense,
)
from asshole_ai_detector.schemas.case import AITACase

STAGES = ("query_embedding", "dense_search", "rerank", "total")


@dataclass(frozen=True)
class TimedRetrieval:
    """Results and per-stage timings (seconds) for one query."""

    dense: list[DenseHit]
    reranked: list[RerankedHit]
    timings: dict[str, float]


def time_retrieval(
    query: str,
    *,
    embed_query: Callable[[str], Sequence[float]],
    index: VectorIndex,
    get_case: Callable[[str], AITACase | None],
    score_pairs: ScorePairs,
    top_k: int,
    cap_text: Callable[[str], str] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> TimedRetrieval:
    """Run dense retrieval and reranking once, timing each stage.

    ``dense_search`` is the retrieval time without the embedding call: the Chroma
    query, checks and case-store lookups. All candidates are reranked.
    """
    embedding_seconds = 0.0

    def timed_embed(text: str) -> Sequence[float]:
        nonlocal embedding_seconds
        start = clock()
        vector = embed_query(text)
        embedding_seconds += clock() - start
        return vector

    start = clock()
    dense = retrieve_dense(
        query,
        embed_query=timed_embed,
        index=index,
        get_case=get_case,
        top_k=top_k,
    )
    dense_done = clock()
    reranked = rerank(query, dense, score_pairs=score_pairs, cap_text=cap_text)
    end = clock()

    return TimedRetrieval(
        dense=dense,
        reranked=reranked,
        timings={
            "query_embedding": embedding_seconds,
            "dense_search": (dense_done - start) - embedding_seconds,
            "rerank": end - dense_done,
            "total": end - start,
        },
    )


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile with linear interpolation (same as NumPy's default)."""
    if not values:
        raise ValueError("No values")
    if not 0 <= q <= 100:
        raise ValueError("q must be in [0, 100]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_timings(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Median, p95, min and max per stage over successful queries only.

    Failed queries have no timings; they are counted separately in the report.
    """
    successful = [row["timings"] for row in rows if row.get("status") == "ok"]
    summary: dict[str, dict[str, Any]] = {}
    for stage in STAGES:
        values = [float(timings[stage]) for timings in successful]
        summary[stage] = {
            "count": len(values),
            "median_s": percentile(values, 50) if values else None,
            "p95_s": percentile(values, 95) if values else None,
            "min_s": min(values) if values else None,
            "max_s": max(values) if values else None,
        }
    return summary


def sample_query_ids(post_ids: Sequence[str], size: int, seed: int) -> list[str]:
    """Seeded sample of development post IDs, independent of input order."""
    if type(size) is not int or size < 1:
        raise ValueError("Sample size must be a positive integer")
    unique = sorted(set(post_ids))
    if size > len(unique):
        raise ValueError(f"Requested {size} queries but only {len(unique)} are available")
    return Random(seed).sample(unique, size)


def index_settings(
    manifest: Mapping[str, Any],
    *,
    collection_metric: str,
    embedding_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Check that the index matches the query embedder and return its settings.

    The query embedder must use the same model, revision, dimensions and
    query/document format as the index; the collection must use cosine distance.
    """
    inputs = manifest["inputs"]
    indexed_embedding = inputs["embedding"]
    if dict(indexed_embedding) != dict(embedding_manifest):
        raise ValueError("Query embedder settings differ from the index embedding manifest")
    if collection_metric != "cosine" or inputs.get("distance") != "cosine":
        raise ValueError("The index must use cosine distance")
    if indexed_embedding.get("dimensions") != EMBEDDING_DIMENSIONS:
        raise ValueError(f"The index must use {EMBEDDING_DIMENSIONS} dimensions")
    return {
        "build_id": manifest["build_id"],
        "indexed_cases": manifest["indexed_cases"],
        "per_top_verdict": manifest["per_top_verdict"],
        "built_at": manifest.get("built_at"),
        "collection_metric": collection_metric,
        "embedding_model": indexed_embedding["model_name"],
        "embedding_revision": indexed_embedding["revision"],
        "embedding_dimensions": indexed_embedding["dimensions"],
        "source_dataset": inputs["source_dataset"],
        "source_revision": inputs["source_revision"],
        "split_manifest_id": inputs["split_manifest_id"],
        "split_strategy": inputs["split_strategy"],
        "index_purpose": inputs["purpose"],
        "semantic_selection_audit_id": inputs.get("semantic_selection_audit_id"),
    }


def index_readiness(semantic_scan: str, settings: Mapping[str, Any]) -> dict[str, Any]:
    """State whether the RAG-04 semantic scan backs this index.

    Following the finalized RAG-04 decision (cosine-only deduplication at 0.95,
    PR #63), an index is evaluation-safe only when its export completed the
    semantic scan and it was built and opened with the guarded semantic audit.
    Any other index is a preliminary development index.
    """
    audit_id = settings.get("semantic_selection_audit_id")
    safe = (
        semantic_scan == "completed"
        and settings.get("index_purpose") == "evaluation_guarded"
        and bool(audit_id)
    )
    if safe:
        note = f"Leakage-guarded index (semantic scan completed, audit {audit_id})."
    else:
        note = (
            f"RAG-04 semantic near-duplicate scan: {semantic_scan}; index purpose: "
            f"{settings.get('index_purpose')}. Preliminary development index only; "
            "not evaluation-safe."
        )
    return {
        "rag04_semantic_scan": semantic_scan,
        "index_purpose": settings.get("index_purpose"),
        "semantic_selection_audit_id": audit_id,
        "evaluation_safe": safe,
        "note": note,
    }
