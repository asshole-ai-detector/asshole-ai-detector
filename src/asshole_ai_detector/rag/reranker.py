"""Qwen3 reranker scoring of dense-search candidates (RAG-05 / RAG-06, Section 3.5 step 3).

Each (query, post) pair gets a relevance probability in [0, 1] using
``Qwen/Qwen3-Reranker-0.6B`` at its pinned revision and the Milestone 2
Section 3.5 instruction. The post text is the same ``title + "\\n" + text``
that RAG-01 embeds.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import yaml

from asshole_ai_detector.rag.embeddings import DEFAULT_CONFIG_PATH, document_text
from asshole_ai_detector.schemas.case import AITACase

if TYPE_CHECKING:
    from asshole_ai_detector.rag.retrieval import DenseHit

# Scores a batch of (query, document) pairs; one score per pair, in order.
ScorePairs = Callable[[list[tuple[str, str]]], Sequence[float]]


@dataclass(frozen=True)
class RerankerConfig:
    """Reranker settings from ``rag`` in configs/default.yaml."""

    model_name: str = "Qwen/Qwen3-Reranker-0.6B"
    revision: str = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
    instruction: str = (
        "Given a description of an interpersonal conflict, "
        "judge whether the candidate describes a similar conflict"
    )
    # Query and post are each capped at 1,024 tokens (RAG-01); the rest is room
    # for the instruction template, so CrossEncoder never truncates a pair.
    max_length: int = 2304
    batch_size: int = 8

    def __post_init__(self) -> None:
        if not self.model_name.strip() or not self.instruction.strip():
            raise ValueError("Reranker model name and instruction must not be empty")
        # A pinned commit keeps scores reproducible, like the embedding model.
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise ValueError("Reranker revision must be a pinned 40-character commit")
        # type() rejects bools, which are ints in Python.
        if type(self.max_length) is not int or self.max_length < 64:
            raise ValueError("max_length must be an integer >= 64")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

    @classmethod
    def from_mapping(cls, rag: Mapping[str, Any]) -> Self:
        """Build from the ``rag`` section, ignoring unrelated keys."""
        defaults = cls()
        return cls(
            model_name=str(rag.get("reranker_model", defaults.model_name)),
            revision=str(rag.get("reranker_revision", defaults.revision)),
            instruction=str(rag.get("reranker_instruction", defaults.instruction)),
            max_length=int(rag.get("reranker_max_length", defaults.max_length)),
            batch_size=int(rag.get("reranker_batch_size", defaults.batch_size)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> Self:
        with Path(path).open(encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        return cls.from_mapping(config.get("rag", {}))

    def manifest(self) -> dict[str, Any]:
        """Settings recorded with results; batch size does not change scores."""
        return {
            "model_name": self.model_name,
            "revision": self.revision,
            "instruction": self.instruction,
            "max_length": self.max_length,
            "score": "sigmoid(logit_yes - logit_no), relevance probability in [0, 1]",
        }


@dataclass(frozen=True)
class RerankedHit:
    """A dense-search candidate with its reranker score."""

    post_id: str
    rerank_score: float
    dense_rank: int  # 1 = closest post in dense search
    cosine_distance: float
    case: AITACase


def rerank(
    query: str,
    hits: Sequence[DenseHit],
    *,
    score_pairs: ScorePairs,
    top_k: int | None = None,
    cap_text: Callable[[str], str] | None = None,
) -> list[RerankedHit]:
    """Score every candidate and order by reranker score (highest first).

    Ties keep the dense-search order, so the result is deterministic. ``top_k``
    keeps only the first results (Section 3.5 keeps 15); None keeps all.
    ``cap_text`` applies the RAG-01 token cap (first 700 + last 324 tokens) to the
    query and each post, so a long query keeps its ending instead of being cut by
    the reranker's own truncation.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    if not hits:
        return []
    if len({hit.post_id for hit in hits}) != len(hits):
        raise ValueError("Candidates contain duplicate post IDs")

    # Same query normalization as dense retrieval (lowercased, Section 3.5 step 1).
    normalized_query = query.strip().lower()
    cap = cap_text or (lambda text: text)
    capped_query = cap(normalized_query)
    pairs = [(capped_query, cap(document_text(hit.case))) for hit in hits]
    scores = [float(score) for score in score_pairs(pairs)]

    if len(scores) != len(hits):
        raise ValueError(f"Reranker returned {len(scores)} scores for {len(hits)} pairs")
    if not all(math.isfinite(score) and 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("Reranker scores must be finite values in [0, 1]")

    ranked = [
        RerankedHit(
            post_id=hit.post_id,
            rerank_score=score,
            dense_rank=rank,
            cosine_distance=hit.cosine_distance,
            case=hit.case,
        )
        for rank, (hit, score) in enumerate(zip(hits, scores, strict=True), start=1)
    ]
    ranked.sort(key=lambda hit: (-hit.rerank_score, hit.dense_rank))
    return ranked if top_k is None else ranked[:top_k]


# Real model --------------------------------------------------------------------


def load_qwen3_reranker(
    config: RerankerConfig | None = None,
    *,
    device: str | None = None,
) -> ScorePairs:
    """Load Qwen3-Reranker at the pinned revision (needs ``uv sync --group rag``).

    Uses the sentence-transformers CrossEncoder, as in the RAG-04 verifier
    experiment; the sigmoid of its output is the probability of "yes".
    """
    try:
        import torch
        from sentence_transformers import CrossEncoder
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Reranking needs the 'rag' dependency group. Install it with: "
            "uv sync --group rag"
        ) from error

    config = config or RerankerConfig.from_yaml()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # fp16 on GPU (about 1.2 GB, Section 3.8); fp32 on CPU, where fp16 is slow.
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = CrossEncoder(
        config.model_name,
        revision=config.revision,
        prompts={"rag": config.instruction},
        default_prompt_name="rag",
        max_length=config.max_length,
        device=device,
        model_kwargs={"dtype": dtype},
    )
    activation = torch.nn.Sigmoid()

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        scores = model.predict(
            pairs,
            activation_fn=activation,
            batch_size=config.batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]

    return score_pairs
