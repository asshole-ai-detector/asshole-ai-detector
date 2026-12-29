"""Integration tests for RAG-06 retrieval against a real on-disk ChromaDB index."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from test_prepare_data import raw_row

from asshole_ai_detector.data.pipeline import export_prepared, prepare
from asshole_ai_detector.rag.embeddings import Embedder, EmbeddingConfig
from asshole_ai_detector.rag.evaluation import evaluate_retry_workflow
from asshole_ai_detector.rag.index import build_index, open_index
from asshole_ai_detector.rag.retrieval import RetrievalConfig, RetrievalService
from asshole_ai_detector.schemas.case import VERDICTS
from asshole_ai_detector.schemas.tools import (
    RetrievalParameters,
    RetrieveSimilarCasesInput,
    RetrieveSimilarCasesOutput,
)

chromadb = pytest.importorskip("chromadb")

CONFIG = EmbeddingConfig(
    model_name="synthetic/rag06-integration",
    revision="a" * 40,
    batch_size=4,
)


class SimpleTokenizer:
    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._rev: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        for token in text.split():
            if token not in self._vocab:
                idx = len(self._vocab) + 1
                self._vocab[token] = idx
                self._rev[idx] = token
            ids.append(self._vocab[token])
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(self._rev[idx] for idx in token_ids)


class DeterministicBackend:
    """Produces unit vectors keyed on tokens so ChromaDB returns deterministic matches."""

    def encode(self, texts: list[str], batch_size: int) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 1024
            vec[0] = 0.8
            vec[1 + (abs(hash(text[:64])) % 100)] = 0.6
            vectors.append(vec)
        return vectors


def make_embedder(config: EmbeddingConfig) -> Embedder:
    return Embedder(DeterministicBackend(), SimpleTokenizer(), config)


def build_synthetic_prepared(path):
    rows = []
    # 24 posts across all 4 moral verdicts + disputed comments on some posts.
    for i in range(24):
        verdict = VERDICTS[i % 4]
        row = raw_row(f"case{i:02d}", verdict=verdict)
        # Make comment 1 long (>60 words) to verify runtime truncation.
        row["top_comment_1"] = " ".join(f"commentword{w}" for w in range(85))
        rows.append(row)
    prepared = prepare(
        rows[:18],
        rows[18:],
        source_revision="b" * 40,
        split_strategy="combined_stratified",
        seed=42,
        golden_minimums={},
        golden_size=2,
        development_size=2,
    )
    prepared.report["source_dataset"] = "synthetic/rag06-integration"
    export_prepared(prepared, path)
    return prepared


def test_rag06_full_pipeline_on_persisted_chroma_index(tmp_path):
    data_dir = tmp_path / "prepared"
    index_root = tmp_path / "index"
    prepared = build_synthetic_prepared(data_dir)
    generation = build_index(
        data_dir,
        index_root,
        embedding_config=CONFIG,
        load_embedder=make_embedder,
    )
    manifest_before = (generation / "index_manifest.json").read_bytes()

    embedder = make_embedder(CONFIG)

    with open_index(data_dir, index_root, embedding_config=CONFIG) as opened:
        count_before = opened.collection.count()
        assert count_before == len(prepared.splits.retrieval)

        # Assign distinct reranker scores so top-5 reranked are all NTA while
        # lower-scoring YTA/ESH/NAH posts are pulled in by verdict-balanced selection.
        nta_ids = sorted(
            case.post_id
            for case in prepared.splits.retrieval
            if case.derived_fields.top_verdict == "NTA"
        )
        assert len(nta_ids) >= 5

        def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
            scores: list[float] = []
            for query, doc in pairs:
                # Extract case id from title created by raw_row ("title for caseXX").
                pid = next(
                    c.post_id for c in prepared.splits.retrieval if c.post_id in doc
                )
                if "relationship:" in query:
                    scores.append(0.88 if pid in nta_ids[:5] else 0.55)
                elif "low_score_trigger" in query:
                    scores.append(0.22)
                elif pid in nta_ids[:5]:
                    scores.append(0.95 - 0.01 * nta_ids.index(pid))
                else:
                    scores.append(0.45)
            return scores

        service = RetrievalService(
            index=opened.collection,
            get_case=opened.get_case,
            score_pairs=score_pairs,
            embedder=embedder,
            config=RetrievalConfig(
                dense_top_k=20,
                rerank_top_k=15,
                evidence_cases=5,
                comments_per_case=3,
                comment_word_limit=60,
                rerank_retry_threshold=0.5,
            ),
        )

        # 1. Normal high-confidence query (typed request inherits service config 20/15/5)
        result = service.retrieve_similar_cases(
            RetrieveSimilarCasesInput(
                neutralized_scenario="My roommate refused to pay utilities.",
            )
        )
        assert isinstance(result, RetrieveSimilarCasesOutput)
        assert result.neighbors_considered == 15
        assert len(result.retrieved_cases) == 5
        assert result.retry_performed is False
        # Partial typed override also keeps service config 20/15/5.
        result_partial = service.retrieve_similar_cases(
            RetrieveSimilarCasesInput(
                neutralized_scenario="My roommate refused to pay utilities.",
                parameters=RetrievalParameters(reranker_threshold=0.45),
            )
        )
        assert result_partial.neighbors_considered == 15
        assert len(result_partial.retrieved_cases) == 5
        # Verify confidence is mean of top-5 reranked (0.95..0.91 = 0.93),
        # strictly higher than the verdict-balanced displayed subset mean.
        assert result.retrieval_confidence == pytest.approx(0.93)
        displayed_mean = sum(c.reranker_score for c in result.retrieved_cases) / 5
        assert result.retrieval_confidence > displayed_mean
        # Verify comment caps, <=60 words, and post_id#rank IDs.
        for ev in result.retrieved_cases:
            assert 1 <= len(ev.selected_comments) <= 3
            assert all(len(c.text.split()) <= 60 for c in ev.selected_comments)
            assert all(c.comment_id == f"{ev.post_id}#{c.rank}" for c in ev.selected_comments)
        # Verify zero Golden / dev leakage.
        excluded = (
            prepared.splits.manifest.held_out_ids
            | prepared.splits.manifest.development_ids
        )
        assert all(ev.post_id not in excluded for ev in result.retrieved_cases)

        # 2. Low-score query triggers deterministic single retry and succeeds
        retried = service.retrieve_similar_cases(
            {
                "neutralized_scenario": "low_score_trigger vague story",
                "relationship": "roommates",
                "trigger": "unpaid utilities",
                "actions": ["sent reminder", "split bill"],
            }
        )
        assert retried.retry_performed is True
        assert retried.best_reranker_score == pytest.approx(0.88)

        # 3. Validate candidate retry thresholds end-to-end against full retry workflow.
        retry_validation = evaluate_retry_workflow(
            [
                {
                    "neutralized_scenario": "low_score_trigger vague story",
                    "relationship": "roommates",
                    "trigger": "unpaid utilities",
                    "actions": ["sent reminder", "split bill"],
                    "parameters": {
                        "dense_top_k": 20,
                        "rerank_top_k": 15,
                        "evidence_top_k": 5,
                    },
                },
                {
                    "neutralized_scenario": "My roommate refused to pay utilities.",
                    "relationship": "roommates",
                    "trigger": "unpaid utilities",
                    "actions": ["asked politely"],
                    "parameters": {
                        "dense_top_k": 20,
                        "rerank_top_k": 15,
                        "evidence_top_k": 5,
                    },
                },
            ],
            [0.20, 0.50],
            index=opened.collection,
            get_case=opened.get_case,
            score_pairs=score_pairs,
            embedder=embedder,
            query_ids=["q_weak", "q_strong"],
        )
        t020, t050 = retry_validation["thresholds"]
        assert t020["retry_triggered_count"] == 0
        assert t050["retry_triggered_count"] == 1
        assert t050["retry_improved_count"] == 1
        assert t050["degraded_count"] == 0
        assert t050["mean_best_score_delta_triggered"] == pytest.approx(0.66)

        # 4. Runtime retrieval never mutates the persisted ChromaDB index or manifest.
        assert opened.collection.count() == count_before

    assert (generation / "index_manifest.json").read_bytes() == manifest_before
