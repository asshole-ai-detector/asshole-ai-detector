"""Unit tests for RAG-05 reranking and latency helpers; no model or GPU."""

import math
from itertools import count

import pytest

from asshole_ai_detector.rag.latency import (
    index_readiness,
    index_settings,
    percentile,
    sample_query_ids,
    summarize_timings,
    time_retrieval,
)
from asshole_ai_detector.rag.reranker import RerankerConfig, rerank
from asshole_ai_detector.rag.retrieval import DenseHit
from asshole_ai_detector.schemas.case import AITACase, AITAComment, DerivedFields


def make_case(post_id: str) -> AITACase:
    comments = [
        AITAComment(
            comment_id=f"{post_id}#{rank}",
            rank=rank,
            verdict="NTA",
            text=f"Test comment {rank}",
        )
        for rank in range(1, 6)
    ]
    return AITACase(
        post_id=post_id,
        title=f"Title {post_id}",
        text=" ".join(["example"] * 55),
        url=f"https://example.com/{post_id}",
        valid_comments=comments,
        derived_fields=DerivedFields.from_comments(comments),
    )


def dense_hits(*post_ids: str) -> list[DenseHit]:
    return [
        DenseHit(post_id=post_id, cosine_distance=0.1 * rank, case=make_case(post_id))
        for rank, post_id in enumerate(post_ids, start=1)
    ]


def fixed_scores(*scores: float):
    def score_pairs(pairs):
        return list(scores)

    return score_pairs


# Reranking ----------------------------------------------------------------------


def test_rerank_orders_by_score_and_keeps_dense_rank():
    hits = dense_hits("a", "b", "c")
    ranked = rerank("Query", hits, score_pairs=fixed_scores(0.2, 0.9, 0.5))

    assert [hit.post_id for hit in ranked] == ["b", "c", "a"]
    assert [hit.dense_rank for hit in ranked] == [2, 3, 1]
    assert ranked[0].cosine_distance == pytest.approx(0.2)


def test_rerank_ties_keep_dense_order():
    ranked = rerank("q", dense_hits("a", "b", "c"), score_pairs=fixed_scores(0.5, 0.5, 0.7))

    assert [hit.post_id for hit in ranked] == ["c", "a", "b"]


def test_rerank_builds_lowercased_query_and_title_text_pairs():
    seen = []

    def score_pairs(pairs):
        seen.extend(pairs)
        return [0.5] * len(pairs)

    rerank("  My Roommate  ", dense_hits("a"), score_pairs=score_pairs)

    assert seen == [("my roommate", "Title a\n" + " ".join(["example"] * 55))]


def test_rerank_top_k_and_empty_candidates():
    ranked = rerank("q", dense_hits("a", "b", "c"), score_pairs=fixed_scores(0.1, 0.2, 0.3), top_k=2)
    assert [hit.post_id for hit in ranked] == ["c", "b"]

    def must_not_run(pairs):
        raise AssertionError("scorer called without candidates")

    assert rerank("q", [], score_pairs=must_not_run) == []


@pytest.mark.parametrize(
    "scores",
    [(0.5,), (0.5, 0.5, 0.5), (0.5, math.nan), (0.5, 1.5), (-0.1, 0.5)],
)
def test_rerank_rejects_bad_scores(scores):
    with pytest.raises(ValueError):
        rerank("q", dense_hits("a", "b"), score_pairs=fixed_scores(*scores))


@pytest.mark.parametrize("top_k", [0, -1, 2.0, True])
def test_rerank_rejects_bad_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        rerank("q", dense_hits("a"), score_pairs=fixed_scores(0.5), top_k=top_k)


def test_rerank_rejects_empty_query_and_duplicate_ids():
    with pytest.raises(ValueError, match="empty"):
        rerank("  ", dense_hits("a"), score_pairs=fixed_scores(0.5))
    with pytest.raises(ValueError, match="duplicate"):
        rerank("q", dense_hits("a") + dense_hits("a"), score_pairs=fixed_scores(0.5, 0.5))


def test_reranker_config_reads_rag_section_and_validates():
    config = RerankerConfig.from_mapping({"reranker_batch_size": 4, "unrelated": 1})

    assert config.batch_size == 4
    assert config.instruction.startswith("Given a description of an interpersonal conflict")
    assert config.manifest()["revision"] == config.revision
    assert RerankerConfig.from_yaml().revision == config.revision

    with pytest.raises(ValueError, match="pinned"):
        RerankerConfig(revision="main")
    with pytest.raises(ValueError, match="empty"):
        RerankerConfig(instruction=" ")


# Timing -------------------------------------------------------------------------


class FakeIndex:
    def __init__(self, ids, distances):
        self.ids, self.distances = ids, distances

    def count(self):
        return len(self.ids)

    def query(self, *, query_embeddings, n_results, include):
        return {"ids": [self.ids[:n_results]], "distances": [self.distances[:n_results]]}


def test_time_retrieval_separates_stages():
    # Each clock call advances one second, so every stage has a known length.
    ticks = count()
    clock = lambda: float(next(ticks))
    cases = {post_id: make_case(post_id) for post_id in ("a", "b")}

    result = time_retrieval(
        "query",
        embed_query=lambda text: [1.0] + [0.0] * 1023,
        index=FakeIndex(["a", "b"], [0.1, 0.3]),
        get_case=cases.get,
        score_pairs=fixed_scores(0.2, 0.8),
        top_k=30,
        clock=clock,
    )

    # Clock calls: start=0, embed 1->2, dense done=3, end=4.
    assert result.timings == {
        "query_embedding": 1.0,
        "dense_search": 2.0,
        "rerank": 1.0,
        "total": 4.0,
    }
    assert [hit.post_id for hit in result.dense] == ["a", "b"]
    assert [hit.post_id for hit in result.reranked] == ["b", "a"]


def test_percentile_matches_linear_interpolation():
    values = [float(value) for value in range(1, 21)]

    assert percentile(values, 50) == pytest.approx(10.5)
    assert percentile(values, 95) == pytest.approx(19.05)
    assert percentile([3.0], 95) == 3.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summary_ignores_failed_queries():
    rows = [
        {"status": "ok", "timings": {"query_embedding": 1, "dense_search": 2, "rerank": 3, "total": 6}},
        {"status": "ok", "timings": {"query_embedding": 3, "dense_search": 2, "rerank": 5, "total": 10}},
        {"status": "failed", "error_type": "ValueError"},
    ]

    summary = summarize_timings(rows)

    assert summary["total"]["count"] == 2
    assert summary["total"]["median_s"] == pytest.approx(8.0)
    assert summary["rerank"]["max_s"] == 5.0
    assert summarize_timings([])["total"] == {
        "count": 0, "median_s": None, "p95_s": None, "min_s": None, "max_s": None,
    }


def test_query_sample_is_seeded_and_order_independent():
    ids = [f"p{number}" for number in range(10)]

    first = sample_query_ids(ids, 4, seed=42)
    assert first == sample_query_ids(list(reversed(ids)), 4, seed=42)
    assert len(set(first)) == 4
    with pytest.raises(ValueError, match="only 10"):
        sample_query_ids(ids, 11, seed=42)
    with pytest.raises(ValueError):
        sample_query_ids(ids, 0, seed=42)


# Index checks -------------------------------------------------------------------


def make_manifest(**embedding_changes):
    embedding = {"model_name": "Qwen/Qwen3-Embedding-0.6B", "revision": "r" * 40, "dimensions": 1024}
    embedding.update(embedding_changes)
    return {
        "build_id": "build",
        "indexed_cases": 20,
        "per_top_verdict": {"NTA": 5, "YTA": 5, "ESH": 5, "NAH": 5},
        "inputs": {
            "embedding": embedding,
            "distance": "cosine",
            "source_dataset": "dataset",
            "source_revision": "s" * 40,
            "split_manifest_id": "split",
            "split_strategy": "combined_stratified",
            "purpose": "preliminary_development",
        },
    }


def test_index_settings_records_verified_values():
    manifest = make_manifest()
    settings = index_settings(
        manifest,
        collection_metric="cosine",
        embedding_manifest=manifest["inputs"]["embedding"],
    )

    assert settings["build_id"] == "build"
    assert settings["embedding_dimensions"] == 1024
    assert settings["split_manifest_id"] == "split"
    assert settings["semantic_selection_audit_id"] is None


def test_index_settings_rejects_mismatches():
    manifest = make_manifest()
    other_revision = {**manifest["inputs"]["embedding"], "revision": "x" * 40}
    with pytest.raises(ValueError, match="differ"):
        index_settings(manifest, collection_metric="cosine", embedding_manifest=other_revision)
    with pytest.raises(ValueError, match="cosine"):
        index_settings(
            manifest, collection_metric="l2", embedding_manifest=manifest["inputs"]["embedding"]
        )
    small = make_manifest(dimensions=512)
    with pytest.raises(ValueError, match="1024"):
        index_settings(
            small, collection_metric="cosine", embedding_manifest=small["inputs"]["embedding"]
        )


def test_preliminary_index_is_not_evaluation_safe():
    preliminary = index_readiness("not_run", {"index_purpose": "preliminary_development"})

    assert preliminary["evaluation_safe"] is False
    assert "not_run" in preliminary["note"]


# Review follow-ups ------------------------------------------------------------------


def test_rerank_top_k_larger_than_candidates_and_infinite_scores():
    ranked = rerank("q", dense_hits("a", "b"), score_pairs=fixed_scores(0.1, 0.9), top_k=10)
    assert [hit.post_id for hit in ranked] == ["b", "a"]

    for bad in (math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            rerank("q", dense_hits("a", "b"), score_pairs=fixed_scores(0.5, bad))


def test_rerank_caps_query_and_posts():
    seen = []

    def score_pairs(pairs):
        seen.extend(pairs)
        return [0.5] * len(pairs)

    rerank("Long Query", dense_hits("a"), score_pairs=score_pairs, cap_text=lambda text: text[:4])

    assert seen == [("long", "Titl")]


@pytest.mark.parametrize(
    "changes",
    [{"max_length": 63}, {"batch_size": 0}, {"max_length": True}, {"batch_size": True}],
)
def test_reranker_config_rejects_bad_sizes(changes):
    with pytest.raises(ValueError):
        RerankerConfig(**changes)


def install_fake_model(monkeypatch, *, cuda):
    """Fake torch and sentence_transformers; records how CrossEncoder was built."""
    import sys
    from types import ModuleType, SimpleNamespace

    created = {}

    class FakeCrossEncoder:
        def __init__(self, name, **kwargs):
            created.update(name=name, **kwargs)

        def predict(self, pairs, **kwargs):
            created["predict"] = kwargs
            return [0.25] * len(pairs)

    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: cuda)
    torch.float16, torch.float32 = "float16", "float32"
    torch.nn = SimpleNamespace(Sigmoid=lambda: "sigmoid")
    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)
    return created


@pytest.mark.parametrize(("cuda", "device", "dtype"), [(True, "cuda", "float16"), (False, "cpu", "float32")])
def test_load_reranker_picks_device_and_precision(monkeypatch, cuda, device, dtype):
    from asshole_ai_detector.rag.reranker import load_qwen3_reranker

    created = install_fake_model(monkeypatch, cuda=cuda)
    score_pairs = load_qwen3_reranker(RerankerConfig())

    assert (created["device"], created["model_kwargs"]) == (device, {"dtype": dtype})
    assert created["revision"] == RerankerConfig().revision
    assert score_pairs([]) == []
    assert "predict" not in created  # no model call for an empty batch
    assert score_pairs([("q", "d")]) == [0.25]
    assert created["predict"]["activation_fn"] == "sigmoid"


def test_time_retrieval_on_empty_index():
    def must_not_run(*args):
        raise AssertionError("no model call for an empty index")

    result = time_retrieval(
        "query",
        embed_query=must_not_run,
        index=FakeIndex([], []),
        get_case=lambda post_id: None,
        score_pairs=must_not_run,
        top_k=30,
    )

    assert (result.dense, result.reranked) == ([], [])
    assert result.timings["query_embedding"] == 0.0


def test_index_settings_rejects_l2_manifest():
    manifest = make_manifest()
    manifest["inputs"]["distance"] = "l2"
    with pytest.raises(ValueError, match="cosine"):
        index_settings(
            manifest, collection_metric="cosine", embedding_manifest=manifest["inputs"]["embedding"]
        )


def test_guarded_completed_index_is_evaluation_safe():
    safe = index_readiness(
        "completed",
        {"index_purpose": "evaluation_guarded", "semantic_selection_audit_id": "audit-1"},
    )
    assert safe["evaluation_safe"] is True
    assert "audit-1" in safe["note"]

    no_audit = index_readiness("completed", {"index_purpose": "evaluation_guarded"})
    assert no_audit["evaluation_safe"] is False
