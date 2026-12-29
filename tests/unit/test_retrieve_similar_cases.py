"""Unit tests for the full RAG-06 retrieve_similar_cases pipeline (no GPU/models)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from asshole_ai_detector.rag.embeddings import Embedder, EmbeddingConfig
from asshole_ai_detector.rag.reranker import RerankedHit
from asshole_ai_detector.rag.retrieval import (
    RetrievalConfig,
    RetrievalService,
    build_retry_query,
    compute_neighbor_statistics,
    compute_retrieval_confidence,
    retrieve_similar_cases,
    select_balanced_evidence,
    select_case_comments,
    truncate_comment_words,
)
from asshole_ai_detector.schemas.case import (
    VERDICTS,
    AITACase,
    AITAComment,
    DerivedFields,
)
from asshole_ai_detector.schemas.tools import (
    RetrievalParameters,
    RetrieveSimilarCasesInput,
    RetrieveSimilarCasesOutput,
)


def make_case(
    post_id: str,
    verdicts: Sequence[str] = ("NTA", "NTA", "NTA", "NTA", "NTA"),
    *,
    comment_words: int = 12,
    ranks: Sequence[int] | None = None,
) -> AITACase:
    used_ranks = list(ranks) if ranks is not None else list(range(1, len(verdicts) + 1))
    comments = [
        AITAComment(
            comment_id=f"{post_id}#{rank}",
            rank=rank,
            verdict=verdict,
            text=" ".join(f"w{idx}" for idx in range(1, comment_words + 1)),
        )
        for rank, verdict in zip(used_ranks, verdicts, strict=True)
    ]
    return AITACase(
        post_id=post_id,
        title=f"Title for {post_id}",
        text=" ".join([f"story_{post_id}"] * 55),
        url=f"https://example.com/{post_id}",
        valid_comments=comments,
        derived_fields=DerivedFields.from_comments(comments),
    )


class FakeIndex:
    """Minimal stand-in for a ChromaDB collection."""

    def __init__(self, ids: list[str], distances: list[float]) -> None:
        self.ids = ids
        self.distances = distances
        self.queries_seen = 0
        self.last_n_results: int | None = None

    def count(self) -> int:
        return len(self.ids)

    def query(self, *, query_embeddings, n_results, include):
        self.queries_seen += 1
        self.last_n_results = n_results
        return {
            "ids": [self.ids[:n_results]],
            "distances": [self.distances[:n_results]],
        }


class WordTokenizer:
    """Deterministic whitespace tokenizer for testing 700 + 324 token capping."""

    def __init__(self) -> None:
        self._to_id: dict[str, int] = {}
        self._to_word: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        for word in text.split():
            if word not in self._to_id:
                idx = len(self._to_id) + 1
                self._to_id[word] = idx
                self._to_word[idx] = word
            ids.append(self._to_id[word])
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(self._to_word[idx] for idx in token_ids)


class RecordingBackend:
    """Records exact prepared texts passed to the embedding backend."""

    def __init__(self) -> None:
        self.encoded_texts: list[str] = []

    def encode(self, texts: list[str], batch_size: int) -> list[list[float]]:
        self.encoded_texts.extend(texts)
        return [[1.0] + [0.0] * 1023 for _ in texts]


def unit_embed(_query: str) -> list[float]:
    return [1.0] + [0.0] * 1023


# Query truncation & query-only prefix ----------------------------------------


def test_query_truncation_700_head_324_tail_and_query_only_prefix():
    tokenizer = WordTokenizer()
    backend = RecordingBackend()
    config = EmbeddingConfig()
    embedder = Embedder(backend, tokenizer, config)

    # 1,200 tokens (> 1,024 limit): tokens 0..699 + tokens 876..1199 must survive.
    long_query = " ".join(f"TOK{i}" for i in range(1200))
    case = make_case("p1")
    cases = {"p1": case}
    index = FakeIndex(["p1"], [0.1])

    reranker_pairs: list[tuple[str, str]] = []

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        reranker_pairs.extend(pairs)
        return [0.85] * len(pairs)

    result = retrieve_similar_cases(
        {"neutralized_scenario": long_query},
        index=index,
        get_case=cases.get,
        score_pairs=score_pairs,
        embedder=embedder,
    )

    assert isinstance(result, RetrieveSimilarCasesOutput)
    assert len(backend.encoded_texts) == 1
    embedded_query = backend.encoded_texts[0]
    assert embedded_query.startswith(f"Instruct: {config.query_instruction}\nQuery: ")
    query_body = embedded_query.split("\nQuery: ", 1)[1]
    query_tokens = query_body.split()
    assert len(query_tokens) == 1024
    assert query_tokens[:3] == ["tok0", "tok1", "tok2"]
    assert query_tokens[699] == "tok699"
    assert query_tokens[700] == "tok876"
    assert query_tokens[-1] == "tok1199"

    # Reranker receives the capped lowercased query WITHOUT the embedding Instruct prefix.
    assert len(reranker_pairs) == 1
    rerank_query, rerank_doc = reranker_pairs[0]
    assert not rerank_query.startswith("Instruct:")
    assert rerank_query.split() == query_tokens
    assert rerank_doc.startswith("Title for p1\n")

    # Document embedding has no Instruct prefix.
    backend.encoded_texts.clear()
    embedder.embed_documents([case])
    assert not backend.encoded_texts[0].startswith("Instruct:")


# Ranking, verdict-balanced selection, and confidence vs balanced subset ------


def test_confidence_uses_top5_reranked_not_verdict_balanced_evidence():
    # Build 15 candidates:
    # Top-5 reranked are all NTA (scores 0.96, 0.94, 0.92, 0.90, 0.88 -> mean 0.92).
    # Lower-ranked posts introduce YTA (0.60), ESH (0.50), NAH (0.40).
    verdict_map = {
        "p01": ("NTA",) * 5,
        "p02": ("NTA",) * 5,
        "p03": ("NTA",) * 5,
        "p04": ("NTA",) * 5,
        "p05": ("NTA",) * 5,
        "p06": ("YTA",) * 5,
        "p07": ("ESH",) * 5,
        "p08": ("NAH",) * 5,
        "p09": ("NTA", "NTA", "YTA", "YTA", "ESH"),  # DISPUTED (top NTA)
        "p10": ("YTA",) * 5,
    }
    score_by_id = {
        "p01": 0.96,
        "p02": 0.94,
        "p03": 0.92,
        "p04": 0.90,
        "p05": 0.88,
        "p06": 0.60,
        "p07": 0.50,
        "p08": 0.40,
        "p09": 0.30,
        "p10": 0.20,
    }
    ids = list(verdict_map)
    cases = {pid: make_case(pid, verdicts) for pid, verdicts in verdict_map.items()}
    # Reverse dense order so reranker genuinely reorders.
    index = FakeIndex(list(reversed(ids)), [0.05 * i for i in range(1, len(ids) + 1)])

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        scores = []
        for _query, doc in pairs:
            pid = doc.splitlines()[0].removeprefix("Title for ")
            scores.append(score_by_id[pid])
        return scores

    output = retrieve_similar_cases(
        {"neutralized_scenario": "Roommate broke a shared agreement."},
        index=index,
        get_case=cases.get,
        score_pairs=score_pairs,
        embed_query=unit_embed,
    )

    # Verdict-balanced selection must pick best per verdict (p01 NTA, p06 YTA, p07 ESH, p08 NAH)
    # plus next highest unused post (p02 NTA), sorted by reranker score.
    displayed_ids = [item.post_id for item in output.retrieved_cases]
    assert displayed_ids == ["p01", "p02", "p06", "p07", "p08"]
    assert {item.derived_fields.top_verdict for item in output.retrieved_cases} == set(VERDICTS)

    # Crucial ARCH-02 / Section 3.5 invariant:
    # retrieval_confidence is mean of top-5 RERANKED neighbors (p01..p05 = 0.92),
    # NOT mean of displayed balanced cases (0.96+0.94+0.60+0.50+0.40)/5 = 0.68!
    balanced_mean = sum(item.reranker_score for item in output.retrieved_cases) / 5
    assert balanced_mean == pytest.approx(0.68)
    assert output.retrieval_confidence == pytest.approx(0.92)
    assert output.best_reranker_score == pytest.approx(0.96)
    assert output.neighbors_considered == 10
    assert output.disputed_share == pytest.approx(1 / 10)
    assert output.retry_performed is False


def test_default_20_10_5_and_explicit_30_15_5_caps():
    ids = [f"p{i:02d}" for i in range(1, 41)]
    cases = {pid: make_case(pid, (VERDICTS[i % 4],) * 5) for i, pid in enumerate(ids)}
    index = FakeIndex(ids, [0.01 * i for i in range(1, 41)])
    scored_count = 0

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        nonlocal scored_count
        scored_count = len(pairs)
        return [0.99 - 0.01 * i for i in range(len(pairs))]

    # Default config loaded from configs/default.yaml (dev-selected 20 -> 10 -> 5).
    output_default = retrieve_similar_cases(
        {"neutralized_scenario": "A workplace disagreement."},
        index=index,
        get_case=cases.get,
        score_pairs=score_pairs,
        embed_query=unit_embed,
    )
    assert index.last_n_results == 20
    assert scored_count == 20
    assert output_default.neighbors_considered == 10
    assert len(output_default.retrieved_cases) == 5

    # Explicit 30 -> 15 -> 5 override is still honored.
    output_explicit = retrieve_similar_cases(
        {
            "neutralized_scenario": "A workplace disagreement.",
            "parameters": {
                "dense_top_k": 30,
                "rerank_top_k": 15,
                "evidence_top_k": 5,
            },
        },
        index=index,
        get_case=cases.get,
        score_pairs=score_pairs,
        embed_query=unit_embed,
    )
    assert index.last_n_results == 30
    assert scored_count == 30
    assert output_explicit.neighbors_considered == 15
    assert len(output_explicit.retrieved_cases) == 5


# Comment selection, caps, word limit, and comment_id format ------------------


def test_comment_selection_caps_distinct_verdicts_word_limit_and_id_format():
    # Ranks out of order and with gaps (e.g. removed/INFO comments at ranks 2, 4).
    case = make_case(
        "post42",
        verdicts=("YTA", "NTA", "NTA", "ESH", "NAH", "YTA"),
        ranks=(7, 3, 1, 5, 9, 6),
        comment_words=95,
    )

    selected = select_case_comments(case, max_comments=3, word_limit=60)

    # Sorted by rank: rank 1 (NTA), rank 3 (NTA - skip), rank 5 (ESH), rank 6 (YTA) -> 3 comments.
    assert [c.comment_id for c in selected] == ["post42#1", "post42#5", "post42#6"]
    assert [c.verdict for c in selected] == ["NTA", "ESH", "YTA"]
    assert [c.rank for c in selected] == [1, 5, 6]
    assert all(len(c.text.split()) == 60 for c in selected)


def test_truncate_comment_words_preserves_short_and_caps_long():
    short = "  Short comment text.  "
    assert truncate_comment_words(short, word_limit=60) == "Short comment text."
    long_text = " ".join(f"word{i}" for i in range(85))
    truncated = truncate_comment_words(long_text, word_limit=60)
    assert len(truncated.split()) == 60
    assert truncated.startswith("word0 ")
    assert truncated.endswith(" word59")


# Neighbor verdict distribution, disputed_share, and normalized entropy -------


def test_neighbor_statistics_weighted_distribution_and_entropy():
    c_nta = make_case("p1", ("NTA",) * 5)  # 100% NTA, consensus
    c_yta = make_case("p2", ("YTA",) * 5)  # 100% YTA, consensus
    c_disp = make_case("p3", ("NTA", "NTA", "YTA", "YTA", "ESH"))  # DISPUTED

    hits = [
        RerankedHit("p1", 0.75, 1, 0.1, c_nta),
        RerankedHit("p2", 0.25, 2, 0.2, c_yta),
    ]
    dist, disagreement, disputed_share = compute_neighbor_statistics(hits)
    assert dist == pytest.approx({"NTA": 0.75, "YTA": 0.25, "ESH": 0.0, "NAH": 0.0})
    expected_entropy = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(4)
    assert disagreement == pytest.approx(expected_entropy)
    assert disputed_share == 0.0

    # Uniform 4-class distribution -> entropy == 1.0
    uniform_hits = [
        RerankedHit(f"u{i}", 0.5, i + 1, 0.1, make_case(f"u{i}", (verdict,) * 5))
        for i, verdict in enumerate(VERDICTS)
    ]
    u_dist, u_disagreement, u_disputed = compute_neighbor_statistics(uniform_hits)
    assert u_dist == pytest.approx({v: 0.25 for v in VERDICTS})
    assert u_disagreement == pytest.approx(1.0)
    assert u_disputed == 0.0

    # Zero total weight: disputed_share is computed, distribution & entropy are None.
    zero_hits = [RerankedHit("p3", 0.0, 1, 0.3, c_disp)]
    z_dist, z_disagreement, z_disputed = compute_neighbor_statistics(zero_hits)
    assert z_dist is None
    assert z_disagreement is None
    assert z_disputed == 1.0


# Deterministic single retry --------------------------------------------------


def test_deterministic_single_retry_improves_low_score():
    cases = {"p1": make_case("p1"), "p2": make_case("p2")}
    index = FakeIndex(["p1", "p2"], [0.1, 0.2])
    seen_queries: list[str] = []

    def embed_query(text: str) -> list[float]:
        seen_queries.append(text)
        return unit_embed(text)

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        # First query scores below 0.5; structured retry query scores 0.82.
        query = pairs[0][0]
        if "relationship:" in query:
            return [0.82, 0.70]
        return [0.35, 0.25]

    output = retrieve_similar_cases(
        {
            "neutralized_scenario": "We argued after dinner.",
            "relationship": "siblings",
            "trigger": "unpaid shared bill",
            "actions": ["refused to split", "left the table"],
        },
        index=index,
        get_case=cases.get,
        score_pairs=score_pairs,
        embed_query=embed_query,
    )

    assert output.retry_performed is True
    assert len(seen_queries) == 2
    assert seen_queries[1] == (
        "relationship: siblings. trigger: unpaid shared bill. "
        "actions: refused to split; left the table"
    )
    assert output.best_reranker_score == pytest.approx(0.82)
    assert output.retrieval_confidence == pytest.approx(0.76)


def test_single_retry_runs_at_most_once_even_when_still_below_threshold():
    cases = {"p1": make_case("p1")}
    index = FakeIndex(["p1"], [0.1])
    embed_calls = 0

    def embed_query(text: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return unit_embed(text)

    output = retrieve_similar_cases(
        {
            "neutralized_scenario": "Short conflict.",
            "relationship": "coworkers",
            "trigger": "missed deadline",
            "actions": ["escalated to manager"],
        },
        index=index,
        get_case=cases.get,
        score_pairs=lambda pairs: [0.30] * len(pairs),
        embed_query=embed_query,
    )

    assert embed_calls == 2
    assert output.retry_performed is True
    assert output.best_reranker_score == pytest.approx(0.30)


def test_retry_preserves_better_initial_result_if_retry_scores_worse():
    cases = {"p1": make_case("p1", ("NTA",) * 5), "p2": make_case("p2", ("YTA",) * 5)}
    index = FakeIndex(["p1", "p2"], [0.1, 0.2])

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        if "relationship:" in pairs[0][0]:
            return [0.10, 0.05]
        return [0.42, 0.40]

    output = retrieve_similar_cases(
        {
            "neutralized_scenario": "Original conflict text.",
            "relationship": "neighbors",
            "trigger": "noise",
        },
        index=index,
        get_case=cases.get,
        score_pairs=score_pairs,
        embed_query=unit_embed,
    )

    assert output.retry_performed is True
    assert output.best_reranker_score == pytest.approx(0.42)
    assert output.retrieval_confidence == pytest.approx(0.41)


def test_no_retry_when_above_threshold_or_missing_structured_fields():
    cases = {"p1": make_case("p1")}
    index = FakeIndex(["p1"], [0.1])

    # Above threshold -> no retry even with structured fields.
    high = retrieve_similar_cases(
        {
            "neutralized_scenario": "Conflict.",
            "relationship": "friends",
            "trigger": "borrowed car",
        },
        index=index,
        get_case=cases.get,
        score_pairs=lambda pairs: [0.50],
        embed_query=unit_embed,
    )
    assert high.retry_performed is False
    assert index.queries_seen == 1

    # Below threshold, no structured fields -> cannot rebuild query -> no retry.
    index2 = FakeIndex(["p1"], [0.1])
    low_no_fields = retrieve_similar_cases(
        {"neutralized_scenario": "Conflict."},
        index=index2,
        get_case=cases.get,
        score_pairs=lambda pairs: [0.20],
        embed_query=unit_embed,
    )
    assert low_no_fields.retry_performed is False
    assert index2.queries_seen == 1
    assert build_retry_query(None, "   ", ["", "  "]) is None


# Empty index & zero-weight edge cases ----------------------------------------


def test_empty_index_returns_valid_zero_confidence_output():
    index = FakeIndex([], [])

    def must_not_run(*args, **kwargs):
        raise AssertionError("Should not run model on an empty index")

    output = retrieve_similar_cases(
        {
            "neutralized_scenario": "A conflict with no indexed cases.",
            "relationship": "friends",
            "trigger": "cancelled trip",
        },
        index=index,
        get_case=lambda pid: None,
        score_pairs=must_not_run,
        embed_query=must_not_run,
    )

    assert output.retrieved_cases == []
    assert output.neighbor_verdict_distribution is None
    assert output.retrieval_disagreement is None
    assert output.disputed_share is None
    assert output.retrieval_confidence == 0.0
    assert output.best_reranker_score == 0.0
    assert output.neighbors_considered == 0
    assert output.retry_performed is False


def test_all_zero_reranker_scores_returns_valid_contract_output():
    cases = {"p1": make_case("p1", ("NTA", "NTA", "YTA", "YTA", "ESH"))}
    index = FakeIndex(["p1"], [0.4])

    output = retrieve_similar_cases(
        {"neutralized_scenario": "Unrelated conflict."},
        index=index,
        get_case=cases.get,
        score_pairs=lambda pairs: [0.0],
        embed_query=unit_embed,
    )

    assert output.neighbors_considered == 1
    assert output.neighbor_verdict_distribution is None
    assert output.retrieval_disagreement is None
    assert output.disputed_share == 1.0
    assert output.retrieval_confidence == 0.0
    assert output.best_reranker_score == 0.0


# Schema contracts, RetrievalConfig, and RetrievalService ---------------------


def test_schema_validation_rejects_bad_inputs_and_extra_fields():
    index = FakeIndex([], [])

    with pytest.raises(ValidationError):
        retrieve_similar_cases(
            {"neutralized_scenario": "ok", "unexpected_field": 123},
            index=index,
            get_case=lambda pid: None,
            score_pairs=lambda pairs: [],
            embed_query=unit_embed,
        )

    with pytest.raises(ValidationError):
        retrieve_similar_cases(
            {
                "neutralized_scenario": "ok",
                "parameters": {"dense_top_k": 5, "rerank_top_k": 10, "evidence_top_k": 5},
            },
            index=index,
            get_case=lambda pid: None,
            score_pairs=lambda pairs: [],
            embed_query=unit_embed,
        )

    with pytest.raises(ValidationError):
        retrieve_similar_cases(
            {"neutralized_scenario": "   "},
            index=index,
            get_case=lambda pid: None,
            score_pairs=lambda pairs: [],
            embed_query=unit_embed,
        )

    # Even a model_construct bypass is caught by strict re-validation.
    with pytest.raises(ValidationError):
        retrieve_similar_cases(
            RetrieveSimilarCasesInput.model_construct(neutralized_scenario="   "),
            index=index,
            get_case=lambda pid: None,
            score_pairs=lambda pairs: [],
            embed_query=unit_embed,
        )


def test_retrieval_config_from_yaml_and_service_wrapper():
    cfg = RetrievalConfig.from_yaml()
    assert cfg.dense_top_k == 20
    assert cfg.rerank_top_k == 10
    assert cfg.evidence_cases == 5
    assert cfg.comments_per_case == 3
    assert cfg.comment_word_limit == 60
    assert cfg.rerank_retry_threshold == pytest.approx(0.5)

    cases = {"p1": make_case("p1"), "p2": make_case("p2", ("YTA",) * 5)}
    service = RetrievalService(
        index=FakeIndex(["p1", "p2"], [0.1, 0.2]),
        get_case=cases.get,
        score_pairs=lambda pairs: [0.8, 0.7],
        embed_query=unit_embed,
        config=RetrievalConfig(dense_top_k=10, rerank_top_k=5, evidence_cases=2),
    )
    out = service.retrieve_similar_cases({"neutralized_scenario": "A dispute."})
    assert isinstance(out, RetrieveSimilarCasesOutput)
    assert len(out.retrieved_cases) == 2
    assert compute_retrieval_confidence([]) == (0.0, 0.0)
    assert select_balanced_evidence([]) == []


def test_retrieval_parameters_evidence_top_k_less_than_four():
    hits = [
        RerankedHit(f"p{i}", 0.9 - 0.1 * i, i + 1, 0.1, make_case(f"p{i}", (verdict,) * 5))
        for i, verdict in enumerate(VERDICTS)
    ]
    selected = select_balanced_evidence(hits, evidence_top_k=2)
    assert [item.post_id for item in selected] == ["p0", "p1"]
    assert RetrievalParameters(dense_top_k=4, rerank_top_k=4, evidence_top_k=2).evidence_top_k == 2


def test_typed_request_and_partial_overrides_respect_configured_20_10_5():
    ids = [f"p{i:02d}" for i in range(1, 41)]
    cases = {pid: make_case(pid, (VERDICTS[i % 4],) * 5) for i, pid in enumerate(ids)}
    index = FakeIndex(ids, [0.01 * i for i in range(1, 41)])
    scored_counts: list[int] = []

    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        scored_counts.append(len(pairs))
        # Score 0.48: below 0.50 default threshold, above 0.45 override.
        return [0.48 - 0.005 * i for i in range(len(pairs))]

    # Default RetrievalService loads configs/default.yaml (20 / 10 / 5 / 0.5).
    service = RetrievalService(
        index=index,
        get_case=cases.get,
        score_pairs=score_pairs,
        embed_query=unit_embed,
    )
    assert service.config == RetrievalConfig.from_yaml()

    # 1. Typed RetrieveSimilarCasesInput without explicit parameters uses 20/10/5.
    typed_default = RetrieveSimilarCasesInput(
        neutralized_scenario="A roommate disagreement.",
        relationship="roommates",
        trigger="chores",
    )
    out_typed_default = service.retrieve_similar_cases(typed_default)
    assert index.last_n_results == 20
    assert out_typed_default.neighbors_considered == 10
    assert len(out_typed_default.retrieved_cases) == 5
    # 0.48 < 0.50 default threshold -> retry fired once.
    assert out_typed_default.retry_performed is True

    # 2. Typed RetrieveSimilarCasesInput with partial parameter override keeps 20/10/5.
    typed_partial = RetrieveSimilarCasesInput(
        neutralized_scenario="A roommate disagreement.",
        relationship="roommates",
        trigger="chores",
        parameters=RetrievalParameters(reranker_threshold=0.45),
    )
    out_typed_partial = service.retrieve_similar_cases(typed_partial)
    assert index.last_n_results == 20
    assert out_typed_partial.neighbors_considered == 10
    assert len(out_typed_partial.retrieved_cases) == 5
    # 0.48 >= 0.45 override -> retry did not fire.
    assert out_typed_partial.retry_performed is False

    # 3. MCP-style model_validate with partial parameters keeps 20/10/5.
    mcp_validated = RetrieveSimilarCasesInput.model_validate(
        {
            "neutralized_scenario": "A roommate disagreement.",
            "relationship": "roommates",
            "trigger": "chores",
            "parameters": {"reranker_threshold": 0.45},
        }
    )
    out_mcp = service.retrieve_similar_cases(mcp_validated)
    assert index.last_n_results == 20
    assert out_mcp.neighbors_considered == 10
    assert out_mcp.retry_performed is False

    # 4. Dict with partial reranker_threshold override keeps 20/10/5.
    out_dict_thresh = service.retrieve_similar_cases(
        {
            "neutralized_scenario": "A roommate disagreement.",
            "relationship": "roommates",
            "trigger": "chores",
            "parameters": {"reranker_threshold": 0.45},
        }
    )
    assert index.last_n_results == 20
    assert out_dict_thresh.neighbors_considered == 10
    assert out_dict_thresh.retry_performed is False

    # 5. Dict with partial dense_top_k=12 (< schema default 15, >= configured 10)
    # succeeds because rerank_top_k comes from configured 10, not schema default 15.
    out_dict_dense = service.retrieve_similar_cases(
        {
            "neutralized_scenario": "A roommate disagreement.",
            "parameters": {"dense_top_k": 12},
        }
    )
    assert index.last_n_results == 12
    assert out_dict_dense.neighbors_considered == 10
    assert len(out_dict_dense.retrieved_cases) == 5

    # 6. Explicit typed 30/15/5 override is respected.
    typed_explicit = RetrieveSimilarCasesInput(
        neutralized_scenario="A roommate disagreement.",
        parameters=RetrievalParameters(
            dense_top_k=30, rerank_top_k=15, evidence_top_k=5
        ),
    )
    out_explicit = service.retrieve_similar_cases(typed_explicit)
    assert index.last_n_results == 30
    assert out_explicit.neighbors_considered == 15

    # 7. Invalid partial overrides still fail Pydantic validation.
    with pytest.raises(ValidationError):
        service.retrieve_similar_cases(
            {
                "neutralized_scenario": "A roommate disagreement.",
                "parameters": {"rerank_top_k": 25},
            }
        )
    with pytest.raises(ValidationError):
        service.retrieve_similar_cases(
            {
                "neutralized_scenario": "A roommate disagreement.",
                "parameters": {"unknown_param": 1},
            }
        )
    with pytest.raises(ValidationError):
        service.retrieve_similar_cases(
            {
                "neutralized_scenario": "A roommate disagreement.",
                "parameters": None,
            }
        )


def test_unsorted_hits_and_bool_threshold_guard():
    hits = [
        RerankedHit("p_low", 0.30, 3, 0.3, make_case("p_low", ("YTA",) * 5)),
        RerankedHit("p_high", 0.90, 1, 0.1, make_case("p_high", ("NTA",) * 5)),
        RerankedHit("p_mid", 0.60, 2, 0.2, make_case("p_mid", ("NTA",) * 5)),
    ]
    conf, best = compute_retrieval_confidence(hits, top_n=2)
    assert best == pytest.approx(0.90)
    assert conf == pytest.approx(0.75)

    evidence = select_balanced_evidence(hits, evidence_top_k=2)
    assert [ev.post_id for ev in evidence] == ["p_high", "p_low"]

    with pytest.raises(ValueError, match="rerank_retry_threshold"):
        RetrievalConfig(rerank_retry_threshold=True)  # type: ignore[arg-type]
