"""Unit tests for RAG-06 Stage 1 dev evaluation module and CLI scripts."""

from __future__ import annotations

import csv
import json
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from asshole_ai_detector.rag.evaluation import (
    RETRY_SWEEP_LIMITATION,
    build_blinded_worksheet,
    compute_disagreement_separation,
    compute_precision_at_k,
    compute_relevance_agreement,
    compute_verdict_agreement,
    evaluate_configs_from_pool,
    evaluate_retry_workflow,
    load_relevance_labels,
    normalize_relevance_label,
    parse_candidate_configs,
    recommend_disagreement_threshold,
    recommend_rerank_retry_threshold,
    require_evaluation_safe,
    sample_dev_stories,
    score_stage1_evaluation,
    summarize_config_row,
    write_blinded_packet,
)
from asshole_ai_detector.rag.retrieval import DenseHit
from asshole_ai_detector.schemas.case import (
    VERDICTS,
    AITACase,
    AITAComment,
    DerivedFields,
)

SCORE_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/score_rag_stage1_eval.py"
RUN_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_rag_stage1_dev.py"


def make_case(post_id: str, label: str = "NTA") -> AITACase:
    if label == "DISPUTED":
        verdicts = ("NTA", "NTA", "YTA", "YTA", "ESH")
    else:
        verdicts = (label,) * 5
    comments = [
        AITAComment(
            comment_id=f"{post_id}#{rank}",
            rank=rank,
            verdict=verdict,
            text=f"Synthetic comment {rank} for {post_id}",
        )
        for rank, verdict in enumerate(verdicts, start=1)
    ]
    return AITACase(
        post_id=post_id,
        title=f"Title {post_id}",
        text=" ".join([f"body_{post_id}"] * 55),
        url=f"https://example.com/{post_id}",
        valid_comments=comments,
        derived_fields=DerivedFields.from_comments(comments),
    )


def test_parse_candidate_configs_valid_and_invalid():
    configs = parse_candidate_configs("20:10:5, 30:15:5, 50:15:5")
    assert [c.name for c in configs] == [
        "dense20_rerank10_ev5",
        "dense30_rerank15_ev5",
        "dense50_rerank15_ev5",
    ]
    with pytest.raises(ValueError, match="dense:rerank:evidence"):
        parse_candidate_configs("30:15")
    with pytest.raises(ValueError, match="Duplicate"):
        parse_candidate_configs("30:15:5,30:15:5")
    with pytest.raises(ValueError):
        parse_candidate_configs("10:20:5")


def test_sample_dev_stories_stratified_deterministic_and_blocks_golden():
    labels = (*VERDICTS, "DISPUTED")
    dev_cases = [
        make_case(f"dev_{label}_{i:02d}", label)
        for label in labels
        for i in range(15)
    ]
    sample_a = sample_dev_stories(dev_cases, held_out_ids={"golden_1"}, sample_size=50, seed=42)
    sample_b = sample_dev_stories(
        list(reversed(dev_cases)), held_out_ids={"golden_1"}, sample_size=50, seed=42
    )
    assert [c.post_id for c in sample_a] == [c.post_id for c in sample_b]
    assert len(sample_a) == 50
    for label in labels:
        assert sum(1 for c in sample_a if c.derived_fields.consensus_label == label) == 10

    with pytest.raises(ValueError, match="Golden"):
        sample_dev_stories(
            dev_cases, held_out_ids={"dev_NTA_00"}, sample_size=10, seed=42
        )


def test_blinded_worksheet_hides_scores_ranks_configs_and_verdicts(tmp_path):
    q1 = make_case("q1", "NTA")
    q2 = make_case("q2", "DISPUTED")
    candidates = [make_case(f"c{i}", VERDICTS[i % 4]) for i in range(6)]
    dense = [DenseHit(c.post_id, 0.1 * (i + 1), c) for i, c in enumerate(candidates)]
    scores = {c.post_id: 0.9 - 0.1 * i for i, c in enumerate(candidates)}
    configs = parse_candidate_configs("4:3:2,6:5:2")

    out_q1 = evaluate_configs_from_pool(dense, scores, configs)
    out_q2 = evaluate_configs_from_pool(dense, scores, configs)

    worksheet, key = build_blinded_worksheet(
        {"q1": q1, "q2": q2}, {"q1": out_q1, "q2": out_q2}, seed=42
    )
    paths = write_blinded_packet(tmp_path, worksheet, key)

    worksheet_text = paths["blinded_worksheet"].read_text(encoding="utf-8")
    for forbidden in ("dense4_rerank3_ev2", "dense6_rerank5_ev2", "reranker_score", "top_verdict", "consensus_label"):
        assert forbidden not in worksheet_text

    # Each pooled (query, candidate) pair appears once.
    assert worksheet["n_items"] == key["n_items"]
    assert paths["annotator_template"].exists()
    with paths["annotator_template"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == worksheet["n_items"]
    assert all(row["relevance_label"] == "" for row in rows)


def test_load_relevance_labels_csv_json_and_validation(tmp_path):
    assert normalize_relevance_label("Partially Relevant") == "partially_relevant"
    assert normalize_relevance_label("not-relevant") == "not_relevant"

    csv_path = tmp_path / "a.csv"
    csv_path.write_text(
        "item_id,relevance_label\nREL-0001,relevant\nREL-0002,partially relevant\n",
        encoding="utf-8",
    )
    assert load_relevance_labels(csv_path, expected_item_ids={"REL-0001", "REL-0002"}) == {
        "REL-0001": "relevant",
        "REL-0002": "partially_relevant",
    }

    json_path = tmp_path / "b.json"
    json_path.write_text(
        json.dumps({"REL-0001": "not relevant", "REL-0002": "relevant"}),
        encoding="utf-8",
    )
    assert load_relevance_labels(json_path, expected_item_ids={"REL-0001", "REL-0002"}) == {
        "REL-0001": "not_relevant",
        "REL-0002": "relevant",
    }

    with pytest.raises(ValueError, match="missing"):
        load_relevance_labels(csv_path, expected_item_ids={"REL-0001", "REL-0002", "REL-0003"})

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("item_id,relevance_label\nREL-0001,maybe\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid relevance label"):
        load_relevance_labels(bad_csv, expected_item_ids={"REL-0001"})


def test_agreement_precision_verdict_agreement_disagreement_and_thresholds():
    # Two consensus queries (q_nta, q_yta) and two disputed queries (q_d1, q_d2).
    q_nta = make_case("q_nta", "NTA")
    q_yta = make_case("q_yta", "YTA")
    q_d1 = make_case("q_d1", "DISPUTED")
    q_d2 = make_case("q_d2", "DISPUTED")

    c_nta = [make_case(f"n{i}", "NTA") for i in range(5)]
    c_yta = [make_case(f"y{i}", "YTA") for i in range(5)]
    c_mix = [
        make_case("m0", "DISPUTED"),
        make_case("m1", "DISPUTED"),
        make_case("m2", "NTA"),
        make_case("m3", "YTA"),
        make_case("m4", "ESH"),
    ]
    cfg = parse_candidate_configs("5:5:5")

    def build_out(pool, scores_list):
        dense = [DenseHit(c.post_id, 0.1 * (i + 1), c) for i, c in enumerate(pool)]
        smap = {c.post_id: s for c, s in zip(pool, scores_list, strict=True)}
        return evaluate_configs_from_pool(dense, smap, cfg)

    outputs_by_q = {
        "q_nta": build_out(c_nta, [0.90, 0.85, 0.80, 0.25, 0.20]),
        "q_yta": build_out(c_yta, [0.88, 0.82, 0.78, 0.30, 0.15]),
        "q_d1": build_out(c_mix, [0.75, 0.70, 0.65, 0.60, 0.55]),
        "q_d2": build_out(c_mix, [0.72, 0.68, 0.64, 0.58, 0.52]),
    }
    queries = {"q_nta": q_nta, "q_yta": q_yta, "q_d1": q_d1, "q_d2": q_d2}
    rows = [
        summarize_config_row(queries[qid], "dense5_rerank5_ev5", out["dense5_rerank5_ev5"])
        for qid, out in outputs_by_q.items()
    ]

    # Consensus verdict agreement: both consensus stories match; 2 disputed excluded.
    va = compute_verdict_agreement(rows)
    assert va["n_consensus_evaluated"] == 2
    assert va["n_excluded_disputed"] == 2
    assert va["verdict_agreement_rate"] == pytest.approx(1.0)

    # Disagreement separation: disputed stories have high entropy & disputed_share vs 0 for consensus.
    sep = compute_disagreement_separation(rows)
    assert sep["retrieval_disagreement"]["roc_auc"] == pytest.approx(1.0)
    assert sep["retrieval_disagreement"]["mean_difference"] > 0.5
    assert sep["disputed_share"]["roc_auc"] == pytest.approx(1.0)

    disagree_rec = recommend_disagreement_threshold(rows)
    assert disagree_rec["recommended_threshold"] is not None
    assert disagree_rec["best_metrics"]["youden_j"] == pytest.approx(1.0)

    # Build blinded key & synthetic two-annotator labels aligned with reranker score.
    _worksheet, key = build_blinded_worksheet(queries, outputs_by_q, seed=42)
    labels_a = {}
    labels_b = {}
    for item_id, entry in key["items"].items():
        score = entry["reranker_score"]
        if score >= 0.70:
            labels_a[item_id] = "relevant"
            labels_b[item_id] = "relevant"
        elif score >= 0.50:
            labels_a[item_id] = "partially_relevant"
            labels_b[item_id] = "partially_relevant"
        else:
            labels_a[item_id] = "not_relevant"
            labels_b[item_id] = "not_relevant"
    # Introduce one disagreement so kappa < 1.0 and is well-defined.
    first_id = min(labels_a)
    labels_b[first_id] = "partially_relevant" if labels_a[first_id] == "relevant" else "relevant"

    agree = compute_relevance_agreement(labels_a, labels_b)
    assert agree["n_items"] == len(labels_a)
    assert 0.8 < agree["three_class"]["percent_agreement"] < 1.0
    assert agree["three_class"]["cohens_kappa"] is not None

    p5 = compute_precision_at_k(rows, key, labels_a, k=5)
    assert 0.0 < p5["strict_precision_at_k"] < p5["lenient_precision_at_k"] <= 1.0

    retry_rec = recommend_rerank_retry_threshold(rows, key, labels_a, mode="lenient")
    assert retry_rec["recommended_threshold"] is not None
    assert 0.30 <= retry_rec["recommended_threshold"] <= 0.60
    assert retry_rec["best_metrics"]["youden_j"] == pytest.approx(1.0)
    assert retry_rec["limitation"] == RETRY_SWEEP_LIMITATION

    full = score_stage1_evaluation(
        rows,
        key,
        labels_a,
        labels_b,
        adjudicated_labels=labels_a,
        configs_metadata=[c.to_dict() for c in cfg],
    )
    assert "adjudicated" in full["configs"]["dense5_rerank5_ev5"]["precision_at_k"]


def test_score_cli_preserves_index_audit_and_writes_report(monkeypatch, tmp_path):
    q1 = make_case("q1", "NTA")
    q2 = make_case("q2", "DISPUTED")
    pool = [
        make_case("c1", "NTA"),
        make_case("c2", "DISPUTED"),
        make_case("c3", "YTA"),
        make_case("c4", "ESH"),
        make_case("c5", "NAH"),
    ]
    cfg = parse_candidate_configs("5:5:5")
    dense = [DenseHit(c.post_id, 0.1 * (i + 1), c) for i, c in enumerate(pool)]
    smap = {c.post_id: 0.85 - 0.15 * i for i, c in enumerate(pool)}
    outputs_by_q = {
        "q1": evaluate_configs_from_pool(dense, smap, cfg),
        "q2": evaluate_configs_from_pool(dense, smap, cfg),
    }
    queries = {"q1": q1, "q2": q2}
    run_dir = tmp_path / "run"
    worksheet, key = build_blinded_worksheet(queries, outputs_by_q, seed=42)
    write_blinded_packet(run_dir, worksheet, key)

    rows = [
        summarize_config_row(queries[qid], "dense5_rerank5_ev5", out["dense5_rerank5_ev5"])
        for qid, out in outputs_by_q.items()
    ]
    (run_dir / "per_config_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (run_dir / "stage1_run_report.json").write_text(
        json.dumps(
            {
                "issue": "RAG-06",
                "golden_data_used": False,
                "index": {
                    "build_id": "build_abc123",
                    "semantic_selection_audit_id": "audit_xyz789",
                },
                "readiness": {"evaluation_safe": True, "note": "guarded"},
                "models": {"embedding": {}, "reranker": {}},
                "sample_size": 2,
                "sample_label_counts": {"NTA": 1, "DISPUTED": 1},
                "seed": 42,
                "candidate_configs": [c.to_dict() for c in cfg],
                "blinded_worksheet_summary": {
                    "n_queries": 2,
                    "n_unique_pairs": len(key["items"]),
                },
            }
        ),
        encoding="utf-8",
    )

    ann_a = tmp_path / "ann_a.csv"
    ann_b = tmp_path / "ann_b.csv"
    for path, flip in ((ann_a, False), (ann_b, True)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "item_id",
                    "query_blind_id",
                    "candidate_blind_id",
                    "relevance_label",
                ],
            )
            writer.writeheader()
            for idx, item_id in enumerate(sorted(key["items"])):
                entry = key["items"][item_id]
                label = "relevant" if idx % 2 == 0 else "not_relevant"
                if flip and idx == 0:
                    label = "partially_relevant"
                writer.writerow(
                    {
                        "item_id": item_id,
                        "query_blind_id": entry["query_blind_id"],
                        "candidate_blind_id": entry["candidate_blind_id"],
                        "relevance_label": label,
                    }
                )

    script = runpy.run_path(str(SCORE_SCRIPT), run_name="not_main")["main"].__globals__
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_rag_stage1_eval.py",
            "--run-dir",
            str(run_dir),
            "--annotator-a",
            str(ann_a),
            "--annotator-b",
            str(ann_b),
        ],
    )
    script["main"]()

    report = json.loads((run_dir / "stage1_eval_report.json").read_text(encoding="utf-8"))
    assert report["index"]["build_id"] == "build_abc123"
    assert report["index"]["semantic_selection_audit_id"] == "audit_xyz789"
    assert report["golden_data_used"] is False
    assert "body_q1" not in json.dumps(report)


def test_run_stage1_cli_refuses_non_empty_output_dir(monkeypatch, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "existing.txt").write_text("hi", encoding="utf-8")

    script = runpy.run_path(str(RUN_SCRIPT), run_name="not_main")["main"].__globals__
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_rag_stage1_dev.py",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(SystemExit):
        script["main"]()

    # Verify parse_candidate_configs is reachable in script namespace.
    assert callable(script["parse_candidate_configs"])


def test_require_evaluation_safe_enforces_true_flag():
    require_evaluation_safe({"evaluation_safe": True, "note": "guarded"})
    with pytest.raises(ValueError, match="non-evaluation-safe"):
        require_evaluation_safe(
            {"evaluation_safe": False, "note": "Preliminary development index only."}
        )
    with pytest.raises(ValueError, match="non-evaluation-safe"):
        require_evaluation_safe({})


def test_run_stage1_cli_fails_fast_on_non_evaluation_safe_index(monkeypatch, tmp_path):
    prepared_dir = tmp_path / "prepared"
    out_dir = tmp_path / "stage1-out"

    dev_cases = [make_case(f"dev_{i:02d}", VERDICTS[i % 4]) for i in range(4)]
    fake_prepared = SimpleNamespace(
        splits=SimpleNamespace(
            development=dev_cases,
            manifest=SimpleNamespace(held_out_ids=set()),
        ),
        report={"semantic_near_duplicate_scan": "not_run"},
    )

    class FakeCollection:
        def __init__(self) -> None:
            self.configuration_json = {"hnsw": {"space": "cosine"}}

        def get(self, *, ids):
            return {"ids": []}

    script = runpy.run_path(str(RUN_SCRIPT), run_name="not_main")
    embed_config = script["EmbeddingConfig"]()
    fake_manifest = {
        "build_id": "prelim_build_123",
        "indexed_cases": 100,
        "per_top_verdict": {"NTA": 25, "YTA": 25, "ESH": 25, "NAH": 25},
        "inputs": {
            "embedding": embed_config.manifest(),
            "distance": "cosine",
            "source_dataset": "MattBoraske/reddit-AITA-submissions-and-comments-multiclass",
            "source_revision": "rev",
            "split_manifest_id": "split_1",
            "split_strategy": "combined_stratified",
            "purpose": "development_preliminary",
            "semantic_selection_audit_id": None,
        },
    }

    @contextmanager
    def fake_open_index(*args, **kwargs):
        yield SimpleNamespace(
            manifest=fake_manifest,
            collection=FakeCollection(),
            get_case=lambda pid: None,
        )

    model_load_called = False

    def fail_if_loaded(*args, **kwargs):
        nonlocal model_load_called
        model_load_called = True
        raise AssertionError("Models should not be loaded when evaluation_safe is False")

    globs = script["main"].__globals__
    monkeypatch.setitem(globs, "load_prepared", lambda *a, **kw: fake_prepared)
    monkeypatch.setitem(globs, "open_index", fake_open_index)
    monkeypatch.setitem(globs, "load_qwen3_embedder", fail_if_loaded)
    monkeypatch.setitem(globs, "load_qwen3_reranker", fail_if_loaded)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_rag_stage1_dev.py",
            "--prepared-dir",
            str(prepared_dir),
            "--output-dir",
            str(out_dir),
            "--sample-size",
            "4",
            "--device",
            "cpu",
        ],
    )

    with pytest.raises(ValueError, match="non-evaluation-safe"):
        script["main"]()
    assert model_load_called is False
    assert not out_dir.exists()


def test_score_cli_refuses_non_evaluation_safe_run_report(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "stage1_run_report.json").write_text(
        json.dumps(
            {
                "issue": "RAG-06",
                "index": {"build_id": "prelim_1"},
                "readiness": {
                    "evaluation_safe": False,
                    "note": "Preliminary development index only.",
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "per_config_results.jsonl").write_text("", encoding="utf-8")
    (run_dir / "blinded_key.json").write_text(json.dumps({"items": {}}), encoding="utf-8")
    ann_a = tmp_path / "a.csv"
    ann_b = tmp_path / "b.csv"
    ann_a.write_text("item_id,relevance_label\n", encoding="utf-8")
    ann_b.write_text("item_id,relevance_label\n", encoding="utf-8")

    script = runpy.run_path(str(SCORE_SCRIPT), run_name="not_main")["main"].__globals__
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_rag_stage1_eval.py",
            "--run-dir",
            str(run_dir),
            "--annotator-a",
            str(ann_a),
            "--annotator-b",
            str(ann_b),
        ],
    )
    with pytest.raises(ValueError, match="non-evaluation-safe"):
        script["main"]()


def test_evaluate_retry_workflow_measures_actual_retry_gain_and_non_degradation():
    cases = {
        f"c{i}": make_case(f"c{i}", VERDICTS[i % 4]) for i in range(6)
    }

    class FakeIndex:
        def count(self) -> int:
            return len(cases)

        def query(self, *, query_embeddings, n_results, include):
            ids = sorted(cases)[:n_results]
            return {"ids": [ids], "distances": [[0.1 * (i + 1) for i in range(len(ids))]]}

    def embed_query(text: str) -> list[float]:
        vec = [0.0] * 1024
        vec[0] = 1.0
        return vec

    # q_improve: weak initial (0.35), strong structured retry (0.85)
    # q_no_gain: weak initial (0.40), weaker structured retry (0.20) -> keeps initial
    # q_unstructured: weak initial (0.30), no structured fields -> retry cannot fire
    # q_high: strong initial (0.90) -> only triggers if threshold > 0.90
    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, doc in pairs:
            q_lower = query.lower()
            if "relationship: siblings" in q_lower:
                scores.append(0.85 if "c0" in doc else 0.70)
            elif "relationship: coworkers" in q_lower:
                scores.append(0.20)
            elif "secret_improve" in q_lower:
                scores.append(0.35 if "c1" in doc else 0.25)
            elif "secret_nogain" in q_lower:
                scores.append(0.40 if "c2" in doc else 0.30)
            elif "secret_unstructured" in q_lower:
                scores.append(0.30)
            else:
                scores.append(0.90 if "c3" in doc else 0.65)
        return scores

    requests = [
        {
            "neutralized_scenario": "SECRET_IMPROVE vague scenario text",
            "relationship": "siblings",
            "trigger": "shared car",
            "actions": ["took keys"],
            "parameters": {"dense_top_k": 6, "rerank_top_k": 5, "evidence_top_k": 3},
        },
        {
            "neutralized_scenario": "SECRET_NOGAIN vague scenario text",
            "relationship": "coworkers",
            "trigger": "missed deadline",
            "actions": ["escalated"],
            "parameters": {"dense_top_k": 6, "rerank_top_k": 5, "evidence_top_k": 3},
        },
        {
            "neutralized_scenario": "SECRET_UNSTRUCTURED no structured fields",
            "parameters": {"dense_top_k": 6, "rerank_top_k": 5, "evidence_top_k": 3},
        },
        {
            "neutralized_scenario": "strong initial scenario text",
            "relationship": "roommates",
            "trigger": "rent",
            "actions": ["reminded"],
            "parameters": {"dense_top_k": 6, "rerank_top_k": 5, "evidence_top_k": 3},
        },
    ]

    report = evaluate_retry_workflow(
        requests,
        [0.30, 0.50],
        index=FakeIndex(),
        get_case=cases.get,
        score_pairs=score_pairs,
        embed_query=embed_query,
        query_ids=["q_improve", "q_no_gain", "q_unstructured", "q_high"],
    )

    assert report["n_queries"] == 4
    assert report["n_structured_queries"] == 3
    # Ensure no raw scenario text leaks into the validation report.
    serialized = json.dumps(report)
    assert "SECRET_IMPROVE" not in serialized
    assert "SECRET_NOGAIN" not in serialized
    assert "SECRET_UNSTRUCTURED" not in serialized

    at_030, at_050 = report["thresholds"]
    assert at_030["threshold"] == 0.30
    assert at_030["retry_triggered_count"] == 0
    assert at_030["retry_improved_rate_among_triggered"] is None
    assert at_030["degraded_count"] == 0

    assert at_050["threshold"] == 0.50
    # q_improve (0.35) and q_no_gain (0.40) trigger; q_unstructured has no retry query; q_high (0.90) passes.
    assert at_050["retry_triggered_count"] == 2
    assert at_050["retry_trigger_rate"] == pytest.approx(0.5)
    assert at_050["retry_improved_count"] == 1
    assert at_050["retry_improved_rate_among_triggered"] == pytest.approx(0.5)
    assert at_050["retry_tied_selected_count"] == 0
    assert at_050["retry_kept_initial_count"] == 1
    assert at_050["degraded_count"] == 0
    assert at_050["mean_best_score_delta_triggered"] == pytest.approx((0.50 + 0.0) / 2)
    assert at_050["mean_best_score_delta_all"] > 0.0
    assert at_050["mean_confidence_delta_triggered"] > 0.0


def _build_valid_stage1_run_fixture(tmp_path: Path):
    q1 = make_case("q1", "NTA")
    q2 = make_case("q2", "DISPUTED")
    pool = [
        make_case("c1", "NTA"),
        make_case("c2", "DISPUTED"),
        make_case("c3", "YTA"),
        make_case("c4", "ESH"),
        make_case("c5", "NAH"),
    ]
    cfgs = parse_candidate_configs("4:4:3,5:5:3")
    dense = [DenseHit(c.post_id, 0.1 * (i + 1), c) for i, c in enumerate(pool)]
    smap = {c.post_id: 0.85 - 0.15 * i for i, c in enumerate(pool)}
    outputs_by_q = {
        "q1": evaluate_configs_from_pool(dense, smap, cfgs),
        "q2": evaluate_configs_from_pool(dense, smap, cfgs),
    }
    queries = {"q1": q1, "q2": q2}
    run_dir = tmp_path / "run"
    worksheet, key = build_blinded_worksheet(queries, outputs_by_q, seed=42)
    write_blinded_packet(run_dir, worksheet, key)

    rows = [
        summarize_config_row(queries[qid], cfg.name, outputs_by_q[qid][cfg.name])
        for qid in ("q1", "q2")
        for cfg in cfgs
    ]
    (run_dir / "per_config_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    run_report = {
        "issue": "RAG-06",
        "golden_data_used": False,
        "index": {
            "build_id": "build_abc123",
            "semantic_selection_audit_id": "audit_xyz789",
        },
        "readiness": {"evaluation_safe": True, "note": "guarded"},
        "models": {"embedding": {}, "reranker": {}},
        "sample_size": 2,
        "sample_label_counts": {"NTA": 1, "DISPUTED": 1},
        "seed": 42,
        "candidate_configs": [c.to_dict() for c in cfgs],
        "blinded_worksheet_summary": {
            "n_queries": 2,
            "n_unique_pairs": len(key["items"]),
        },
    }
    (run_dir / "stage1_run_report.json").write_text(
        json.dumps(run_report), encoding="utf-8"
    )

    ann_a = tmp_path / "ann_a.csv"
    ann_b = tmp_path / "ann_b.csv"
    for path, flip in ((ann_a, False), (ann_b, True)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "item_id",
                    "query_blind_id",
                    "candidate_blind_id",
                    "relevance_label",
                ],
            )
            writer.writeheader()
            for idx, item_id in enumerate(sorted(key["items"])):
                entry = key["items"][item_id]
                label = "relevant" if idx % 2 == 0 else "not_relevant"
                if flip and idx == 0:
                    label = "partially_relevant"
                writer.writerow(
                    {
                        "item_id": item_id,
                        "query_blind_id": entry["query_blind_id"],
                        "candidate_blind_id": entry["candidate_blind_id"],
                        "relevance_label": label,
                    }
                )
    return run_dir, ann_a, ann_b, key, rows, run_report


def test_score_cli_rejects_identical_annotation_inputs(monkeypatch, tmp_path):
    run_dir, ann_a, _ann_b, _key, _rows, _report = _build_valid_stage1_run_fixture(tmp_path)
    script = runpy.run_path(str(SCORE_SCRIPT), run_name="not_main")["main"].__globals__

    # 1. Exact same path passed for both annotators.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_rag_stage1_eval.py",
            "--run-dir",
            str(run_dir),
            "--annotator-a",
            str(ann_a),
            "--annotator-b",
            str(ann_a),
        ],
    )
    with pytest.raises(ValueError, match="distinct files"):
        script["main"]()

    # 2. Separate copy with identical contents (even with CRLF line endings).
    ann_copy = tmp_path / "ann_copy.csv"
    ann_copy.write_bytes(ann_a.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_rag_stage1_eval.py",
            "--run-dir",
            str(run_dir),
            "--annotator-a",
            str(ann_a),
            "--annotator-b",
            str(ann_copy),
        ],
    )
    with pytest.raises(ValueError, match="identical contents"):
        script["main"]()


def test_score_cli_rejects_mismatched_annotation_blind_ids(monkeypatch, tmp_path):
    run_dir, ann_a, ann_b, key, _rows, _report = _build_valid_stage1_run_fixture(tmp_path)
    script = runpy.run_path(str(SCORE_SCRIPT), run_name="not_main")["main"].__globals__

    # Tamper query_blind_id on row 1 of annotator B (simulating a CSV from another run).
    with ann_b.open(encoding="utf-8", newline="") as handle:
        b_rows = list(csv.DictReader(handle))
    b_rows[0]["query_blind_id"] = "Q-999"
    with ann_b.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(b_rows[0].keys()))
        writer.writeheader()
        writer.writerows(b_rows)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_rag_stage1_eval.py",
            "--run-dir",
            str(run_dir),
            "--annotator-a",
            str(ann_a),
            "--annotator-b",
            str(ann_b),
        ],
    )
    with pytest.raises(ValueError, match="mismatched query_blind_id"):
        script["main"]()

    # Also verify JSON label files with mismatched candidate_blind_id are rejected.
    bad_json = tmp_path / "bad_b.json"
    bad_json.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "item_id": item_id,
                        "query_blind_id": entry["query_blind_id"],
                        "candidate_blind_id": "C-9999" if idx == 0 else entry["candidate_blind_id"],
                        "relevance_label": "relevant",
                    }
                    for idx, (item_id, entry) in enumerate(sorted(key["items"].items()))
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mismatched candidate_blind_id"):
        load_relevance_labels(bad_json, blinded_key=key)


def test_score_cli_rejects_incomplete_or_mismatched_results(monkeypatch, tmp_path):
    run_dir, ann_a, ann_b, key, rows, run_report = _build_valid_stage1_run_fixture(tmp_path)
    script = runpy.run_path(str(SCORE_SCRIPT), run_name="not_main")["main"].__globals__
    argv = [
        "score_rag_stage1_eval.py",
        "--run-dir",
        str(run_dir),
        "--annotator-a",
        str(ann_a),
        "--annotator-b",
        str(ann_b),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    # 1. Empty per_config_results.jsonl.
    (run_dir / "per_config_results.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        script["main"]()

    # 2. Truncated per_config_results.jsonl (missing one query row for one config).
    (run_dir / "per_config_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows[:-1]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Incomplete or mismatched"):
        script["main"]()

    # 3. Truncated to only 1 query across all configs while sample_size == 2.
    one_query_rows = [r for r in rows if r["query_post_id"] == "q1"]
    (run_dir / "per_config_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in one_query_rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="expected sample_size=2"):
        script["main"]()

    # 4. Missing an entire config listed in candidate_configs.
    one_cfg_rows = [r for r in rows if r["config_name"] == "dense4_rerank4_ev3"]
    (run_dir / "per_config_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in one_cfg_rows) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing config"):
        script["main"]()

    # 5. Duplicate (config_name, query_post_id) row.
    (run_dir / "per_config_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in [*rows, rows[0]]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate per_config_results row"):
        script["main"]()

    # 6. Restore valid rows, but corrupt golden_data_used in stage1_run_report.json.
    (run_dir / "per_config_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    bad_report = {**run_report, "golden_data_used": True}
    (run_dir / "stage1_run_report.json").write_text(
        json.dumps(bad_report), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="golden_data_used=False"):
        script["main"]()

    # 7. Restore report, but corrupt blinded_key config_ranks (mismatched key).
    (run_dir / "stage1_run_report.json").write_text(
        json.dumps(run_report), encoding="utf-8"
    )
    bad_key = json.loads(json.dumps(key))
    first_item = min(bad_key["items"])
    first_cfg = next(iter(bad_key["items"][first_item]["config_ranks"]))
    bad_key["items"][first_item]["config_ranks"][first_cfg] = 99
    (run_dir / "blinded_key.json").write_text(json.dumps(bad_key), encoding="utf-8")
    with pytest.raises(ValueError, match="config_ranks mismatch"):
        script["main"]()


def test_evaluate_retry_workflow_tracks_tie_selection_distinct_from_kept_initial():
    cases = {
        f"c{i}": make_case(f"c{i}", VERDICTS[i % 4]) for i in range(6)
    }
    observed_n_results: list[int] = []

    class FakeIndex:
        def count(self) -> int:
            return len(cases)

        def query(self, *, query_embeddings, n_results, include):
            observed_n_results.append(n_results)
            ids = sorted(cases)[:n_results]
            return {"ids": [ids], "distances": [[0.1 * (i + 1) for i in range(len(ids))]]}

    def embed_query(text: str) -> list[float]:
        return [1.0] + [0.0] * 1023

    # q_tie_diff: initial top is c0 (0.40) and others 0.30; retry flips top to c1 (0.40)
    #   and others 0.30 -> exact score & confidence tie -> retry selected, evidence changed!
    # q_tie_same: initial and retry produce identical scores (0.40, 0.30, ...) and same IDs
    #   -> exact tie -> retry still selected (NOT kept_initial)!
    # q_worse: initial (0.40) > retry (0.20) -> retry discarded, initial genuinely retained!
    def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, doc in pairs:
            q_lower = query.lower()
            if "relationship: tie_diff" in q_lower:
                scores.append(0.40 if "Title c1\n" in doc else 0.30)
            elif "relationship: worse_retry" in q_lower:
                scores.append(0.20)
            else:
                scores.append(0.40 if "Title c0\n" in doc else 0.30)
        return scores

    # Intentionally omit parameters on q_tie_diff to verify 20/10/5 default resolution too.
    requests = [
        {
            "neutralized_scenario": "q_tie_diff_init vague conflict",
            "relationship": "tie_diff",
            "trigger": "shared cost",
        },
        {
            "neutralized_scenario": "q_tie_same_init vague conflict",
            "relationship": "tie_same",
            "trigger": "shared cost",
            "parameters": {"dense_top_k": 6, "rerank_top_k": 5, "evidence_top_k": 2},
        },
        {
            "neutralized_scenario": "q_worse_init vague conflict",
            "relationship": "worse_retry",
            "trigger": "shared cost",
            "parameters": {"dense_top_k": 6, "rerank_top_k": 5, "evidence_top_k": 2},
        },
    ]

    report = evaluate_retry_workflow(
        requests,
        [0.50],
        index=FakeIndex(),
        get_case=cases.get,
        score_pairs=score_pairs,
        embed_query=embed_query,
        query_ids=["q_tie_diff", "q_tie_same", "q_worse"],
    )

    at_050 = report["thresholds"][0]
    assert at_050["retry_triggered_count"] == 3
    assert at_050["retry_improved_count"] == 0
    assert at_050["retry_tied_selected_count"] == 2
    assert at_050["retry_kept_initial_count"] == 1
    assert at_050["degraded_count"] == 0
    assert at_050["evidence_changed_count"] == 1

    by_qid = {row["query_id"]: row for row in at_050["per_query"]}
    assert by_qid["q_tie_diff"]["selected_attempt"] == "retry"
    assert by_qid["q_tie_diff"]["tied_selected"] is True
    assert by_qid["q_tie_diff"]["kept_initial"] is False
    assert by_qid["q_tie_diff"]["evidence_changed"] is True

    assert by_qid["q_tie_same"]["selected_attempt"] == "retry"
    assert by_qid["q_tie_same"]["tied_selected"] is True
    assert by_qid["q_tie_same"]["kept_initial"] is False
    assert by_qid["q_tie_same"]["evidence_changed"] is False

    assert by_qid["q_worse"]["selected_attempt"] == "initial"
    assert by_qid["q_worse"]["tied_selected"] is False
    assert by_qid["q_worse"]["kept_initial"] is True
    assert by_qid["q_worse"]["evidence_changed"] is False
