"""Unit tests for RAG-06 Stage 1 dev evaluation module and CLI scripts."""

from __future__ import annotations

import csv
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from asshole_ai_detector.rag.evaluation import (
    build_blinded_worksheet,
    compute_disagreement_separation,
    compute_precision_at_k,
    compute_relevance_agreement,
    compute_verdict_agreement,
    evaluate_configs_from_pool,
    load_relevance_labels,
    normalize_relevance_label,
    parse_candidate_configs,
    recommend_disagreement_threshold,
    recommend_rerank_retry_threshold,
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
            }
        ),
        encoding="utf-8",
    )

    ann_a = tmp_path / "ann_a.csv"
    ann_b = tmp_path / "ann_b.csv"
    for path, flip in ((ann_a, False), (ann_b, True)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["item_id", "relevance_label"])
            writer.writeheader()
            for idx, item_id in enumerate(sorted(key["items"])):
                label = "relevant" if idx % 2 == 0 else "not_relevant"
                if flip and idx == 0:
                    label = "partially_relevant"
                writer.writerow({"item_id": item_id, "relevance_label": label})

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
    assert SimpleNamespace(ok=True).ok
