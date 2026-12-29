"""RAG-06 Stage 1 development evaluation runner (Milestone 2 Section 3.9).

Runs one or more candidate retrieval configs (dense_top_k:rerank_top_k:evidence_top_k)
on a stratified sample of 50 AITA development stories (strictly excluding Golden data):
1. Verifies the RAG-02 index manifest, records its generation build_id,
   semantic_selection_audit_id, and RAG-04 readiness status, and fails fast if
   ``evaluation_safe`` is False (refusing to evaluate on a preliminary index).
2. Runs one dense search (at max dense_top_k) + Qwen3-Reranker-0.6B scoring pass per
   story, then evaluates every candidate config through the validated RAG-06 pipeline.
3. Exports a blinded two-annotator relevance worksheet (blinded_worksheet.json,
   annotator_template.csv) and private mapping key (blinded_key.json) under --output-dir.
4. Computes immediate automated diagnostics (consensus verdict agreement,
   retrieval_disagreement / disputed_share separation, disagreement_threshold sweep)
   and caches all outputs outside Git (e.g., artifacts/rag-06/stage1-dev).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from asshole_ai_detector.data.pipeline import load_prepared
from asshole_ai_detector.rag.embeddings import (
    DEFAULT_CONFIG_PATH,
    EmbeddingConfig,
    cap_tokens,
    document_text,
    load_qwen3_embedder,
)
from asshole_ai_detector.rag.evaluation import (
    DEFAULT_CANDIDATE_CONFIG_SPEC,
    build_blinded_worksheet,
    compute_disagreement_separation,
    compute_verdict_agreement,
    evaluate_configs_from_pool,
    parse_candidate_configs,
    recommend_disagreement_threshold,
    require_evaluation_safe,
    sample_dev_stories,
    summarize_config_row,
    write_blinded_packet,
)
from asshole_ai_detector.rag.index import DEFAULT_INDEX_ROOT, SamplingConfig, open_index
from asshole_ai_detector.rag.latency import index_readiness, index_settings
from asshole_ai_detector.rag.reranker import RerankerConfig, load_qwen3_reranker, rerank
from asshole_ai_detector.rag.retrieval import RetrievalConfig, retrieve_dense
from asshole_ai_detector.schemas.tools import RetrieveSimilarCasesOutput


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--semantic-audit",
        type=Path,
        help="Semantic selection audit JSON for an evaluation-guarded index",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--configs",
        default=DEFAULT_CANDIDATE_CONFIG_SPEC,
        help="Comma-separated dense:rerank:evidence triples (default: 20:10:5,30:15:5,50:15:5)",
    )
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, help="Defaults to project.seed")
    parser.add_argument(
        "--max-per-top-verdict",
        type=int,
        help="Must match the index build when overridden",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.sample_size < 1:
        parser.error("--sample-size must be at least 1")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {args.output_dir}")

    if args.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA not detected. Pass --device cpu or select a GPU runtime."
            )

    raw_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rag = raw_config["rag"]
    source = raw_config["data_sources"]["aita"]
    seed = int(raw_config["project"]["seed"]) if args.seed is None else args.seed

    embedding_config = EmbeddingConfig.from_mapping(rag)
    reranker_config = RerankerConfig.from_mapping(rag)
    retrieval_config = RetrievalConfig.from_mapping(rag)
    candidate_configs = parse_candidate_configs(
        args.configs,
        reranker_threshold=retrieval_config.rerank_retry_threshold,
    )
    max_dense_k = max(cfg.dense_top_k for cfg in candidate_configs)

    sampling = SamplingConfig(
        seed=seed,
        max_per_top_verdict=int(rag["max_per_top_verdict"])
        if args.max_per_top_verdict is None
        else args.max_per_top_verdict,
        max_posts=int(rag["index_max_posts"]),
    )

    # Strictly sample from the development partition; Golden IDs are forbidden.
    prepared = load_prepared(args.prepared_dir, strict=True)
    dev_stories = sample_dev_stories(
        prepared.splits.development,
        held_out_ids=prepared.splits.manifest.held_out_ids,
        sample_size=args.sample_size,
        seed=seed,
    )
    query_cases = {case.post_id: case for case in dev_stories}

    config_outputs_by_query: dict[str, dict[str, RetrieveSimilarCasesOutput]] = {}
    per_config_rows: list[dict[str, Any]] = []

    with open_index(
        args.prepared_dir,
        args.index_root,
        embedding_config=embedding_config,
        sampling=sampling,
        expected_source=(source["hf_dataset"], source["revision"]),
        semantic_audit=args.semantic_audit,
    ) as opened:
        # Fail fast before loading GPU models if the index is not evaluation-safe
        # or if any sampled dev query appears in the retrieval index.
        collection_metric = opened.collection.configuration_json["hnsw"]["space"]
        settings = index_settings(
            opened.manifest,
            collection_metric=collection_metric,
            embedding_manifest=embedding_config.manifest(),
        )
        readiness = index_readiness(
            prepared.report["semantic_near_duplicate_scan"], settings
        )
        require_evaluation_safe(readiness)
        leaked = opened.collection.get(ids=sorted(query_cases))["ids"]
        if leaked:
            raise ValueError(
                f"Sampled development stories found inside retrieval index: {leaked[:5]}"
            )
        print(json.dumps({"index": settings, "readiness": readiness}, indent=2))

        embedder = load_qwen3_embedder(embedding_config, device=args.device)
        score_pairs = load_qwen3_reranker(reranker_config, device=args.device)
        settings = index_settings(
            opened.manifest,
            collection_metric=collection_metric,
            embedding_manifest=embedder.manifest(),
        )

        def embed_query(text: str) -> list[float]:
            return embedder.embed_queries([text])[0]

        def cap_text(text: str) -> str:
            return cap_tokens(text, embedder.tokenizer, embedding_config)

        start_time = time.perf_counter()

        for number, story in enumerate(dev_stories, start=1):
            query_text = document_text(story)
            dense_hits = retrieve_dense(
                query_text,
                embed_query=embed_query,
                index=opened.collection,
                get_case=opened.get_case,
                top_k=max_dense_k,
            )
            reranked_all = rerank(
                query_text,
                dense_hits,
                score_pairs=score_pairs,
                top_k=None,
                cap_text=cap_text,
            )
            score_map = {hit.post_id: hit.rerank_score for hit in reranked_all}
            outputs = evaluate_configs_from_pool(
                dense_hits,
                score_map,
                candidate_configs,
                comments_per_case=retrieval_config.comments_per_case,
                comment_word_limit=retrieval_config.comment_word_limit,
            )
            config_outputs_by_query[story.post_id] = outputs
            for cfg in candidate_configs:
                per_config_rows.append(
                    summarize_config_row(story, cfg.name, outputs[cfg.name])
                )
            if number % 10 == 0 or number == len(dev_stories):
                print(f"{number}/{len(dev_stories)} development stories processed")

    elapsed_seconds = time.perf_counter() - start_time

    worksheet, key = build_blinded_worksheet(
        query_cases,
        config_outputs_by_query,
        seed=seed,
    )
    packet_paths = write_blinded_packet(args.output_dir, worksheet, key)

    automated_diagnostics: dict[str, Any] = {}
    for cfg in candidate_configs:
        rows = [row for row in per_config_rows if row["config_name"] == cfg.name]
        automated_diagnostics[cfg.name] = {
            "verdict_agreement": compute_verdict_agreement(rows),
            "disagreement_separation": compute_disagreement_separation(rows),
            "disagreement_threshold_sweep": recommend_disagreement_threshold(
                rows, metric_field="retrieval_disagreement"
            ),
            "disputed_share_threshold_sweep": recommend_disagreement_threshold(
                rows, metric_field="disputed_share"
            ),
        }

    run_report = {
        "issue": "RAG-06",
        "stage": "stage1_dev_run",
        "golden_data_used": False,
        "seed": seed,
        "sample_size": len(dev_stories),
        "sample_label_counts": {
            label: sum(
                1
                for story in dev_stories
                if story.derived_fields.consensus_label == label
            )
            for label in ("NTA", "YTA", "ESH", "NAH", "DISPUTED")
        },
        "elapsed_seconds": round(elapsed_seconds, 3),
        "models": {
            "embedding": embedder.manifest(),
            "reranker": reranker_config.manifest(),
        },
        "index": settings,
        "readiness": readiness,
        "candidate_configs": [cfg.to_dict() for cfg in candidate_configs],
        "blinded_worksheet_summary": {
            "n_queries": worksheet["n_queries"],
            "n_unique_pairs": worksheet["n_items"],
            "worksheet_file": packet_paths["blinded_worksheet"].name,
            "annotator_template_file": packet_paths["annotator_template"].name,
            "blinded_key_file": packet_paths["blinded_key"].name,
        },
        "automated_diagnostics": automated_diagnostics,
    }

    report_path = args.output_dir / "stage1_run_report.json"
    rows_path = args.output_dir / "per_config_results.jsonl"
    report_path.write_text(json.dumps(run_report, indent=2) + "\n", encoding="utf-8")
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in per_config_rows:
            handle.write(json.dumps(row) + "\n")

    print(f"\nSaved Stage 1 dev run outputs to {args.output_dir}:")
    print(f"  - {report_path.name} (index build_id={settings['build_id']}, audit={settings['semantic_selection_audit_id']})")
    print(f"  - {rows_path.name} ({len(per_config_rows)} query x config rows)")
    print(f"  - {packet_paths['blinded_worksheet'].name} ({worksheet['n_items']} blinded pairs)")
    print(f"  - {packet_paths['annotator_template'].name} (copy for Annotator A and Annotator B)")
    print(f"  - {packet_paths['blinded_key'].name} (private key; do NOT commit)")


if __name__ == "__main__":
    main()
