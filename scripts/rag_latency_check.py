"""RAG-05: retrieval demonstration and first retrieval/rerank latency check.

Uses the RAG-01 query embedder, the verified RAG-02 Chroma index, RAG-03 dense
search (top-30) and Qwen3-Reranker-0.6B on a seeded sample of AITA development
posts. Golden data is never read. Writes post IDs, scores and timings only (no
story text) to a new output directory under artifacts/.
"""

import argparse
import json
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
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
from asshole_ai_detector.rag.index import DEFAULT_INDEX_ROOT, SamplingConfig, open_index
from asshole_ai_detector.rag.latency import (
    STAGES,
    index_readiness,
    index_settings,
    sample_query_ids,
    summarize_timings,
    time_retrieval,
)
from asshole_ai_detector.rag.reranker import RerankerConfig, load_qwen3_reranker


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def cuda_index(device: str) -> int | None:
    """GPU number for "cuda" / "cuda:N"; None for any other device."""
    if not device.startswith("cuda"):
        return None
    _, _, number = device.partition(":")
    return int(number) if number else 0


def gpu_memory_mb(torch: Any, device: str) -> dict[str, float] | None:
    """Current and peak memory in MB of the GPU in use; None when not on CUDA."""
    index = cuda_index(device)
    if index is None or not torch.cuda.is_available():
        return None
    return {
        "allocated_mb": torch.cuda.memory_allocated(index) / 2**20,
        "peak_allocated_mb": torch.cuda.max_memory_allocated(index) / 2**20,
        "peak_reserved_mb": torch.cuda.max_memory_reserved(index) / 2**20,
    }


def select_queries(
    prepared: Any, *, warmup: int, sample_size: int, seed: int
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Development cases by ID, plus warm-up and measured query IDs.

    Only the development partition is sampled; a Golden candidate in the
    sample stops the run.
    """
    development = {case.post_id: case for case in prepared.splits.development}
    sampled = sample_query_ids(list(development), warmup + sample_size, seed)
    if set(sampled) & prepared.splits.manifest.held_out_ids:
        raise ValueError("Query sample overlaps the Golden candidate pool")
    return development, sampled[:warmup], sampled[warmup:]


def environment(torch: Any, device: str) -> dict[str, Any]:
    gpu = None
    index = cuda_index(device)
    if index is not None:
        properties = torch.cuda.get_device_properties(index)
        gpu = {"name": properties.name, "total_memory_mb": properties.total_memory / 2**20}
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "device": device,
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": package_version("transformers"),
        "sentence_transformers": package_version("sentence-transformers"),
        "chromadb": package_version("chromadb"),
    }


def result_row(post_id: str, result: Any) -> dict[str, Any]:
    """Cached output for one query: IDs, labels and scores, no text."""
    return {
        "query_post_id": post_id,
        "status": "ok",
        "timings": result.timings,
        "dense": [
            {
                "rank": rank,
                "post_id": hit.post_id,
                "cosine_distance": hit.cosine_distance,
                "top_verdict": hit.case.derived_fields.top_verdict,
                "consensus_label": hit.case.derived_fields.consensus_label,
            }
            for rank, hit in enumerate(result.dense, start=1)
        ],
        "reranked": [
            {
                "rank": rank,
                "post_id": hit.post_id,
                "rerank_score": hit.rerank_score,
                "dense_rank": hit.dense_rank,
            }
            for rank, hit in enumerate(result.reranked, start=1)
        ],
    }


def print_example(row: dict[str, Any], rerank_top_k: int) -> None:
    dense = {item["post_id"]: item for item in row["dense"]}
    print(f"\nQuery (development post) {row['query_post_id']}: top {rerank_top_k} after reranking")
    print("  rank  post_id     rerank  dense_rank  cosine_dist  top_verdict  consensus")
    for item in row["reranked"][:rerank_top_k]:
        hit = dense[item["post_id"]]
        print(
            f"  {item['rank']:>4}  {item['post_id']:<10}  {item['rerank_score']:.4f}"
            f"  {item['dense_rank']:>10}  {hit['cosine_distance']:>11.4f}"
            f"  {hit['top_verdict']:<11}  {hit['consensus_label']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--semantic-audit", type=Path, help="Only for an evaluation-guarded index")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=3, help="Extra queries run first and not measured")
    parser.add_argument("--seed", type=int, help="Defaults to project.seed")
    parser.add_argument("--max-per-top-verdict", type=int, help="Must match the index build")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--examples", type=int, default=3)
    args = parser.parse_args()

    if args.sample_size < 1:
        parser.error("--sample-size must be at least 1")
    if args.warmup < 0 or args.examples < 0:
        parser.error("--warmup and --examples must not be negative")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {args.output_dir}")

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA not detected. In Colab: Runtime -> Change runtime type -> T4 GPU")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rag = config["rag"]
    source = config["data_sources"]["aita"]
    seed = config["project"]["seed"] if args.seed is None else args.seed
    # Same sampling as scripts/build_index.py, so open_index finds the same build.
    sampling = SamplingConfig(
        seed=seed,
        max_per_top_verdict=rag["max_per_top_verdict"]
        if args.max_per_top_verdict is None
        else args.max_per_top_verdict,
        max_posts=rag["index_max_posts"],
    )
    embedding_config = EmbeddingConfig.from_mapping(rag)
    reranker_config = RerankerConfig.from_mapping(rag)
    dense_top_k = int(rag["dense_top_k"])
    rerank_top_k = int(rag["rerank_top_k"])

    # Query sample: development partition only; Golden candidates are never used.
    prepared = load_prepared(args.prepared_dir, strict=True)
    development, warmup_ids, measured_ids = select_queries(
        prepared, warmup=args.warmup, sample_size=args.sample_size, seed=seed
    )

    memory: dict[str, Any] = {}
    load_seconds: dict[str, float] = {}

    start = time.perf_counter()
    embedder = load_qwen3_embedder(embedding_config, device=args.device)
    load_seconds["embedding_model"] = time.perf_counter() - start
    memory["after_embedding_model"] = gpu_memory_mb(torch, args.device)

    start = time.perf_counter()
    score_pairs = load_qwen3_reranker(reranker_config, device=args.device)
    load_seconds["reranker_model"] = time.perf_counter() - start
    memory["after_both_models"] = gpu_memory_mb(torch, args.device)

    def embed_query(text: str) -> list[float]:
        return embedder.embed_queries([text])[0]

    start = time.perf_counter()
    with open_index(
        args.prepared_dir,
        args.index_root,
        embedding_config=embedding_config,
        sampling=sampling,
        expected_source=(source["hf_dataset"], source["revision"]),
        semantic_audit=args.semantic_audit,
    ) as opened:
        load_seconds["open_and_verify_index"] = time.perf_counter() - start

        # Checked before any timing: model revision, dimensions, split and metric.
        settings = index_settings(
            opened.manifest,
            collection_metric=opened.collection.configuration_json["hnsw"]["space"],
            embedding_manifest=embedder.manifest(),
        )
        readiness = index_readiness(prepared.report["semantic_near_duplicate_scan"], settings)
        print(json.dumps({"index": settings, "readiness": readiness}, indent=2))

        def run(post_id: str) -> Any:
            # Stand-in query: the development post itself (title + text, already
            # cleaned and lowercased); neutralize_narrative does not exist yet.
            return time_retrieval(
                document_text(development[post_id]),
                embed_query=embed_query,
                index=opened.collection,
                get_case=opened.get_case,
                score_pairs=score_pairs,
                top_k=dense_top_k,
                # RAG-01 cap (700 + 324 tokens) on query and posts before reranking.
                cap_text=lambda text: cap_tokens(text, embedder.tokenizer, embedding_config),
            )

        for post_id in warmup_ids:
            run(post_id)

        if cuda_index(args.device) is not None:
            torch.cuda.reset_peak_memory_stats(cuda_index(args.device))
        rows: list[dict[str, Any]] = []
        for number, post_id in enumerate(measured_ids, start=1):
            try:
                rows.append(result_row(post_id, run(post_id)))
            except Exception as error:  # noqa: BLE001 - record and continue
                rows.append(
                    {
                        "query_post_id": post_id,
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error)[:300],
                    }
                )
            if number % 10 == 0:
                print(f"{number}/{len(measured_ids)} queries")
        memory["peak_during_measurement"] = gpu_memory_mb(torch, args.device)

    failures = [row for row in rows if row["status"] != "ok"]
    report = {
        "issue": "RAG-05",
        "environment": environment(torch, args.device),
        "models": {
            "embedding": embedder.manifest(),
            "reranker": reranker_config.manifest(),
            "precision": "fp16" if args.device.startswith("cuda") else "fp32",
            "embedding_batch_size": embedding_config.batch_size,
            "reranker_batch_size": reranker_config.batch_size,
        },
        "index": settings,
        "readiness": readiness,
        "settings": {
            "query_source": "development partition; query = title + newline + text of the post",
            "golden_data_used": False,
            "seed": seed,
            "sample_size": len(measured_ids),
            "warmup_queries": len(warmup_ids),
            "warmup_policy": "first N sampled development queries run end to end and discarded",
            "dense_top_k": dense_top_k,
            "reranked_pairs_per_query": dense_top_k,
            "rerank_text_cap": "RAG-01 cap on query and post: first 700 + last 324 tokens",
            "rerank_top_k_for_display": rerank_top_k,
            "timer": "time.perf_counter; model outputs are returned on CPU, so GPU work is complete",
        },
        "load_seconds": load_seconds,
        "latency": summarize_timings(rows),
        "failures": {"count": len(failures), "queries": failures},
        "gpu_memory_mb": memory,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "latency_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "per_query.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")

    for row in [row for row in rows if row["status"] == "ok"][: args.examples]:
        print_example(row, rerank_top_k)
    print(f"\nLatency over {len(rows) - len(failures)} successful queries ({len(failures)} failed):")
    for stage in STAGES:
        values = report["latency"][stage]
        if values["count"]:
            print(f"  {stage:<16} median {values['median_s']:.3f} s   p95 {values['p95_s']:.3f} s")
    print(f"Saved {args.output_dir / 'latency_report.json'} and per_query.jsonl")


if __name__ == "__main__":
    main()
