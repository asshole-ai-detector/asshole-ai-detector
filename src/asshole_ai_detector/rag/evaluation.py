"""Stage 1 development-set RAG evaluation helpers (RAG-06, Milestone 2 Section 3.9).

Covers:
- Stratified sampling of 50 development stories (strictly excluding Golden data).
- Multi-configuration candidate evaluation from one dense + rerank pass per story.
- Blinded two-annotator relevance worksheet & private key generation
  (``relevant`` / ``partially_relevant`` / ``not_relevant``).
- Strict and lenient Precision@5, percentage agreement, and Cohen's kappa.
- Consensus verdict-agreement diagnostic (excluding ``DISPUTED`` stories).
- ``retrieval_disagreement`` and ``disputed_share`` separation between disputed
  and consensus stories.
- Dev-tuned threshold sweeps and recommendations for ``rerank_retry_threshold``
  and ``disagreement_threshold``.

All outputs containing story text or private keys must be cached under Git-ignored
directories (e.g. ``artifacts/``) and never committed.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from random import Random
from typing import Any, Literal

from asshole_ai_detector.evaluation.golden_annotation_review import cohens_kappa
from asshole_ai_detector.rag.embeddings import Embedder
from asshole_ai_detector.rag.latency import percentile
from asshole_ai_detector.rag.reranker import RerankedHit, ScorePairs
from asshole_ai_detector.rag.retrieval import (
    DEFAULT_COMMENT_WORD_LIMIT,
    DEFAULT_COMMENTS_PER_CASE,
    DenseHit,
    RetrievalConfig,
    VectorIndex,
    _execute_retrieval,
    _validate_input,
    build_retrieval_output,
    build_retry_query,
)
from asshole_ai_detector.schemas.case import VERDICTS, AITACase
from asshole_ai_detector.schemas.tools import (
    RetrievalParameters,
    RetrieveSimilarCasesInput,
    RetrieveSimilarCasesOutput,
)

type RelevanceLabel = Literal["relevant", "partially_relevant", "not_relevant"]

RELEVANCE_LABELS: tuple[RelevanceLabel, ...] = (
    "relevant",
    "partially_relevant",
    "not_relevant",
)
CONSENSUS_BUCKETS: tuple[str, ...] = (*VERDICTS, "DISPUTED")

DEFAULT_CANDIDATE_CONFIG_SPEC = "20:10:5,30:15:5,50:15:5"

RETRY_SWEEP_LIMITATION = (
    "Preliminary single-pass sweep against initial reranker scores and human "
    "relevance labels only; it measures pair-level discrimination and query "
    "retry trigger rate, not actual post-retry score or relevance improvement. "
    "Validate the selected threshold end-to-end with evaluate_retry_workflow()."
)


def require_evaluation_safe(readiness: Mapping[str, Any]) -> None:
    """Fail fast when an index is not RAG-04 evaluation-safe."""
    if readiness.get("evaluation_safe") is not True:
        note = readiness.get("note") or "index readiness reported evaluation_safe=False"
        raise ValueError(
            f"Refusing Stage 1 evaluation on a non-evaluation-safe index: {note} "
            "Complete the RAG-04 semantic scan and supply --semantic-audit for an "
            "evaluation-guarded index."
        )

_LABEL_ALIASES: dict[str, RelevanceLabel] = {
    "relevant": "relevant",
    "partially_relevant": "partially_relevant",
    "partially relevant": "partially_relevant",
    "partially-relevant": "partially_relevant",
    "not_relevant": "not_relevant",
    "not relevant": "not_relevant",
    "not-relevant": "not_relevant",
}


@dataclass(frozen=True)
class CandidateConfig:
    """One candidate retrieval configuration compared in Stage 1 dev tuning."""

    name: str
    dense_top_k: int
    rerank_top_k: int
    evidence_top_k: int = 5
    reranker_threshold: float = 0.5

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("CandidateConfig name must not be empty")
        # Validate ordering & bounds against the shared Pydantic schema.
        RetrievalParameters(
            dense_top_k=self.dense_top_k,
            rerank_top_k=self.rerank_top_k,
            evidence_top_k=self.evidence_top_k,
            reranker_threshold=self.reranker_threshold,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dense_top_k": self.dense_top_k,
            "rerank_top_k": self.rerank_top_k,
            "evidence_top_k": self.evidence_top_k,
            "reranker_threshold": self.reranker_threshold,
        }


def parse_candidate_configs(
    spec: str,
    *,
    reranker_threshold: float = 0.5,
) -> list[CandidateConfig]:
    """Parse ``dense:rerank:evidence`` tuples separated by commas.

    Example: ``"20:10:5,30:15:5,50:15:5"``.
    """
    raw_items = [item.strip() for item in spec.split(",") if item.strip()]
    if not raw_items:
        raise ValueError("At least one candidate config must be specified")

    configs: list[CandidateConfig] = []
    seen_names: set[str] = set()
    for item in raw_items:
        parts = [part.strip() for part in item.split(":")]
        if len(parts) != 3:
            raise ValueError(
                f"Expected dense:rerank:evidence format, got {item!r}"
            )
        try:
            dense_k, rerank_k, evidence_k = (int(part) for part in parts)
        except ValueError as error:
            raise ValueError(
                f"Config values must be integers, got {item!r}"
            ) from error
        name = f"dense{dense_k}_rerank{rerank_k}_ev{evidence_k}"
        if name in seen_names:
            raise ValueError(f"Duplicate candidate config: {name}")
        seen_names.add(name)
        configs.append(
            CandidateConfig(
                name=name,
                dense_top_k=dense_k,
                rerank_top_k=rerank_k,
                evidence_top_k=evidence_k,
                reranker_threshold=reranker_threshold,
            )
        )
    return configs


def sample_dev_stories(
    development_cases: Sequence[AITACase],
    *,
    held_out_ids: set[str],
    sample_size: int = 50,
    seed: int = 42,
) -> list[AITACase]:
    """Stratified seeded sample of development stories; strictly excludes Golden IDs.

    Balances across ``NTA``, ``YTA``, ``ESH``, ``NAH``, and ``DISPUTED`` so both
    consensus verdict-agreement and disputed-vs-consensus separation are measured.
    Order-independent with respect to ``development_cases``.
    """
    if type(sample_size) is not int or sample_size < 1:
        raise ValueError("sample_size must be a positive integer")

    by_id = {case.post_id: case for case in development_cases}
    if len(by_id) != len(development_cases):
        raise ValueError("development_cases contains duplicate post IDs")
    if set(by_id) & held_out_ids:
        raise ValueError("Development stories overlap the Golden candidate pool")
    if sample_size > len(by_id):
        raise ValueError(
            f"Requested {sample_size} development stories, only {len(by_id)} available"
        )

    rng = Random(seed)
    by_label: dict[str, list[AITACase]] = {label: [] for label in CONSENSUS_BUCKETS}
    for post_id in sorted(by_id):
        case = by_id[post_id]
        by_label[case.derived_fields.consensus_label].append(case)

    base_quota = sample_size // len(CONSENSUS_BUCKETS)
    extra = sample_size % len(CONSENSUS_BUCKETS)
    selected_ids: set[str] = set()
    selected: list[AITACase] = []

    for index, label in enumerate(CONSENSUS_BUCKETS):
        bucket = by_label[label]
        target = min(len(bucket), base_quota + (1 if index < extra else 0))
        if target > 0:
            chosen = rng.sample(bucket, target)
            selected.extend(chosen)
            selected_ids.update(case.post_id for case in chosen)

    if len(selected) < sample_size:
        remaining = [
            by_id[post_id]
            for post_id in sorted(by_id)
            if post_id not in selected_ids
        ]
        needed = sample_size - len(selected)
        selected.extend(rng.sample(remaining, needed))

    selected.sort(key=lambda case: case.post_id)
    if {case.post_id for case in selected} & held_out_ids:
        raise ValueError("Sampled stories overlap the Golden candidate pool")
    return selected


def evaluate_configs_from_pool(
    dense_hits: Sequence[DenseHit],
    rerank_scores: Mapping[str, float],
    configs: Sequence[CandidateConfig],
    *,
    comments_per_case: int = DEFAULT_COMMENTS_PER_CASE,
    comment_word_limit: int = DEFAULT_COMMENT_WORD_LIMIT,
) -> dict[str, RetrieveSimilarCasesOutput]:
    """Build contract-validated outputs for every config from one dense+rerank pass."""
    results: dict[str, RetrieveSimilarCasesOutput] = {}
    for cfg in configs:
        sliced_dense = dense_hits[: cfg.dense_top_k]
        reranked = [
            RerankedHit(
                post_id=hit.post_id,
                rerank_score=float(rerank_scores[hit.post_id]),
                dense_rank=rank,
                cosine_distance=hit.cosine_distance,
                case=hit.case,
            )
            for rank, hit in enumerate(sliced_dense, start=1)
        ]
        reranked.sort(key=lambda hit: (-hit.rerank_score, hit.dense_rank))
        reranked_top = reranked[: cfg.rerank_top_k]
        results[cfg.name] = build_retrieval_output(
            reranked_top,
            evidence_top_k=cfg.evidence_top_k,
            comments_per_case=comments_per_case,
            comment_word_limit=comment_word_limit,
            retry_performed=False,
        )
    return results


def summarize_config_row(
    query_case: AITACase,
    config_name: str,
    output: RetrieveSimilarCasesOutput,
) -> dict[str, Any]:
    """Serialize one query x config output without raw story text (IDs/metrics only)."""
    return {
        "query_post_id": query_case.post_id,
        "query_consensus_label": query_case.derived_fields.consensus_label,
        "query_top_verdict": query_case.derived_fields.top_verdict,
        "config_name": config_name,
        "neighbors_considered": output.neighbors_considered,
        "best_reranker_score": output.best_reranker_score,
        "retrieval_confidence": output.retrieval_confidence,
        "disputed_share": output.disputed_share,
        "retrieval_disagreement": output.retrieval_disagreement,
        "neighbor_verdict_distribution": output.neighbor_verdict_distribution,
        "retry_performed": output.retry_performed,
        "retrieved_cases": [
            {
                "rank": rank,
                "post_id": case.post_id,
                "reranker_score": case.reranker_score,
                "top_verdict": case.derived_fields.top_verdict,
                "consensus_label": case.derived_fields.consensus_label,
                "comment_ids": [comment.comment_id for comment in case.selected_comments],
            }
            for rank, case in enumerate(output.retrieved_cases, start=1)
        ],
    }


# Blinded two-annotator worksheet & key ---------------------------------------


def build_blinded_worksheet(
    query_cases: Mapping[str, AITACase],
    config_outputs_by_query: Mapping[str, Mapping[str, RetrieveSimilarCasesOutput]],
    *,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create a blinded annotator worksheet and private key over pooled top-5 pairs.

    Each unique ``(query_post_id, candidate_post_id)`` pair appearing in any
    candidate config's ``retrieved_cases`` appears once in shuffled order,
    hiding config names, ranks, scores, and verdict labels.
    """
    pooled: dict[tuple[str, str], dict[str, Any]] = {}
    for query_id in sorted(config_outputs_by_query):
        per_config = config_outputs_by_query[query_id]
        for config_name in sorted(per_config):
            output = per_config[config_name]
            for rank, evidence in enumerate(output.retrieved_cases, start=1):
                pair = (query_id, evidence.post_id)
                entry = pooled.setdefault(
                    pair,
                    {
                        "query_post_id": query_id,
                        "candidate_post_id": evidence.post_id,
                        "candidate_title": evidence.title,
                        "candidate_text": evidence.text,
                        "reranker_score": evidence.reranker_score,
                        "config_ranks": {},
                    },
                )
                entry["config_ranks"][config_name] = rank

    rng = Random(seed)
    ordered_query_ids = sorted(query_cases)
    rng.shuffle(ordered_query_ids)
    query_blind_ids = {
        post_id: f"Q-{index:03d}"
        for index, post_id in enumerate(ordered_query_ids, start=1)
    }

    pair_keys = sorted(pooled)
    rng.shuffle(pair_keys)

    worksheet_items: list[dict[str, Any]] = []
    key_items: dict[str, dict[str, Any]] = {}

    for index, pair in enumerate(pair_keys, start=1):
        entry = pooled[pair]
        query_id = entry["query_post_id"]
        query_case = query_cases[query_id]
        item_id = f"REL-{index:04d}"
        q_blind = query_blind_ids[query_id]
        c_blind = f"C-{index:04d}"

        worksheet_items.append(
            {
                "item_id": item_id,
                "query_blind_id": q_blind,
                "candidate_blind_id": c_blind,
                "query_title": query_case.title,
                "query_text": query_case.text,
                "candidate_title": entry["candidate_title"],
                "candidate_text": entry["candidate_text"],
                "allowed_labels": list(RELEVANCE_LABELS),
            }
        )
        key_items[item_id] = {
            "query_post_id": query_id,
            "query_blind_id": q_blind,
            "query_consensus_label": query_case.derived_fields.consensus_label,
            "candidate_post_id": entry["candidate_post_id"],
            "candidate_blind_id": c_blind,
            "reranker_score": entry["reranker_score"],
            "config_ranks": entry["config_ranks"],
        }

    worksheet = {
        "schema_version": "rag-stage1-blinded-worksheet-v1",
        "instructions": (
            "Label whether the candidate story describes a conflict similar to the "
            "query story using one of: relevant, partially_relevant, not_relevant. "
            "Annotate independently without discussing labels before locking files."
        ),
        "allowed_labels": list(RELEVANCE_LABELS),
        "n_queries": len(ordered_query_ids),
        "n_items": len(worksheet_items),
        "items": worksheet_items,
    }
    key = {
        "schema_version": "rag-stage1-blinded-key-v1",
        "seed": seed,
        "n_items": len(key_items),
        "items": key_items,
    }
    return worksheet, key


def write_blinded_packet(
    output_dir: Path,
    worksheet: Mapping[str, Any],
    key: Mapping[str, Any],
) -> dict[str, Path]:
    """Write blinded worksheet JSON, annotator CSV template, and private key JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    worksheet_path = output_dir / "blinded_worksheet.json"
    template_path = output_dir / "annotator_template.csv"
    key_path = output_dir / "blinded_key.json"

    worksheet_path.write_text(
        json.dumps(worksheet, indent=2) + "\n", encoding="utf-8"
    )
    key_path.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")

    with template_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "item_id",
                "query_blind_id",
                "candidate_blind_id",
                "relevance_label",
                "notes",
            ],
        )
        writer.writeheader()
        for item in worksheet["items"]:
            writer.writerow(
                {
                    "item_id": item["item_id"],
                    "query_blind_id": item["query_blind_id"],
                    "candidate_blind_id": item["candidate_blind_id"],
                    "relevance_label": "",
                    "notes": "",
                }
            )
    return {
        "blinded_worksheet": worksheet_path,
        "annotator_template": template_path,
        "blinded_key": key_path,
    }


def normalize_relevance_label(raw: str) -> RelevanceLabel:
    """Normalize and validate an annotator relevance label."""
    if not isinstance(raw, str):
        raise TypeError(f"Relevance label must be a string, got {type(raw).__name__}")
    key = " ".join(raw.strip().lower().split())
    label = _LABEL_ALIASES.get(key)
    if label is None:
        raise ValueError(
            f"Invalid relevance label {raw!r}; expected one of {list(RELEVANCE_LABELS)}"
        )
    return label


def validate_distinct_annotation_files(path_a: Path, path_b: Path) -> None:
    """Refuse identical file paths or byte/content-identical annotator files."""
    resolved_a = Path(path_a).resolve()
    resolved_b = Path(path_b).resolve()
    if resolved_a == resolved_b:
        raise ValueError(
            "Annotator A and Annotator B must be distinct files "
            f"(both resolved to {resolved_a})"
        )
    text_a = (
        resolved_a.read_text(encoding="utf-8-sig")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .strip()
    )
    text_b = (
        resolved_b.read_text(encoding="utf-8-sig")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .strip()
    )
    if sha256(text_a.encode("utf-8")).hexdigest() == sha256(
        text_b.encode("utf-8")
    ).hexdigest():
        raise ValueError(
            "Annotator A and Annotator B files have identical contents; "
            "two independent annotator files are required."
        )


def load_relevance_labels(
    path: Path,
    *,
    expected_item_ids: set[str] | None = None,
    blinded_key: Mapping[str, Any] | None = None,
) -> dict[str, RelevanceLabel]:
    """Load and validate an annotator CSV or JSON label file against ``blinded_key``."""
    key_items: Mapping[str, Mapping[str, Any]] | None = None
    if blinded_key is not None:
        raw_items = blinded_key.get("items")
        if not isinstance(raw_items, Mapping) or not raw_items:
            raise ValueError("blinded_key must contain a non-empty 'items' mapping")
        key_items = raw_items
        key_item_ids = set(key_items)
        if expected_item_ids is None:
            expected_item_ids = key_item_ids
        elif expected_item_ids != key_item_ids:
            raise ValueError("expected_item_ids does not match blinded_key items")
    elif expected_item_ids is None:
        raise ValueError("Either expected_item_ids or blinded_key must be provided")

    suffix = path.suffix.lower()
    raw_records: list[tuple[str, str, str | None, str | None]] = []

    if suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"item_id", "relevance_label"} <= set(
                reader.fieldnames
            ):
                raise ValueError(
                    f"CSV {path} must contain 'item_id' and 'relevance_label' columns"
                )
            has_q_blind = "query_blind_id" in reader.fieldnames
            has_c_blind = "candidate_blind_id" in reader.fieldnames
            for row_num, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(
                        f"Malformed CSV row {row_num} in {path}: unexpected extra columns"
                    )
                if row["item_id"] is None or row["relevance_label"] is None:
                    raise ValueError(
                        f"Malformed CSV row {row_num} in {path}: missing required column value"
                    )
                q_blind = (
                    "" if row["query_blind_id"] is None else str(row["query_blind_id"]).strip()
                ) if has_q_blind else None
                c_blind = (
                    "" if row["candidate_blind_id"] is None else str(row["candidate_blind_id"]).strip()
                ) if has_c_blind else None
                raw_records.append(
                    (
                        str(row["item_id"]).strip(),
                        str(row["relevance_label"]),
                        q_blind,
                        c_blind,
                    )
                )
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "items" in payload:
            entries = payload["items"]
        elif isinstance(payload, dict) and "labels" in payload:
            entries = payload["labels"]
        elif isinstance(payload, dict):
            entries = [
                {"item_id": key, "relevance_label": value}
                for key, value in payload.items()
            ]
        elif isinstance(payload, list):
            entries = payload
        else:
            raise ValueError(f"Unsupported JSON label structure in {path}")
        for entry in entries:
            if not isinstance(entry, Mapping) or "item_id" not in entry:
                raise ValueError(f"Invalid label entry in {path}: {entry!r}")
            if "relevance_label" in entry:
                label_value = entry["relevance_label"]
            elif "label" in entry:
                label_value = entry["label"]
            else:
                raise ValueError(f"Missing relevance_label in {path}: {entry!r}")
            if not isinstance(label_value, str):
                raise TypeError(
                    f"Invalid relevance label {label_value!r} in {path}; expected a string"
                )
            q_blind = (
                "" if entry["query_blind_id"] is None else str(entry["query_blind_id"]).strip()
            ) if "query_blind_id" in entry else None
            c_blind = (
                "" if entry["candidate_blind_id"] is None else str(entry["candidate_blind_id"]).strip()
            ) if "candidate_blind_id" in entry else None
            raw_records.append(
                (str(entry["item_id"]).strip(), label_value, q_blind, c_blind)
            )
    else:
        raise ValueError(f"Unsupported label file format {path.suffix!r} (use .csv or .json)")

    labels: dict[str, RelevanceLabel] = {}
    blind_ids_seen: dict[str, tuple[str | None, str | None]] = {}
    for item_id, raw_label, q_blind, c_blind in raw_records:
        if not item_id:
            raise ValueError(f"Blank item_id in {path}")
        if item_id in labels:
            raise ValueError(f"Duplicate item_id {item_id!r} in {path}")
        labels[item_id] = normalize_relevance_label(raw_label)
        blind_ids_seen[item_id] = (q_blind, c_blind)

    unknown = set(labels) - expected_item_ids
    if unknown:
        raise ValueError(
            f"{path} contains {len(unknown)} unknown item_id(s), e.g. {min(unknown)!r}"
        )
    missing = expected_item_ids - set(labels)
    if missing:
        raise ValueError(
            f"{path} is missing {len(missing)} item_id(s), e.g. {min(missing)!r}"
        )

    if key_items is not None:
        for item_id, (q_blind, c_blind) in blind_ids_seen.items():
            key_entry = key_items[item_id]
            if q_blind is not None and "query_blind_id" in key_entry:
                expected_q = str(key_entry["query_blind_id"])
                if q_blind != expected_q:
                    raise ValueError(
                        f"{path} has mismatched query_blind_id for {item_id!r}: "
                        f"got {q_blind!r}, expected {expected_q!r}"
                    )
            if c_blind is not None and "candidate_blind_id" in key_entry:
                expected_c = str(key_entry["candidate_blind_id"])
                if c_blind != expected_c:
                    raise ValueError(
                        f"{path} has mismatched candidate_blind_id for {item_id!r}: "
                        f"got {c_blind!r}, expected {expected_c!r}"
                    )

    return labels


# Metrics: agreement, Precision@5, verdict agreement, disagreement separation -


def compute_relevance_agreement(
    labels_a: Mapping[str, RelevanceLabel],
    labels_b: Mapping[str, RelevanceLabel],
) -> dict[str, Any]:
    """Percentage agreement and Cohen's kappa (3-class, strict binary, lenient binary)."""
    if set(labels_a) != set(labels_b):
        raise ValueError("Annotator label sets must contain identical item IDs")
    item_ids = sorted(labels_a)
    n = len(item_ids)
    if n == 0:
        raise ValueError("Cannot compute agreement on zero items")

    seq_a = [labels_a[item_id] for item_id in item_ids]
    seq_b = [labels_b[item_id] for item_id in item_ids]

    pct_3 = sum(a == b for a, b in zip(seq_a, seq_b, strict=True)) / n
    kappa_3, note_3 = cohens_kappa(seq_a, seq_b)

    strict_a = ["relevant" if label == "relevant" else "other" for label in seq_a]
    strict_b = ["relevant" if label == "relevant" else "other" for label in seq_b]
    pct_strict = sum(a == b for a, b in zip(strict_a, strict_b, strict=True)) / n
    kappa_strict, note_strict = cohens_kappa(strict_a, strict_b)

    lenient_a = [
        "relevant_or_partial" if label != "not_relevant" else "not_relevant"
        for label in seq_a
    ]
    lenient_b = [
        "relevant_or_partial" if label != "not_relevant" else "not_relevant"
        for label in seq_b
    ]
    pct_lenient = sum(a == b for a, b in zip(lenient_a, lenient_b, strict=True)) / n
    kappa_lenient, note_lenient = cohens_kappa(lenient_a, lenient_b)

    matrix: dict[str, dict[str, int]] = {
        label_a: {label_b: 0 for label_b in RELEVANCE_LABELS}
        for label_a in RELEVANCE_LABELS
    }
    for a, b in zip(seq_a, seq_b, strict=True):
        matrix[a][b] += 1

    return {
        "n_items": n,
        "three_class": {
            "percent_agreement": pct_3,
            "cohens_kappa": kappa_3,
            "kappa_note": note_3,
        },
        "strict_binary": {
            "percent_agreement": pct_strict,
            "cohens_kappa": kappa_strict,
            "kappa_note": note_strict,
        },
        "lenient_binary": {
            "percent_agreement": pct_lenient,
            "cohens_kappa": kappa_lenient,
            "kappa_note": note_lenient,
        },
        "confusion_matrix": matrix,
        "disagreement_item_ids": [
            item_id for item_id in item_ids if labels_a[item_id] != labels_b[item_id]
        ],
    }


def _pair_to_item_id(blinded_key: Mapping[str, Any]) -> dict[tuple[str, str], str]:
    items = blinded_key.get("items")
    if not isinstance(items, Mapping):
        raise TypeError("blinded_key must contain an 'items' mapping")
    declared_n = blinded_key.get("n_items")
    if declared_n is not None and declared_n != len(items):
        raise ValueError(
            f"blinded_key n_items ({declared_n}) does not match item count ({len(items)})"
        )
    lookup: dict[tuple[str, str], str] = {}
    for item_id, entry in items.items():
        if (
            not isinstance(entry, Mapping)
            or "query_post_id" not in entry
            or "candidate_post_id" not in entry
        ):
            raise ValueError(f"Invalid blinded_key entry for {item_id!r}")
        pair = (str(entry["query_post_id"]), str(entry["candidate_post_id"]))
        if pair in lookup:
            raise ValueError(
                f"blinded_key contains duplicate pair {pair!r} "
                f"({lookup[pair]!r} and {item_id!r})"
            )
        lookup[pair] = str(item_id)
    return lookup


def compute_precision_at_k(
    rows: Sequence[Mapping[str, Any]],
    blinded_key: Mapping[str, Any],
    labels: Mapping[str, RelevanceLabel],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Compute strict and lenient Precision@k for one config's rows."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not rows:
        return {"n_queries": 0, "k": k, "strict_precision_at_k": None, "lenient_precision_at_k": None}

    pair_lookup = _pair_to_item_id(blinded_key)
    strict_scores: list[float] = []
    lenient_scores: list[float] = []

    for row in rows:
        query_id = row["query_post_id"]
        cases = row["retrieved_cases"][:k]
        strict_hits = 0
        lenient_hits = 0
        for case in cases:
            item_id = pair_lookup[(query_id, case["post_id"])]
            label = labels[item_id]
            if label == "relevant":
                strict_hits += 1
                lenient_hits += 1
            elif label == "partially_relevant":
                lenient_hits += 1
        strict_scores.append(strict_hits / k)
        lenient_scores.append(lenient_hits / k)

    return {
        "n_queries": len(rows),
        "k": k,
        "strict_precision_at_k": sum(strict_scores) / len(strict_scores),
        "lenient_precision_at_k": sum(lenient_scores) / len(lenient_scores),
    }


def compute_verdict_agreement(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Consensus verdict-agreement diagnostic (excludes DISPUTED stories).

    Compares the top class of ``neighbor_verdict_distribution`` (canonical
    ``VERDICTS`` tie-break) against the development story's consensus label.
    """
    n_disputed = 0
    n_missing_dist = 0
    n_evaluated = 0
    matches = 0
    per_verdict_total: Counter[str] = Counter()
    per_verdict_correct: Counter[str] = Counter()

    for row in rows:
        ref = row["query_consensus_label"]
        if ref == "DISPUTED" or ref not in VERDICTS:
            n_disputed += 1
            continue
        dist = row.get("neighbor_verdict_distribution")
        if dist is None:
            n_missing_dist += 1
            continue
        top_neighbor = max(VERDICTS, key=lambda verdict: dist[verdict])
        n_evaluated += 1
        per_verdict_total[ref] += 1
        if top_neighbor == ref:
            matches += 1
            per_verdict_correct[ref] += 1

    return {
        "n_consensus_evaluated": n_evaluated,
        "n_excluded_disputed": n_disputed,
        "n_excluded_missing_distribution": n_missing_dist,
        "matches": matches,
        "verdict_agreement_rate": (matches / n_evaluated) if n_evaluated else None,
        "per_verdict": {
            verdict: {
                "total": per_verdict_total[verdict],
                "matches": per_verdict_correct[verdict],
                "agreement_rate": (
                    per_verdict_correct[verdict] / per_verdict_total[verdict]
                    if per_verdict_total[verdict]
                    else None
                ),
            }
            for verdict in VERDICTS
        },
    }


def _roc_auc(positives: Sequence[float], negatives: Sequence[float]) -> float | None:
    """Exact Mann-Whitney U ROC-AUC for ``positives > negatives``."""
    if not positives or not negatives:
        return None
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _signal_summary(
    disputed_values: Sequence[float],
    consensus_values: Sequence[float],
) -> dict[str, Any]:
    disputed_mean = (
        sum(disputed_values) / len(disputed_values) if disputed_values else None
    )
    consensus_mean = (
        sum(consensus_values) / len(consensus_values) if consensus_values else None
    )
    return {
        "disputed_count": len(disputed_values),
        "consensus_count": len(consensus_values),
        "disputed_mean": disputed_mean,
        "disputed_median": percentile(disputed_values, 50) if disputed_values else None,
        "consensus_mean": consensus_mean,
        "consensus_median": percentile(consensus_values, 50) if consensus_values else None,
        "mean_difference": (
            disputed_mean - consensus_mean
            if disputed_mean is not None and consensus_mean is not None
            else None
        ),
        "roc_auc": _roc_auc(disputed_values, consensus_values),
    }


def compute_disagreement_separation(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare ``retrieval_disagreement`` and ``disputed_share`` on disputed vs consensus."""
    disputed_entropy: list[float] = []
    consensus_entropy: list[float] = []
    disputed_share_disp: list[float] = []
    disputed_share_cons: list[float] = []

    for row in rows:
        is_disputed = row["query_consensus_label"] == "DISPUTED"
        entropy = row.get("retrieval_disagreement")
        share = row.get("disputed_share")
        if entropy is not None:
            (disputed_entropy if is_disputed else consensus_entropy).append(float(entropy))
        if share is not None:
            (disputed_share_disp if is_disputed else disputed_share_cons).append(
                float(share)
            )

    return {
        "retrieval_disagreement": _signal_summary(disputed_entropy, consensus_entropy),
        "disputed_share": _signal_summary(disputed_share_disp, disputed_share_cons),
    }


# Threshold sweeps & recommendations ------------------------------------------


def _binary_classification_metrics(
    scores: Sequence[float],
    positives: Sequence[bool],
    threshold: float,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for score, is_pos in zip(scores, positives, strict=True):
        predicted = score >= threshold
        if predicted and is_pos:
            tp += 1
        elif predicted and not is_pos:
            fp += 1
        elif not predicted and is_pos:
            fn += 1
        else:
            tn += 1
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * tpr / (precision + tpr)) if (precision + tpr) else 0.0
    return {
        "threshold": round(threshold, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "youden_j": tpr - fpr,
    }


def recommend_disagreement_threshold(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric_field: str = "retrieval_disagreement",
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Sweep ``metric_field`` thresholds to separate DISPUTED from consensus stories."""
    scored_rows = [row for row in rows if row.get(metric_field) is not None]
    scores = [float(row[metric_field]) for row in scored_rows]
    positives = [row["query_consensus_label"] == "DISPUTED" for row in scored_rows]

    if not any(positives) or all(positives):
        return {
            "metric_field": metric_field,
            "recommended_threshold": None,
            "note": "Need both DISPUTED and consensus stories to recommend a threshold",
            "sweep": [],
        }

    grid = (
        list(thresholds)
        if thresholds is not None
        else [round(0.10 + 0.05 * step, 2) for step in range(18)]
    )
    if not grid:
        raise ValueError("thresholds must not be empty")
    sweep = [_binary_classification_metrics(scores, positives, t) for t in grid]
    best = max(sweep, key=lambda item: (item["youden_j"], item["f1"], -item["fpr"]))
    return {
        "metric_field": metric_field,
        "recommended_threshold": best["threshold"],
        "selection_criterion": "maximize Youden's J (TPR - FPR), tie-break by F1 then lower FPR",
        "best_metrics": best,
        "sweep": sweep,
    }


def recommend_rerank_retry_threshold(
    rows: Sequence[Mapping[str, Any]],
    blinded_key: Mapping[str, Any],
    labels: Mapping[str, RelevanceLabel],
    *,
    mode: Literal["lenient", "strict"] = "lenient",
    thresholds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Sweep ``rerank_retry_threshold`` against human relevance labels & query trigger rate.

    Note: this is a preliminary single-pass diagnostic over initial retrieval
    scores and does not execute the deterministic retry pass or measure
    post-retry improvement. Validate the chosen threshold against the full retry
    workflow with :func:`evaluate_retry_workflow`.
    """
    pair_lookup = _pair_to_item_id(blinded_key)
    pair_scores: list[float] = []
    pair_positives: list[bool] = []
    best_query_scores: list[float] = []

    for row in rows:
        query_id = row["query_post_id"]
        best_query_scores.append(float(row["best_reranker_score"]))
        for case in row["retrieved_cases"]:
            item_id = pair_lookup[(query_id, case["post_id"])]
            label = labels[item_id]
            is_rel = (
                label == "relevant"
                if mode == "strict"
                else label in ("relevant", "partially_relevant")
            )
            pair_scores.append(float(case["reranker_score"]))
            pair_positives.append(is_rel)

    if not pair_scores or not any(pair_positives) or all(pair_positives):
        return {
            "mode": mode,
            "recommended_threshold": None,
            "note": "Need both relevant and non-relevant labeled pairs to recommend a threshold",
            "limitation": RETRY_SWEEP_LIMITATION,
            "sweep": [],
        }

    grid = (
        list(thresholds)
        if thresholds is not None
        else [round(0.10 + 0.05 * step, 2) for step in range(17)]
    )
    if not grid:
        raise ValueError("thresholds must not be empty")
    sweep: list[dict[str, Any]] = []
    for threshold in grid:
        metrics = _binary_classification_metrics(pair_scores, pair_positives, threshold)
        retry_count = sum(score < threshold for score in best_query_scores)
        metrics["query_retry_trigger_count"] = retry_count
        metrics["query_retry_trigger_rate"] = (
            retry_count / len(best_query_scores) if best_query_scores else 0.0
        )
        sweep.append(metrics)

    best = max(
        sweep,
        key=lambda item: (
            item["youden_j"],
            item["f1"],
            -abs(item["threshold"] - 0.5),
        ),
    )
    return {
        "mode": mode,
        "recommended_threshold": best["threshold"],
        "selection_criterion": (
            f"maximize Youden's J on {mode} relevance, tie-break by F1 then proximity to 0.5"
        ),
        "limitation": RETRY_SWEEP_LIMITATION,
        "best_metrics": best,
        "sweep": sweep,
    }


def evaluate_retry_workflow(
    requests: Sequence[RetrieveSimilarCasesInput | Mapping[str, Any]],
    thresholds: Sequence[float],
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
    query_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate candidate ``rerank_retry_threshold`` values on the full retry workflow.

    Unlike :func:`recommend_rerank_retry_threshold` (which only sweeps single-pass
    initial reranker scores), this helper runs :func:`retrieve_similar_cases`
    without retry and with retry enabled at each candidate threshold so actual
    post-retry score, confidence, tie-selection, evidence-set, and non-degradation
    behavior are measured end to end. Output contains IDs and metrics only (no
    raw story text).
    """
    if not requests:
        raise ValueError("requests must not be empty")
    if not thresholds:
        raise ValueError("thresholds must not be empty")

    clean_thresholds: list[float] = []
    for raw_t in thresholds:
        if isinstance(raw_t, bool):
            raise TypeError(f"Threshold must be a float in [0.0, 1.0], got {raw_t!r}")
        t = float(raw_t)
        if not math.isfinite(t) or not 0.0 <= t <= 1.0:
            raise ValueError(f"Threshold must be in [0.0, 1.0], got {t}")
        clean_thresholds.append(t)

    if query_ids is not None:
        if len(query_ids) != len(requests):
            raise ValueError("query_ids length must match requests length")
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("query_ids must be unique")
        resolved_ids = [str(qid) for qid in query_ids]
    else:
        resolved_ids = [f"Q-{idx:03d}" for idx in range(1, len(requests) + 1)]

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

    validated_requests: list[RetrieveSimilarCasesInput] = [
        _validate_input(req, default_parameters=active_config.to_parameters())
        for req in requests
    ]

    # Single-pass baseline (structured retry fields cleared so retry cannot fire).
    baselines: list[RetrieveSimilarCasesOutput] = []
    has_structured_retry: list[bool] = []
    for req in validated_requests:
        retry_query = build_retry_query(req.relationship, req.trigger, req.actions)
        usable_retry = (
            retry_query is not None
            and retry_query.strip().lower() != req.neutralized_scenario.strip().lower()
        )
        has_structured_retry.append(usable_retry)
        baseline_req = req.model_copy(
            update={"relationship": None, "trigger": None, "actions": []}
        )
        baselines.append(
            _execute_retrieval(
                baseline_req,
                index=index,
                get_case=get_case,
                score_pairs=score_pairs,
                embedder=embedder,
                embed_query=embed_query,
                cap_text=cap_text,
                config=active_config,
                comments_per_case=resolved_comments_per_case,
                comment_word_limit=resolved_comment_word_limit,
            ).output
        )

    n_queries = len(validated_requests)
    n_structured = sum(has_structured_retry)
    threshold_reports: list[dict[str, Any]] = []

    for threshold in clean_thresholds:
        per_query: list[dict[str, Any]] = []
        triggered_count = 0
        improved_count = 0
        tied_selected_count = 0
        kept_initial_count = 0
        degraded_count = 0
        evidence_changed_count = 0

        best_before_all: list[float] = []
        best_after_all: list[float] = []
        conf_before_all: list[float] = []
        conf_after_all: list[float] = []
        best_delta_triggered: list[float] = []
        conf_delta_triggered: list[float] = []

        for qid, req, base, usable in zip(
            resolved_ids, validated_requests, baselines, has_structured_retry, strict=True
        ):
            retry_req = req.model_copy(
                update={
                    "parameters": req.parameters.model_copy(
                        update={"reranker_threshold": threshold}
                    )
                }
            )
            trace = _execute_retrieval(
                retry_req,
                index=index,
                get_case=get_case,
                score_pairs=score_pairs,
                embedder=embedder,
                embed_query=embed_query,
                cap_text=cap_text,
                config=active_config,
                comments_per_case=resolved_comments_per_case,
                comment_word_limit=resolved_comment_word_limit,
            )
            out = trace.output

            before_rank = (
                len(base.retrieved_cases) > 0,
                base.best_reranker_score,
                base.retrieval_confidence,
            )
            after_rank = (
                len(out.retrieved_cases) > 0,
                out.best_reranker_score,
                out.retrieval_confidence,
            )
            triggered = out.retry_performed
            selected_attempt = trace.selected_attempt
            improved = triggered and selected_attempt == "retry" and after_rank > before_rank
            tied_selected = (
                triggered and selected_attempt == "retry" and after_rank == before_rank
            )
            kept_initial = triggered and selected_attempt == "initial"
            degraded = after_rank < before_rank
            evidence_changed = triggered and (
                [c.post_id for c in out.retrieved_cases]
                != [c.post_id for c in base.retrieved_cases]
            )
            best_delta = out.best_reranker_score - base.best_reranker_score
            conf_delta = out.retrieval_confidence - base.retrieval_confidence

            best_before_all.append(base.best_reranker_score)
            best_after_all.append(out.best_reranker_score)
            conf_before_all.append(base.retrieval_confidence)
            conf_after_all.append(out.retrieval_confidence)

            if triggered:
                triggered_count += 1
                best_delta_triggered.append(best_delta)
                conf_delta_triggered.append(conf_delta)
                if improved:
                    improved_count += 1
                elif tied_selected:
                    tied_selected_count += 1
                else:
                    kept_initial_count += 1
                if evidence_changed:
                    evidence_changed_count += 1
            if degraded:
                degraded_count += 1

            per_query.append(
                {
                    "query_id": qid,
                    "has_structured_retry_query": usable,
                    "retry_performed": triggered,
                    "selected_attempt": selected_attempt,
                    "improved": improved,
                    "tied_selected": tied_selected,
                    "kept_initial": kept_initial,
                    "degraded": degraded,
                    "evidence_changed": evidence_changed,
                    "best_score_before": base.best_reranker_score,
                    "best_score_after": out.best_reranker_score,
                    "best_score_delta": best_delta,
                    "confidence_before": base.retrieval_confidence,
                    "confidence_after": out.retrieval_confidence,
                    "confidence_delta": conf_delta,
                }
            )

        mean_best_before = sum(best_before_all) / n_queries
        mean_best_after = sum(best_after_all) / n_queries
        mean_conf_before = sum(conf_before_all) / n_queries
        mean_conf_after = sum(conf_after_all) / n_queries

        threshold_reports.append(
            {
                "threshold": threshold,
                "n_queries": n_queries,
                "n_structured_queries": n_structured,
                "retry_triggered_count": triggered_count,
                "retry_trigger_rate": triggered_count / n_queries,
                "retry_improved_count": improved_count,
                "retry_improved_rate_among_triggered": (
                    improved_count / triggered_count if triggered_count else None
                ),
                "retry_tied_selected_count": tied_selected_count,
                "retry_kept_initial_count": kept_initial_count,
                "degraded_count": degraded_count,
                "evidence_changed_count": evidence_changed_count,
                "mean_best_score_before": mean_best_before,
                "mean_best_score_after": mean_best_after,
                "mean_best_score_delta_all": mean_best_after - mean_best_before,
                "mean_best_score_delta_triggered": (
                    sum(best_delta_triggered) / triggered_count
                    if triggered_count
                    else None
                ),
                "mean_confidence_before": mean_conf_before,
                "mean_confidence_after": mean_conf_after,
                "mean_confidence_delta_all": mean_conf_after - mean_conf_before,
                "mean_confidence_delta_triggered": (
                    sum(conf_delta_triggered) / triggered_count
                    if triggered_count
                    else None
                ),
                "per_query": per_query,
            }
        )

    return {
        "n_queries": n_queries,
        "n_structured_queries": n_structured,
        "thresholds": threshold_reports,
    }


def validate_stage1_inputs(
    per_config_rows: Sequence[Mapping[str, Any]],
    blinded_key: Mapping[str, Any],
    labels_a: Mapping[str, RelevanceLabel],
    labels_b: Mapping[str, RelevanceLabel],
    *,
    adjudicated_labels: Mapping[str, RelevanceLabel] | None = None,
    configs_metadata: Sequence[Mapping[str, Any]] | None = None,
    expected_sample_size: int | None = None,
    expected_label_counts: Mapping[str, int] | None = None,
    run_report: Mapping[str, Any] | None = None,
) -> dict[str, list[Mapping[str, Any]]]:
    """Verify completeness and cross-file integrity of Stage 1 scoring inputs."""
    if not per_config_rows:
        raise ValueError("per_config_results is empty; cannot score incomplete evaluation")

    pair_lookup = _pair_to_item_id(blinded_key)
    key_items = blinded_key["items"]
    if not key_items:
        raise ValueError("blinded_key contains zero items")

    expected_item_ids = set(key_items)
    if set(labels_a) != expected_item_ids:
        raise ValueError("Annotator A labels do not match blinded_key item IDs")
    if set(labels_b) != expected_item_ids:
        raise ValueError("Annotator B labels do not match blinded_key item IDs")
    if adjudicated_labels is not None and set(adjudicated_labels) != expected_item_ids:
        raise ValueError("Adjudicated labels do not match blinded_key item IDs")

    required_row_fields = {
        "config_name",
        "query_post_id",
        "query_consensus_label",
        "best_reranker_score",
        "retrieved_cases",
    }

    by_config: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    seen_config_queries: set[tuple[str, str]] = set()
    query_labels: dict[str, str] = {}
    observed_pairs: set[tuple[str, str]] = set()
    observed_ranks: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)

    for row_index, row in enumerate(per_config_rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"per_config_results row {row_index} must be a JSON object")
        missing_fields = required_row_fields - set(row)
        if missing_fields:
            raise ValueError(
                f"per_config_results row {row_index} is missing required field(s): "
                f"{sorted(missing_fields)}"
            )
        config_name = str(row["config_name"]).strip()
        query_id = str(row["query_post_id"]).strip()
        if not config_name or not query_id:
            raise ValueError(
                f"per_config_results row {row_index} has blank config_name or query_post_id"
            )
        cq_key = (config_name, query_id)
        if cq_key in seen_config_queries:
            raise ValueError(
                f"Duplicate per_config_results row for config {config_name!r}, "
                f"query {query_id!r}"
            )
        seen_config_queries.add(cq_key)

        label = str(row["query_consensus_label"])
        previous_label = query_labels.get(query_id)
        if previous_label is not None and previous_label != label:
            raise ValueError(
                f"Inconsistent query_consensus_label for {query_id!r}: "
                f"{previous_label!r} vs {label!r}"
            )
        query_labels[query_id] = label

        cases = row["retrieved_cases"]
        if not isinstance(cases, list):
            raise TypeError(
                f"retrieved_cases must be a list for config {config_name!r}, "
                f"query {query_id!r}"
            )
        seen_candidates: set[str] = set()
        for rank, case in enumerate(cases, start=1):
            if (
                not isinstance(case, Mapping)
                or "post_id" not in case
                or "reranker_score" not in case
            ):
                raise ValueError(
                    f"Invalid retrieved_cases entry for config {config_name!r}, "
                    f"query {query_id!r}"
                )
            cand_id = str(case["post_id"])
            if cand_id in seen_candidates:
                raise ValueError(
                    f"Duplicate candidate {cand_id!r} in retrieved_cases for "
                    f"config {config_name!r}, query {query_id!r}"
                )
            seen_candidates.add(cand_id)
            pair = (query_id, cand_id)
            observed_pairs.add(pair)
            observed_ranks[pair][config_name] = rank

        by_config[config_name].append(row)

    if configs_metadata is not None:
        if not configs_metadata:
            raise ValueError("candidate_configs metadata must not be empty")
        expected_configs = [str(cfg["name"]) for cfg in configs_metadata]
        if len(expected_configs) != len(set(expected_configs)):
            raise ValueError("candidate_configs metadata contains duplicate config names")
        expected_config_set = set(expected_configs)
        actual_config_set = set(by_config)
        missing_configs = expected_config_set - actual_config_set
        if missing_configs:
            raise ValueError(
                f"Incomplete per_config_results: missing config(s) {sorted(missing_configs)}"
            )
        unexpected_configs = actual_config_set - expected_config_set
        if unexpected_configs:
            raise ValueError(
                f"Mismatched per_config_results: unexpected config(s) {sorted(unexpected_configs)}"
            )

    sorted_configs = sorted(by_config)
    canonical_queries = {str(row["query_post_id"]) for row in by_config[sorted_configs[0]]}
    for config_name in sorted_configs[1:]:
        config_queries = {str(row["query_post_id"]) for row in by_config[config_name]}
        if config_queries != canonical_queries:
            raise ValueError(
                f"Incomplete or mismatched per_config_results: config {config_name!r} "
                f"has {len(config_queries)} queries vs {len(canonical_queries)} in "
                f"{sorted_configs[0]!r}"
            )

    if expected_sample_size is not None:
        if type(expected_sample_size) is not int or expected_sample_size < 1:
            raise ValueError("expected_sample_size must be a positive integer")
        if len(canonical_queries) != expected_sample_size:
            raise ValueError(
                f"Incomplete per_config_results: found {len(canonical_queries)} unique "
                f"queries per config, expected sample_size={expected_sample_size}"
            )

    if expected_label_counts is not None:
        declared_nonzero = {
            str(label): int(count)
            for label, count in expected_label_counts.items()
            if int(count) != 0
        }
        if any(count < 0 for count in declared_nonzero.values()):
            raise ValueError("sample_label_counts cannot contain negative values")
        actual_counts = dict(Counter(query_labels.values()))
        if declared_nonzero != actual_counts:
            raise ValueError(
                "sample_label_counts does not match per_config_results queries: "
                f"expected {declared_nonzero}, got {actual_counts}"
            )

    key_pairs = set(pair_lookup)
    missing_from_key = observed_pairs - key_pairs
    if missing_from_key:
        sample_pair = min(missing_from_key)
        raise ValueError(
            f"per_config_results contains {len(missing_from_key)} pair(s) missing from "
            f"blinded_key, e.g. {sample_pair!r}"
        )
    missing_from_rows = key_pairs - observed_pairs
    if missing_from_rows:
        sample_pair = min(missing_from_rows)
        raise ValueError(
            f"blinded_key contains {len(missing_from_rows)} pair(s) absent from "
            f"per_config_results (incomplete results or mismatched key), e.g. {sample_pair!r}"
        )

    for item_id, entry in key_items.items():
        if "config_ranks" in entry:
            pair = (str(entry["query_post_id"]), str(entry["candidate_post_id"]))
            expected_ranks = {
                str(cfg_name): int(rank)
                for cfg_name, rank in entry["config_ranks"].items()
            }
            if expected_ranks != observed_ranks[pair]:
                raise ValueError(
                    f"blinded_key config_ranks mismatch for {item_id!r}: "
                    f"key has {expected_ranks}, per_config_results has {observed_ranks[pair]}"
                )

    if run_report is not None:
        if run_report.get("golden_data_used") is not False:
            raise ValueError(
                "Refusing Stage 1 scoring: stage1_run_report.json must record "
                "golden_data_used=False"
            )
        ws_summary = run_report.get("blinded_worksheet_summary")
        if isinstance(ws_summary, Mapping):
            ws_pairs = ws_summary.get("n_unique_pairs")
            if ws_pairs is not None and int(ws_pairs) != len(key_items):
                raise ValueError(
                    f"Mismatched blinded_key: stage1_run_report.json expects "
                    f"{ws_pairs} unique pairs, blinded_key has {len(key_items)}"
                )
            ws_queries = ws_summary.get("n_queries")
            if ws_queries is not None and int(ws_queries) != len(canonical_queries):
                raise ValueError(
                    f"Incomplete per_config_results: stage1_run_report.json expects "
                    f"{ws_queries} queries, found {len(canonical_queries)}"
                )

    return by_config


def score_stage1_evaluation(
    per_config_rows: Sequence[Mapping[str, Any]],
    blinded_key: Mapping[str, Any],
    labels_a: Mapping[str, RelevanceLabel],
    labels_b: Mapping[str, RelevanceLabel],
    *,
    adjudicated_labels: Mapping[str, RelevanceLabel] | None = None,
    configs_metadata: Sequence[Mapping[str, Any]] | None = None,
    expected_sample_size: int | None = None,
    expected_label_counts: Mapping[str, int] | None = None,
    run_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute the full Stage 1 evaluation report across all candidate configs."""
    by_config = validate_stage1_inputs(
        per_config_rows,
        blinded_key,
        labels_a,
        labels_b,
        adjudicated_labels=adjudicated_labels,
        configs_metadata=configs_metadata,
        expected_sample_size=expected_sample_size,
        expected_label_counts=expected_label_counts,
        run_report=run_report,
    )
    agreement = compute_relevance_agreement(labels_a, labels_b)

    evidence_k_by_config: dict[str, int] = {}
    if configs_metadata:
        for cfg in configs_metadata:
            evidence_k_by_config[str(cfg["name"])] = int(cfg.get("evidence_top_k", 5))

    # Pair midpoint label map when adjudicated labels are not supplied:
    # exact agreements keep their label; any disagreement maps to partially_relevant.
    consensus_labels: dict[str, RelevanceLabel] = {
        item_id: (
            labels_a[item_id]
            if labels_a[item_id] == labels_b[item_id]
            else "partially_relevant"
        )
        for item_id in sorted(labels_a)
    }

    threshold_label_source = (
        "adjudicated" if adjudicated_labels is not None else "pair_midpoint_consensus"
    )
    labels_for_threshold = (
        adjudicated_labels if adjudicated_labels is not None else consensus_labels
    )

    per_config_report: dict[str, Any] = {}
    for config_name in sorted(by_config):
        rows = by_config[config_name]
        k = evidence_k_by_config.get(config_name, 5)
        p_a = compute_precision_at_k(rows, blinded_key, labels_a, k=k)
        p_b = compute_precision_at_k(rows, blinded_key, labels_b, k=k)

        precision_section: dict[str, Any] = {
            "annotator_a": p_a,
            "annotator_b": p_b,
            "mean_across_annotators": {
                "k": k,
                "strict_precision_at_k": (
                    (p_a["strict_precision_at_k"] + p_b["strict_precision_at_k"]) / 2
                    if p_a["strict_precision_at_k"] is not None
                    and p_b["strict_precision_at_k"] is not None
                    else None
                ),
                "lenient_precision_at_k": (
                    (p_a["lenient_precision_at_k"] + p_b["lenient_precision_at_k"]) / 2
                    if p_a["lenient_precision_at_k"] is not None
                    and p_b["lenient_precision_at_k"] is not None
                    else None
                ),
            },
        }
        if adjudicated_labels is not None:
            precision_section["adjudicated"] = compute_precision_at_k(
                rows, blinded_key, adjudicated_labels, k=k
            )

        best_scores = [float(row["best_reranker_score"]) for row in rows]
        per_config_report[config_name] = {
            "n_queries": len(rows),
            "precision_at_k": precision_section,
            "verdict_agreement": compute_verdict_agreement(rows),
            "disagreement_separation": compute_disagreement_separation(rows),
            "best_reranker_score_summary": {
                "min": min(best_scores) if best_scores else None,
                "p10": percentile(best_scores, 10) if best_scores else None,
                "p25": percentile(best_scores, 25) if best_scores else None,
                "median": percentile(best_scores, 50) if best_scores else None,
                "p75": percentile(best_scores, 75) if best_scores else None,
                "max": max(best_scores) if best_scores else None,
            },
            "recommended_thresholds": {
                "label_source": threshold_label_source,
                "rerank_retry_threshold_lenient": recommend_rerank_retry_threshold(
                    rows, blinded_key, labels_for_threshold, mode="lenient"
                ),
                "rerank_retry_threshold_strict": recommend_rerank_retry_threshold(
                    rows, blinded_key, labels_for_threshold, mode="strict"
                ),
                "disagreement_threshold": recommend_disagreement_threshold(
                    rows, metric_field="retrieval_disagreement"
                ),
                "disputed_share_threshold": recommend_disagreement_threshold(
                    rows, metric_field="disputed_share"
                ),
            },
        }

    return {
        "inter_annotator_agreement": agreement,
        "configs": per_config_report,
    }
