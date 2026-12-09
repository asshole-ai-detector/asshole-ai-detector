"""RAG-04 tuning history and guarded EVAL-01 handoff; no embedding required."""

import json
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any

from asshole_ai_detector.evaluation.golden_selection import (
    GoldenSelectionResult,
    select_golden_candidates,
)

from .pipeline import PreparedData
from .semantic_validation import ensure_not_semantically_filtered


def fingerprint(value: Any) -> str:
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _inventory(prepared: PreparedData) -> dict[str, str]:
    split = prepared.splits
    cases = split.held_out + split.development + split.retrieval + split.unused_test
    if len({c.post_id for c in cases}) != len(cases):
        raise ValueError("Duplicate IDs in prepared inventory")
    return {c.post_id: fingerprint(c.model_dump(mode="json")) for c in cases}


def tuning_inventory(prepared: PreparedData) -> dict[str, Any]:
    """Reserve ALL preliminary development cases before exposing review pairs.

    Includes nearest neighbours and unsampled development cases conservatively.
    Persist this artifact for every preliminary run used in development decisions.
    """
    ensure_not_semantically_filtered(prepared.report)
    split = prepared.splits
    body = {
        "schema_version": 1,
        "manifest_id": split.manifest.manifest_id,
        "source_revision": split.manifest.source_revision,
        "corpus_sha256": fingerprint(_inventory(prepared)),
        "development_ids": sorted(split.manifest.development_ids),
    }
    return {**body, "inventory_id": fingerprint(body)}


def select_semantic_golden(
    final: PreparedData,
    histories: Sequence[tuple[PreparedData, Mapping[str, Any]]],
    details: Mapping[str, Any],
    *,
    missing_context_review_ids: set[str] | None = None,
    seed: int = 42,
) -> tuple[GoldenSelectionResult, dict[str, Any]]:
    """Verify historical exclusions and call EVAL-01's existing exclusion API.

    Every preliminary run used for tuning must be supplied. The caller cannot
    infer undisclosed historical runs. The returned audit binds semantic settings,
    final contents, exclusion inventories and selection to a separate identifier.
    """
    if not histories:
        raise ValueError("At least one persisted tuning inventory is required")
    if (
        final.report.get("semantic_near_duplicate_scan") != "completed"
        or final.splits.manifest.semantic_groups != ()
    ):
        raise ValueError("Final export needs completed semantic deduplication")
    summary = final.report.get("semantic_deduplication") or {}
    for key in (
        "threshold",
        "embedding",
        "input_count",
        "unique_count",
        "removed_count",
        "pairs_at_or_above_threshold",
        "removal_reasons",
    ):
        if key not in details or details[key] != summary.get(key):
            raise ValueError(f"Semantic report/details disagree: {key}")
    if not details["embedding"]:
        raise ValueError("Missing semantic embedding provenance")

    retained = _inventory(final)
    removed = {d["post_id"]: d["duplicate_of"] for d in details["excluded"]}
    if (
        len(removed) != len(details["excluded"])
        or set(removed) & retained.keys()
        or not set(removed.values()) <= retained.keys()
        or details["removed_count"] != len(removed)
        or details["unique_count"] != len(retained)
        or details["input_count"] != len(retained) + len(removed)
    ):
        raise ValueError("Invalid semantic exclusion inventory")
    # Check that every connected component has precisely its reported survivor.
    parent = {post_id: post_id for post_id in retained.keys() | removed.keys()}

    def find(post_id):
        while parent[post_id] != post_id:
            parent[post_id] = parent[parent[post_id]]
            post_id = parent[post_id]
        return post_id

    seen = set()
    for pair in details["pairs"]:
        left, right = pair["left"], pair["right"]
        key = tuple(sorted((left, right)))
        if left == right or left not in parent or right not in parent or key in seen:
            raise ValueError("Invalid semantic pair inventory")
        seen.add(key)
        parent[find(left)] = find(right)
    if len(seen) != details["pairs_at_or_above_threshold"]:
        raise ValueError("Semantic pair count mismatch")
    survivors = {}
    for post_id in retained:
        root = find(post_id)
        if root in survivors:
            raise ValueError("Semantic duplicates remain in final partitions")
        survivors[root] = post_id
    if any(survivors.get(find(i)) != kept for i, kept in removed.items()):
        raise ValueError("Semantic exclusions disagree with connected groups")

    excluded = set()
    inventories = []
    for preliminary, inventory in histories:
        if dict(inventory) != tuning_inventory(preliminary):
            raise ValueError("Tuning inventory does not match preliminary export")
        if (
            preliminary.splits.manifest.source_revision
            != final.splits.manifest.source_revision
        ):
            raise ValueError("Source revision changed between tuning and final run")
        original = _inventory(preliminary)
        if original.keys() != retained.keys() | removed.keys() or any(
            original[i] != digest for i, digest in retained.items()
        ):
            raise ValueError("Final corpus differs beyond recorded semantic removals")
        historical = set(inventory["development_ids"])
        excluded.update(historical)
        excluded.update(removed[i] for i in historical if i in removed)
        inventories.append(dict(inventory))

    selection = select_golden_candidates(
        final.splits,
        excluded_ids=excluded,
        missing_context_review_ids=missing_context_review_ids,
        seed=seed,
    )
    body = {
        "schema_version": 1,
        "manifest_id": final.splits.manifest.manifest_id,
        "source_revision": final.splits.manifest.source_revision,
        "final_corpus_sha256": fingerprint(retained),
        "semantic": dict(details),
        "tuning_inventories": sorted(inventories, key=lambda x: x["inventory_id"]),
        "excluded_ids": sorted(excluded),
        "selection_seed": seed,
        "selected_ids": sorted(c.case_id for c in selection.selected),
    }
    return selection, {**body, "audit_id": fingerprint(body)}


def verify_semantic_audit(
    audit: Mapping[str, Any], final: PreparedData, details: Mapping[str, Any]
) -> None:
    """Verify a saved handoff checksum against its final export and scan settings.

    This is an integrity checksum, not a signature or proof of model execution.
    """
    body = {key: value for key, value in audit.items() if key != "audit_id"}
    if audit.get("audit_id") != fingerprint(body):
        raise ValueError("Semantic audit checksum mismatch")
    if (
        audit["manifest_id"] != final.splits.manifest.manifest_id
        or audit["source_revision"] != final.splits.manifest.source_revision
        or audit["final_corpus_sha256"] != fingerprint(_inventory(final))
        or audit["semantic"] != details
        or details["threshold"] != final.report["semantic_deduplication"]["threshold"]
        or details["embedding"] != final.report["semantic_deduplication"]["embedding"]
        or set(audit["selected_ids"]) & set(audit["excluded_ids"])
    ):
        raise ValueError("Semantic audit differs from the final export or exclusions")
