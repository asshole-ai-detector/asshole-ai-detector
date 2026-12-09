"""Fail-closed, audited protection for evaluation-ready RAG-02 indexes.

The DATA-05 retrieval partition may contain stories that were used as development
examples in an earlier (pre-semantic) split. The RAG-04 Golden-selection audit
already records these historical exclusions and the representatives of any
removed semantic groups. This module verifies that audit before RAG-02 uses it.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asshole_ai_detector.data.pipeline import PreparedData
from asshole_ai_detector.data.semantic_provenance import verify_semantic_audit


@dataclass(frozen=True)
class VerifiedIndexGuard:
    audit_id: str
    excluded_ids: frozenset[str]
    excluded_retrieval_ids: frozenset[str]


def _ids(value: Any, name: str) -> set[str]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise ValueError(f"Invalid {name} in semantic selection audit")
    if len(value) != len(set(value)):
        raise ValueError(f"Repeated IDs in {name}")
    return set(value)


def load_verified_index_guard(
    audit_path: Path,
    *,
    prepared: PreparedData,
    prepared_dir: Path,
) -> VerifiedIndexGuard:
    """Verify the final semantic export and audit before deciding index membership.

    This is an integrity/provenance check, not a cryptographic signature or proof
    that human threshold validation was successful. The caller must pass the
    SAME audit to both index construction and index reopening.
    """
    if (
        prepared.report.get("semantic_near_duplicate_scan") != "completed"
        or prepared.splits.manifest.semantic_groups != ()
    ):
        raise ValueError("An audited index requires completed semantic deduplication")

    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    details = json.loads(
        (Path(prepared_dir) / "semantic_duplicates.json").read_text(encoding="utf-8")
    )
    verify_semantic_audit(audit, prepared, details)

    selected = _ids(audit["selected_ids"], "selected_ids")
    excluded = _ids(audit["excluded_ids"], "excluded_ids")
    if selected & excluded:
        raise ValueError("Golden selection contains protected development records")
    if not selected <= prepared.splits.manifest.held_out_ids:
        raise ValueError("Audited Golden IDs are outside the final held-out partition")
    inventories = audit.get("tuning_inventories")
    if not isinstance(inventories, list) or not inventories:
        raise ValueError("An audited index requires historical tuning inventories")

    retrieval = prepared.splits.manifest.retrieval_ids
    return VerifiedIndexGuard(
        audit_id=audit["audit_id"],
        excluded_ids=frozenset(excluded),
        excluded_retrieval_ids=frozenset(retrieval & excluded),
    )
