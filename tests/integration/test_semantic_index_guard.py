"""RAG-04/RAG-02 integration: cross-run development stories never enter a guarded index.

Uses synthetic DATA-05 cases, synthetic semantic embeddings and a real local Chroma
instance. No Reddit download or Qwen model is needed.
"""

import json
from pathlib import Path

import pytest
from test_persistent_index import CONFIG, TestEncoder
from test_prepare_data import raw_row

from asshole_ai_detector.data.deduplication import semantic_deduplicator
from asshole_ai_detector.data.pipeline import export_prepared, prepare
from asshole_ai_detector.data.semantic_index_guard import load_verified_index_guard
from asshole_ai_detector.data.semantic_provenance import (
    select_semantic_golden,
    tuning_inventory,
)
from asshole_ai_detector.rag.index import build_index, open_index
from asshole_ai_detector.schemas.case import VERDICTS

pytest.importorskip("chromadb")


class UniqueSemanticEmbedder:
    """Different synthetic stories never cross the semantic threshold."""

    def embed_documents(self, cases):
        rows = []
        for case in cases:
            index = int(case.post_id[-2:])
            vector = [0.0] * 64
            vector[index] = 1.0
            rows.append(vector)
        return rows

    def manifest(self):
        return {"model_name": "synthetic/semantic", "revision": "a" * 40}


def data_options(seed):
    return {
        "source_revision": "b" * 40,
        "split_strategy": "combined_stratified",
        "seed": seed,
        "golden_size": 5,
        "development_size": 5,
        "golden_minimums": {},
        "development_minimums": {},
    }


def fixtures(tmp_path):
    rows = [raw_row(f"case{i:02d}", verdict=VERDICTS[i % 4]) for i in range(30)]
    before = prepare(rows[:20], rows[20:], **data_options(42))
    preliminary = tmp_path / "preliminary"
    before.report["source_dataset"] = "synthetic/index-tests"
    export_prepared(before, preliminary)
    inventory = tuning_inventory(before)
    (preliminary / "semantic_tuning_inventory.json").write_text(json.dumps(inventory))

    # Search deterministic seeds until the precise regression situation exists:
    # a historical development case moves into the final retrieval partition.
    for seed in range(1, 50):
        final = prepare(
            rows[:20],
            rows[20:],
            **data_options(seed),
            semantic_dedup=semantic_deduplicator(UniqueSemanticEmbedder()),
        )
        moved = before.splits.manifest.development_ids & final.splits.manifest.retrieval_ids
        if moved:
            break
    else:
        raise AssertionError("Synthetic fixture didn't produce a development-to-RAG move")

    final.report["source_dataset"] = "synthetic/index-tests"
    final_dir = tmp_path / "final"
    export_prepared(final, final_dir)
    _, audit = select_semantic_golden(
        final,
        [(before, inventory)],
        final.semantic.details(),
    )
    audit_file = tmp_path / "semantic_selection_audit.json"
    audit_file.write_text(json.dumps(audit))
    return final_dir, final, audit_file, audit, moved


def test_guarded_index_excludes_historical_development_and_binds_identity(tmp_path):
    final_dir, final, audit_path, audit, moved = fixtures(tmp_path)
    root = tmp_path / "index"

    guard = load_verified_index_guard(
        audit_path, prepared=final, prepared_dir=final_dir
    )
    assert moved <= guard.excluded_retrieval_ids
    assert guard.audit_id == audit["audit_id"]

    guarded = build_index(
        final_dir,
        root,
        embedding_config=CONFIG,
        load_embedder=TestEncoder,
        semantic_audit=audit_path,
    )
    manifest = json.loads((guarded / "index_manifest.json").read_text())
    report = json.loads((guarded / "build_report.json").read_text())
    assert manifest["inputs"]["semantic_selection_audit_id"] == audit["audit_id"]
    assert manifest["inputs"]["purpose"] == "evaluation_guarded"
    assert report["historical_development_excluded_from_retrieval"] >= len(moved)
    with open_index(
        final_dir, root, embedding_config=CONFIG, semantic_audit=audit_path
    ) as index:
        present = set(index.collection.get()["ids"])
        assert not present & set(audit["excluded_ids"])
        assert not present & moved
        assert all(index.get_case(i) is None for i in moved)

    # A completed semantic export must fail closed without the audit, even
    # if an indexed generation is already present on disk.
    with (
        pytest.raises(ValueError, match="require a semantic audit"),
        open_index(final_dir, root, embedding_config=CONFIG),
    ):
        pass
    with pytest.raises(ValueError, match="require a semantic audit"):
        build_index(
            final_dir, root, embedding_config=CONFIG, load_embedder=TestEncoder
        )


def test_missing_or_mismatched_audit_fails_before_build(tmp_path):
    final_dir, final, audit_path, audit, _ = fixtures(tmp_path)
    root = tmp_path / "index"
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        build_index(
            final_dir, root,
            embedding_config=CONFIG,
            load_embedder=TestEncoder,
            semantic_audit=missing,
        )
    assert not root.exists()

    wrong = tmp_path / "changed.json"
    damaged = {**audit, "excluded_ids": []}
    wrong.write_text(json.dumps(damaged))
    with pytest.raises(ValueError):
        build_index(
            final_dir, root,
            embedding_config=CONFIG,
            load_embedder=TestEncoder,
            semantic_audit=wrong,
        )
    assert not root.exists()

    # A legitimate audit still cannot be used for a different prepared corpus.
    final.splits.held_out[0].title += " changed"
    with pytest.raises(ValueError):
        load_verified_index_guard(
            audit_path, prepared=final, prepared_dir=final_dir
        )


def test_audit_must_refer_to_golden_ids_from_final_held_out(tmp_path):
    final_dir, final, audit_path, audit, _ = fixtures(tmp_path)
    wrong = dict(audit)
    safe_retrieval = final.splits.manifest.retrieval_ids - set(audit["excluded_ids"])
    assert safe_retrieval
    wrong["selected_ids"] = [min(safe_retrieval)]
    from asshole_ai_detector.data.semantic_provenance import fingerprint

    wrong["audit_id"] = fingerprint({k: v for k, v in wrong.items() if k != "audit_id"})
    Path(audit_path).write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="outside the final held-out"):
        load_verified_index_guard(audit_path, prepared=final, prepared_dir=final_dir)


def test_guarded_index_excludes_a_surviving_duplicate_of_historical_development(tmp_path):
    """The survivor can have a different post ID from the tuned-on post."""

    class DuplicateEmbedder(UniqueSemanticEmbedder):
        def embed_documents(self, cases):
            vectors = super().embed_documents(cases)
            for case, vector in zip(cases, vectors, strict=True):
                if case.post_id == "case01":
                    vector[:] = [1.0] + [0.0] * 63  # Same as case00.
            return vectors

    rows = [raw_row(f"case{i:02d}", verdict=VERDICTS[i % 4]) for i in range(30)]
    for seed in range(1, 100):
        before = prepare(rows[:20], rows[20:], **data_options(seed))
        if "case01" in before.splits.manifest.development_ids and (
            "case00" not in before.splits.manifest.development_ids
        ):
            break
    else:
        raise AssertionError("No preliminary fixture with the intended tuned-on post")

    for seed in range(1, 100):
        final = prepare(
            rows[:20],
            rows[20:],
            **data_options(seed),
            semantic_dedup=semantic_deduplicator(DuplicateEmbedder()),
        )
        if "case00" in final.splits.manifest.retrieval_ids:
            break
    else:
        raise AssertionError("No final fixture with the duplicate survivor in RAG")

    assert any(
        d.post_id == "case01" and d.duplicate_of == "case00"
        for d in final.semantic.duplicates
    )
    before.report["source_dataset"] = "synthetic/index-tests"
    final.report["source_dataset"] = "synthetic/index-tests"
    inventory = tuning_inventory(before)
    _, audit = select_semantic_golden(
        final, [(before, inventory)], final.semantic.details()
    )
    assert "case00" in audit["excluded_ids"]
    prepared_dir = tmp_path / "data"
    export_prepared(final, prepared_dir)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    generation = build_index(
        prepared_dir,
        tmp_path / "rag",
        embedding_config=CONFIG,
        load_embedder=TestEncoder,
        semantic_audit=audit_path,
    )
    with open_index(
        prepared_dir,
        tmp_path / "rag",
        embedding_config=CONFIG,
        semantic_audit=audit_path,
    ) as index:
        assert "case00" not in index.collection.get()["ids"]
        assert index.get_case("case00") is None
    assert generation.exists()
