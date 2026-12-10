"""Real on-disk Chroma, synthetic DATA-05 records, no external models or data."""

import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from test_prepare_data import raw_row

from asshole_ai_detector.data.pipeline import export_prepared, prepare
from asshole_ai_detector.rag import retrieval
from asshole_ai_detector.rag.embeddings import EmbeddingConfig
from asshole_ai_detector.rag.index import (
    COLLECTION,
    SamplingConfig,
    build_index,
    open_index,
)
from asshole_ai_detector.schemas.case import VERDICTS

chromadb = pytest.importorskip("chromadb")
DEMO = Path(__file__).resolve().parents[2] / "scripts/demo_index.py"
CONFIG = EmbeddingConfig(
    model_name="synthetic/index-test", revision="a" * 40, batch_size=2
)


class TestEncoder:
    """Already-normalized vectors, with distinct positions to catch case/vector swaps."""

    __test__ = False

    def __init__(self, config):
        self.config = config

    def manifest(self):
        return self.config.manifest()

    def embed_documents(self, cases):
        vectors = []
        for case in cases:
            vector = [0.0] * 1024
            vector[int(case.post_id[-2:])] = 0.6
            vector[1023] = 0.8
            vectors.append(vector)
        return vectors


def export(
    path, *, split_seed=42, strategy="combined_stratified", n_rows=20, golden=3, dev=2
):
    rows = [raw_row(f"case{i:02d}", verdict=VERDICTS[i % 4]) for i in range(n_rows)]
    prepared = prepare(
        rows[:15],
        rows[15:],
        source_revision="b" * 40,
        split_strategy=strategy,
        seed=split_seed,
        golden_minimums={},
        golden_size=golden,
        development_size=dev,
    )
    prepared.report["source_dataset"] = "synthetic/index-tests"
    export_prepared(prepared, path)
    return prepared


def build(data, root, **kwargs):
    return build_index(
        data, root, embedding_config=CONFIG, load_embedder=TestEncoder, **kwargs
    )


def never_load(config):
    raise AssertionError("Unexpected embedder load")


def completed_payload(generation):
    marker = json.loads((generation / "complete.json").read_text())
    return generation.joinpath(*Path(marker["attempt"]).parts)


@pytest.mark.parametrize("strategy", ["combined_stratified", "provider_test"])
def test_persistence_metadata_case_lookup_and_idempotency(tmp_path, strategy):
    data, root = tmp_path / "prepared", tmp_path / "index"
    prepared = export(data, strategy=strategy, golden=2, dev=1)
    manifest = prepared.splits.manifest
    if strategy == "combined_stratified":
        assert any(int(i[-2:]) < 15 for i in manifest.held_out_ids)
        assert any(int(i[-2:]) < 15 for i in manifest.development_ids)
    generation = build(data, root)
    original_manifest = (generation / "index_manifest.json").read_bytes()
    assert (
        build_index(data, root, embedding_config=CONFIG, load_embedder=never_load)
        == generation
    )
    assert (generation / "index_manifest.json").read_bytes() == original_manifest
    assert list(root.iterdir()) == [generation]
    expected = {c.post_id: c for c in prepared.splits.retrieval}
    with open_index(data, root, embedding_config=CONFIG) as index:
        assert index.directory == generation
        records = index.collection.get(include=["embeddings", "metadatas"])
        assert index.collection.count() == len(set(records["ids"])) == len(expected)
        assert set(records["ids"]) == manifest.retrieval_ids
        assert index.manifest["indexed_cases"] == len(expected)
        for key, metadata, vector in zip(
            records["ids"], records["metadatas"], records["embeddings"], strict=True
        ):
            case = expected[key]
            assert metadata == {
                "post_id": key,
                "top_verdict": case.derived_fields.top_verdict,
                "consensus_label": case.derived_fields.consensus_label,
            }
            assert vector == pytest.approx(
                TestEncoder(CONFIG).embed_documents([case])[0]
            )
            assert index.get_case(key) == case
        excluded = (
            manifest.held_out_ids
            | manifest.development_ids
            | {c.post_id for c in prepared.splits.unused_test}
        )
        assert all(index.get_case(key) is None for key in excluded)
        assert index.collection.get(ids=sorted(excluded))["ids"] == []
    report = json.loads((generation / "build_report.json").read_text())
    assert report["excluded_partitions"] == {
        "golden_candidate_pool": 2,
        "development": 1,
        "unused_test": len(prepared.splits.unused_test),
    }
    assert report["upstream_semantic_scan"] == "not_run"
    assert report["semantic_scan_performed_by_indexer"] is False


def test_separate_process_demo(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(DEMO), "--root", str(tmp_path)],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "Reopened 8 records" in completed.stdout
    assert "Verified reuse without embedding" in completed.stdout


@pytest.mark.skipif(
    not hasattr(retrieval, "retrieve_dense"),
    reason="RAG-03 retrieve_dense is on draft PR #31",
)
def test_actual_rag03_query_and_evidence_in_fresh_process(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(DEMO), "--root", str(tmp_path), "--rag03"],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "RAG-03 returned" in completed.stdout


def test_changed_partition_never_opens_previous_generation(tmp_path):
    a, b, root = tmp_path / "data-a", tmp_path / "data-b", tmp_path / "index"
    old = export(a)
    new = export(b, split_seed=11)
    changed = old.splits.manifest.retrieval_ids - new.splits.manifest.retrieval_ids
    assert changed & new.splits.manifest.held_out_ids
    assert changed & new.splits.manifest.development_ids
    previous = build(a, root)
    with pytest.raises(FileNotFoundError), open_index(b, root, embedding_config=CONFIG):
        pass
    assert build(b, root) != previous
    with open_index(b, root, embedding_config=CONFIG) as index:
        assert set(index.collection.get()["ids"]) == new.splits.manifest.retrieval_ids
        assert all(index.get_case(i) is None for i in changed)


def test_changed_model_sampling_and_payload_get_distinct_generations(tmp_path):
    data, other, root = tmp_path / "data", tmp_path / "updated", tmp_path / "index"
    export(data)
    original = build(data, root)
    generations = {original}
    for config, sampling in [
        (replace(CONFIG, revision="c" * 40), SamplingConfig()),
        (replace(CONFIG, model_name="synthetic/another"), SamplingConfig()),
        (CONFIG, SamplingConfig(seed=16)),
        (CONFIG, SamplingConfig(max_per_top_verdict=1)),
    ]:
        options = {"embedding_config": config, "sampling": sampling}
        with pytest.raises(FileNotFoundError), open_index(data, root, **options):
            pass
        generation = build_index(data, root, **options, load_embedder=TestEncoder)
        assert generation not in generations
        generations.add(generation)
    rows = [raw_row(f"case{i:02d}", verdict=VERDICTS[i % 4]) for i in range(20)]
    rows[0]["top_comment_1"] = "Revised full case evidence."
    revised = prepare(
        rows[:15],
        rows[15:],
        source_revision="b" * 40,
        split_strategy="combined_stratified",
        golden_minimums={},
        golden_size=3,
        development_size=2,
    )
    revised.report["source_dataset"] = "synthetic/index-tests"
    export_prepared(revised, other)
    assert build(other, root) not in generations


@pytest.mark.parametrize(
    "error",
    [
        "missing_vector",
        "wrong_dim",
        "nan",
        "infinite",
        "zero",
        "non_unit",
        "backend_revision",
    ],
)
def test_invalid_embedder_never_publishes(tmp_path, error):
    data, root = tmp_path / "data", tmp_path / "index"
    export(data)

    class Broken(TestEncoder):
        def manifest(self):
            result = super().manifest()
            if error == "backend_revision":
                result["revision"] = "wrong"
            return result

        def embed_documents(self, cases):
            rows = super().embed_documents(cases)
            if error == "missing_vector":
                return rows[:-1]
            if error == "wrong_dim":
                rows[0].pop()
            else:
                rows[0] = [
                    {
                        "nan": float("nan"),
                        "infinite": float("inf"),
                        "zero": 0.0,
                        "non_unit": 2.0,
                    }[error]
                ] + [0.0] * 1023
            return rows

    with pytest.raises(ValueError):
        build_index(data, root, embedding_config=CONFIG, load_embedder=Broken)
    assert all(
        not (generation / "complete.json").exists() for generation in root.iterdir()
    )
    with (
        pytest.raises(FileNotFoundError),
        open_index(data, root, embedding_config=CONFIG),
    ):
        pass


@pytest.mark.parametrize(
    "change",
    [
        "missing_manifest",
        "golden",
        "development",
        "missing_row",
        "duplicate_row",
        "unexpected_row",
        "overlap",
    ],
)
def test_invalid_export_fails_before_model_or_disk_write(tmp_path, change):
    data, root = tmp_path / "data", tmp_path / "index"
    prepared = export(data)
    file = data / "rag_candidates.jsonl"
    lines = file.read_text().splitlines()
    if change == "missing_manifest":
        (data / "split_manifest.json").unlink()
    elif change == "overlap":
        manifest = data / "split_manifest.json"
        raw = json.loads(manifest.read_text())
        raw["held_out_ids"].append(raw["retrieval_ids"][0])
        manifest.write_text(json.dumps(raw))
    else:
        if change == "golden":
            lines.append(prepared.splits.held_out[-1].model_dump_json())
        elif change == "development":
            lines.append(prepared.splits.development[0].model_dump_json())
        elif change == "missing_row":
            lines.pop()
        elif change == "duplicate_row":
            lines.append(lines[0])
        else:
            key = json.loads(lines[0])["post_id"]
            lines[0] = lines[0].replace(key, "unexpected99")
        file.write_text("\n".join(lines))
    with pytest.raises((ValueError, FileNotFoundError)):
        build_index(data, root, embedding_config=CONFIG, load_embedder=never_load)
    assert not root.exists()


@pytest.mark.parametrize(
    "config,source",
    [
        (replace(CONFIG, dimensions=16), None),
        (replace(CONFIG, revision="main"), None),
        (CONFIG, ("synthetic/other", "b" * 40)),
    ],
)
def test_incompatible_build_configuration_fails_before_writing(
    tmp_path, config, source
):
    data, root = tmp_path / "data", tmp_path / "index"
    export(data)
    with pytest.raises(ValueError):
        build_index(
            data,
            root,
            embedding_config=config,
            expected_source=source,
            load_embedder=never_load,
        )
    assert not root.exists()


def test_interrupted_build_and_retry_preserve_other_artifacts(tmp_path):
    data, root = tmp_path / "data", tmp_path / "index"
    export(data)
    root.mkdir()
    unrelated = root / "unrelated"
    unrelated.write_text("local reference")
    previous = build(data, root, sampling=SamplingConfig(seed=9))
    previous_marker = (previous / "complete.json").read_bytes()
    previous_manifest = (previous / "index_manifest.json").read_bytes()

    class FailAfterBatch(TestEncoder):
        calls = 0

        def embed_documents(self, cases):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("interrupted")
            return super().embed_documents(cases)

    with pytest.raises(RuntimeError, match="interrupted"):
        build_index(data, root, embedding_config=CONFIG, load_embedder=FailAfterBatch)
    unpublished = set(root.iterdir()) - {previous, unrelated}
    assert len(unpublished) <= 1
    assert all(
        not (generation / "complete.json").exists() for generation in unpublished
    )
    with (
        pytest.raises(FileNotFoundError),
        open_index(data, root, embedding_config=CONFIG),
    ):
        pass
    assert (previous / "complete.json").read_bytes() == previous_marker
    assert (previous / "index_manifest.json").read_bytes() == previous_manifest
    with open_index(
        data, root, embedding_config=CONFIG, sampling=SamplingConfig(seed=9)
    ) as index:
        assert index.directory == previous
        assert index.collection.count() == 15
    retried = build(data, root)
    assert retried != previous
    leftovers = set(root.iterdir()) - {previous, unrelated, retried}
    assert leftovers <= unpublished
    assert all(not (generation / "complete.json").exists() for generation in leftovers)
    with open_index(data, root, embedding_config=CONFIG) as index:
        assert index.directory == retried
        assert index.collection.count() == 15
    assert (previous / "complete.json").read_bytes() == previous_marker
    assert (previous / "index_manifest.json").read_bytes() == previous_manifest
    assert unrelated.read_text() == "local reference"


@pytest.mark.parametrize(
    "damage",
    [
        "case",
        "missing_case",
        "extra_case",
        "extra_vector",
        "missing_vector",
        "wrong_metadata",
        "swapped_vector",
        "report",
        "identity",
        "completion",
    ],
)
def test_reopen_and_rebuild_refuse_damaged_generation(tmp_path, damage):
    data, root = tmp_path / "data", tmp_path / "index"
    export(data)
    generation = build(data, root)
    payload = completed_payload(generation)
    if damage in ("case", "extra_case", "missing_case"):
        path = payload / "cases.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        if damage == "case":
            lines[0] = lines[0].replace(b"opinion", b"advice")
        elif damage == "extra_case":
            lines.append(lines[0])
        else:
            lines.pop()
        path.write_bytes(b"".join(lines))
    elif damage in ("identity", "report", "completion"):
        names = {
            "identity": "index_manifest.json",
            "report": "build_report.json",
            "completion": "complete.json",
        }
        path = generation / names[damage]
        obj = json.loads(path.read_text())
        obj["build_id"] = "stale"
        path.write_text(json.dumps(obj))
    else:
        with chromadb.PersistentClient(path=str(payload / "chroma")) as client:
            collection = client.get_collection(COLLECTION, embedding_function=None)
            key = collection.get(limit=1)["ids"][0]
            vector = [[1.0] + [0.0] * 1023]
            if damage == "extra_vector":
                collection.add(ids=["stale"], embeddings=vector)
            elif damage == "missing_vector":
                collection.delete(ids=[key])
            elif damage == "wrong_metadata":
                collection.update(ids=[key], metadatas=[{"post_id": "wrong"}])
            else:
                collection.update(ids=[key], embeddings=vector)
    with pytest.raises(ValueError), open_index(data, root, embedding_config=CONFIG):
        pass
    with pytest.raises(ValueError):
        build_index(data, root, embedding_config=CONFIG, load_embedder=never_load)


def test_empty_retrieval_partition_can_be_opened(tmp_path):
    data, root = tmp_path / "data", tmp_path / "index"
    export(data, n_rows=2, golden=1, dev=1)
    build_index(data, root, embedding_config=CONFIG, load_embedder=never_load)
    with open_index(data, root, embedding_config=CONFIG) as index:
        assert index.collection.count() == 0
        assert index.get_case("case00") is None


def test_pre_marker_generation_layout_remains_readable(tmp_path):
    data, root, legacy_root = (
        tmp_path / "data",
        tmp_path / "index",
        tmp_path / "legacy-index",
    )
    export(data)
    generation = build(data, root)
    legacy = legacy_root / generation.name
    shutil.copytree(completed_payload(generation), legacy)

    with open_index(data, legacy_root, embedding_config=CONFIG) as index:
        assert index.collection.count() == 15
        assert index.directory == legacy
    assert (
        build_index(
            data, legacy_root, embedding_config=CONFIG, load_embedder=never_load
        )
        == legacy
    )


@pytest.mark.parametrize("interrupted_target", ["build_report.json", "complete.json"])
def test_interrupted_publication_is_rejected_and_retry_succeeds(
    tmp_path, monkeypatch, interrupted_target
):
    data, root = tmp_path / "data", tmp_path / "index"
    export(data)
    replace = os.replace
    interrupted = False

    def interrupt_publication(source, destination):
        nonlocal interrupted
        if Path(destination).name == interrupted_target and not interrupted:
            interrupted = True
            raise OSError("simulated publication interruption")
        replace(source, destination)

    monkeypatch.setattr(
        "asshole_ai_detector.rag.index.os.replace", interrupt_publication
    )
    with pytest.raises(OSError, match="publication interruption"):
        build(data, root)
    [incomplete] = root.iterdir()
    assert (incomplete / "index_manifest.json").is_file()
    assert not (incomplete / "complete.json").exists()
    assert any((incomplete / "attempts").iterdir())
    with (
        pytest.raises(FileNotFoundError),
        open_index(data, root, embedding_config=CONFIG),
    ):
        pass

    monkeypatch.undo()
    assert build(data, root) == incomplete
    with open_index(data, root, embedding_config=CONFIG) as index:
        assert index.collection.count() == 15


@pytest.mark.parametrize("damage", ["missing_case_store", "damaged_manifest"])
def test_incomplete_or_damaged_pre_marker_layout_is_rejected(tmp_path, damage):
    data, root, legacy_root = (
        tmp_path / "data",
        tmp_path / "index",
        tmp_path / "legacy-index",
    )
    export(data)
    generation = build(data, root)
    legacy = legacy_root / generation.name
    shutil.copytree(completed_payload(generation), legacy)
    if damage == "missing_case_store":
        (legacy / "cases.jsonl").unlink()
    else:
        manifest = json.loads((legacy / "index_manifest.json").read_text())
        manifest["build_id"] = "damaged"
        (legacy / "index_manifest.json").write_text(json.dumps(manifest))

    with (
        pytest.raises((FileNotFoundError, ValueError)),
        open_index(data, legacy_root, embedding_config=CONFIG),
    ):
        pass
    with pytest.raises((FileNotFoundError, ValueError)):
        build_index(
            data, legacy_root, embedding_config=CONFIG, load_embedder=never_load
        )


def test_concurrent_builders_publish_one_complete_generation(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    data, root = tmp_path / "data", tmp_path / "index"
    export(data)
    both_staging = Barrier(2)

    def synchronized_encoder(config):
        both_staging.wait(timeout=15)
        return TestEncoder(config)

    def worker():
        return build_index(
            data, root, embedding_config=CONFIG, load_embedder=synchronized_encoder
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(worker)
        second = executor.submit(worker)
        assert first.result() == second.result()
    assert list(root.iterdir()) == [first.result()]
    with open_index(data, root, embedding_config=CONFIG) as index:
        assert index.collection.count() == 15


def test_build_cli_validates_and_reuses_generation_without_model(tmp_path):
    import yaml

    data, root = tmp_path / "data", tmp_path / "index"
    prepared = export(data)
    sampling = SamplingConfig(seed=12, max_per_top_verdict=1)
    generation = build(data, root, sampling=sampling)
    settings = {
        "project": {"seed": 42},
        "rag": {
            "embedding_model": CONFIG.model_name,
            "embedding_revision": CONFIG.revision,
            "max_per_top_verdict": 5000,
            "index_max_posts": 20000,
        },
        "data_sources": {
            "aita": {
                "hf_dataset": prepared.report["source_dataset"],
                "revision": prepared.report["source_revision"],
            }
        },
    }
    config_file = tmp_path / "settings.yaml"
    config_file.write_text(yaml.safe_dump(settings))
    cmd = [
        sys.executable,
        str(DEMO.with_name("build_index.py")),
        "--prepared-dir",
        str(data),
        "--index-root",
        str(root),
        "--config",
        str(config_file),
        "--seed",
        "12",
        "--max-per-top-verdict",
        "1",
    ]
    completed = subprocess.run(cmd, text=True, capture_output=True, check=True)
    assert str(generation) in completed.stdout
    assert json.loads(completed.stdout.split("\n", 1)[1])["indexed_cases"] == 4


def _terminate_mid_build(data, root):
    import os

    class Interrupted(TestEncoder):
        calls = 0

        def embed_documents(self, cases):
            self.calls += 1
            if self.calls == 2:
                os._exit(23)
            return super().embed_documents(cases)

    build_index(data, root, embedding_config=CONFIG, load_embedder=Interrupted)


def test_process_death_leaves_only_unpublished_staging_and_retry_succeeds(tmp_path):
    import multiprocessing

    data, root = tmp_path / "data", tmp_path / "index"
    export(data)
    process = multiprocessing.get_context("spawn").Process(
        target=_terminate_mid_build, args=(data, root)
    )
    process.start()
    process.join(timeout=30)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("Interrupted builder timed out")
    assert process.exitcode == 23
    [incomplete] = root.iterdir()
    [abandoned] = (incomplete / "attempts").iterdir()
    assert abandoned.name.startswith(".building-")
    with (
        pytest.raises(FileNotFoundError),
        open_index(data, root, embedding_config=CONFIG),
    ):
        pass
    generation = build(data, root)
    assert generation == incomplete
    assert abandoned.exists()
    with open_index(data, root, embedding_config=CONFIG) as index:
        assert index.collection.count() == 15


def _publish_and_record(data, root, ready, receipt):
    """Force two processes to finish independent embeddings before publication."""
    from unittest.mock import patch

    class SynchronizedEncoder(TestEncoder):
        def __init__(self, config):
            ready.wait(timeout=30)
            super().__init__(config)

    replace = os.replace
    publication = {}

    def record_publication(source, destination):
        replace(source, destination)
        if Path(destination).name == "complete.json":
            publication["marker"] = Path(destination).read_text()

    with patch("asshole_ai_detector.rag.index.os.replace", record_publication):
        generation = build_index(
            data, root, embedding_config=CONFIG, load_embedder=SynchronizedEncoder
        )
    receipt.write_text(
        json.dumps(
            {
                "generation": generation.name,
                "marker": (generation / "complete.json").read_text(),
                "published_marker": publication.get("marker"),
            }
        )
    )


def test_independent_processes_preserve_first_published_generation(tmp_path):
    import multiprocessing

    data, root = tmp_path / "data", tmp_path / "index"
    prepared = export(data)
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Barrier(2)
    receipts = [tmp_path / f"receipt-{i}.json" for i in range(2)]
    writers = [
        ctx.Process(target=_publish_and_record, args=(data, root, ready, path))
        for path in receipts
    ]
    try:
        for writer in writers:
            writer.start()
        for writer in writers:
            writer.join(timeout=45)
            assert writer.exitcode == 0
    finally:
        for writer in writers:
            if writer.is_alive():
                writer.kill()
                writer.join()

    attempts = [json.loads(path.read_text()) for path in receipts]
    [published] = root.iterdir()
    assert {a["generation"] for a in attempts} == {published.name}
    assert len({a["marker"] for a in attempts}) == 1
    [winner] = [a for a in attempts if a["published_marker"] is not None]
    assert winner["published_marker"] == winner["marker"]
    marker_before = (published / "complete.json").read_bytes()
    build_index(data, root, embedding_config=CONFIG, load_embedder=never_load)
    assert (published / "complete.json").read_bytes() == marker_before
    with open_index(data, root, embedding_config=CONFIG) as index:
        assert (
            set(index.collection.get()["ids"]) == prepared.splits.manifest.retrieval_ids
        )


@pytest.mark.parametrize("locked_cleanup", [False, True])
def test_losing_attempt_cleanup_does_not_mask_invalid_winner(
    tmp_path, monkeypatch, locked_cleanup
):
    data, root = tmp_path / "data", tmp_path / "index"
    export(data)

    def invalid_winner(destination, attempt, inputs):
        (destination / "complete.json").write_text("{}")
        return False

    monkeypatch.setattr(
        "asshole_ai_detector.rag.index._publish_attempt", invalid_winner
    )
    if locked_cleanup:

        def locked(path):
            raise PermissionError("simulated locked Chroma files")

        monkeypatch.setattr("asshole_ai_detector.rag.index.shutil.rmtree", locked)

    with pytest.raises(ValueError, match="Invalid generation completion record"):
        build(data, root)

    [generation] = root.iterdir()
    attempts = generation / "attempts"
    assert (generation / "complete.json").read_text() == "{}"
    with (
        pytest.raises(ValueError, match="Invalid generation completion record"),
        open_index(data, root, embedding_config=CONFIG),
    ):
        pass
    if locked_cleanup:
        assert any(attempts.iterdir())
    elif os.name != "nt":
        assert not attempts.exists()
    if attempts.exists():
        assert all(
            not (attempt / "complete.json").exists() for attempt in attempts.iterdir()
        )


def test_locked_failed_attempt_is_ignored_and_retry_succeeds(tmp_path, monkeypatch):
    data, root = tmp_path / "data", tmp_path / "index"
    export(data)

    class Broken(TestEncoder):
        def embed_documents(self, cases):
            raise RuntimeError("failed build")

    def locked_cleanup(path):
        raise PermissionError("simulated locked Chroma files")

    monkeypatch.setattr("asshole_ai_detector.rag.index.shutil.rmtree", locked_cleanup)
    with pytest.raises(RuntimeError, match="failed build"):
        build_index(data, root, embedding_config=CONFIG, load_embedder=Broken)
    with (
        pytest.raises(FileNotFoundError),
        open_index(data, root, embedding_config=CONFIG),
    ):
        pass

    monkeypatch.undo()
    generation = build(data, root)
    assert completed_payload(generation).is_dir()
    with open_index(data, root, embedding_config=CONFIG) as index:
        assert index.collection.count() == 15

def test_incomplete_generation_without_attempts_is_rejected(tmp_path):
    from asshole_ai_detector.rag.index import (
        _IncompleteGeneration,
        _payload_directory,
    )

    directory = tmp_path / "build123"
    directory.mkdir()

    # Simulate another builder creating the generation directory
    # before its attempts/ subdirectory exists.
    with pytest.raises(_IncompleteGeneration):
        _payload_directory(directory, "build123")


def test_persisted_vector_rounding_tolerance_and_drift_rejection(
    tmp_path, monkeypatch
):
    from asshole_ai_detector.rag import index as rag_index

    real_client = rag_index._client

    def perturb(vector, delta):
        # Keep unit norm while shifting the active float32 coordinates by delta.
        shifted = list(vector)
        active = next(i for i in range(1023) if shifted[i] != 0.0)
        x = shifted[active] + delta
        shifted[active] = x
        shifted[1023] = math.sqrt(1.0 - x * x)
        return shifted

    def patch_client(delta):
        class PerturbingCollection:
            def __init__(self, inner):
                self._inner = inner

            def add(self, *, ids, embeddings, metadatas):
                rounded = [perturb(vector, delta) for vector in embeddings]
                return self._inner.add(ids=ids, embeddings=rounded, metadatas=metadatas)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        class PerturbingClient:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                self._inner.__enter__()
                return self

            def __exit__(self, *exc):
                return self._inner.__exit__(*exc)

            def create_collection(self, *args, **kwargs):
                return PerturbingCollection(
                    self._inner.create_collection(*args, **kwargs)
                )

            def __getattr__(self, name):
                return getattr(self._inner, name)

        monkeypatch.setattr(
            rag_index, "_client", lambda directory: PerturbingClient(real_client(directory))
        )

    # 1. float32 persistence rounding within 1e-5 succeeds across build_index + open_index.
    data, ok_root = tmp_path / "data", tmp_path / "index-ok"
    export(data)
    patch_client(5e-6)
    generation = build(data, ok_root)
    monkeypatch.undo()

    with open_index(data, ok_root, embedding_config=CONFIG) as opened:
        assert opened.directory == generation
        assert opened.collection.count() == 15

    # 2. Persistence drift exceeding 1e-5 raises ValueError and does not publish.
    drift_root = tmp_path / "index-drift"
    patch_client(2e-5)
    with pytest.raises(ValueError, match="Stored vector drifted for"):
        build(data, drift_root)
    monkeypatch.undo()

    with (
        pytest.raises(FileNotFoundError),
        open_index(data, drift_root, embedding_config=CONFIG),
    ):
        pass
