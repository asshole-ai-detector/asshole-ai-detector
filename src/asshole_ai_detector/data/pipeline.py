"""DATA-05: integrate DATA-01..04, preserving exact source provenance.

This exports preliminary pools, not final Golden decisions. The RAG-04 semantic
near-duplicate step runs only when a ``semantic_dedup`` function is passed.
"""

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from asshole_ai_detector.data.aita_adapter import (
    HF_DATASET,
    HF_REVISION,
    iter_normalized_cases,
)
from asshole_ai_detector.data.cleaning import (
    DEFAULT_CLEANING_CONFIG,
    CleanedAITACase,
    CleaningReport,
    clean_case,
)
from asshole_ai_detector.data.consensus import label_cleaned_case
from asshole_ai_detector.data.deduplication import (
    DeduplicationResult,
    SemanticDeduplicationResult,
    SemanticDeduplicator,
    check_partition_leakage,
    deduplicate_cases,
)
from asshole_ai_detector.data.splits import (
    DEFAULT_GOLDEN_MINIMUMS,
    SplitManifest,
    SplitResult,
    SplitStrategy,
    attach_semantic_scan,
    split_cases,
    split_manifest_id,
)
from asshole_ai_detector.schemas.case import AITACase, NormalizedAITACase


@dataclass
class PreparedData:
    splits: SplitResult
    golden_sources: dict[str, NormalizedAITACase]
    report: dict[str, Any]
    semantic: SemanticDeduplicationResult | None = None


def _label_rows(
    rows: Iterable[Mapping[str, Any]],
    report: CleaningReport,
    *,
    source_index: dict[tuple[str, str], NormalizedAITACase] | None = None,
) -> tuple[list[AITACase], int]:
    """Normalize iterable raw rows; optionally preserve original rows for either source.

    A Hugging Face Dataset is an iterable whose individual rows are dicts.
    `iter_normalized_cases(rows)` therefore accepts a Dataset directly.
    """
    labeled: list[AITACase] = []
    total = 0
    for normalized in iter_normalized_cases(rows):
        total += 1
        cleaned = clean_case(normalized, report=report)
        if not isinstance(cleaned, CleanedAITACase):
            continue
        case = label_cleaned_case(cleaned)
        labeled.append(case)
        if source_index is not None:
            # Same-ID source rows can differ. Match the *canonical labeled
            # record* selected by DATA-04, not just its post ID.
            key = (case.post_id, case.model_dump_json())
            existing = source_index.get(key)
            if existing is None or normalized.model_dump_json() < existing.model_dump_json():
                source_index[key] = normalized
    return labeled, total


def prepare(
    train_rows: Iterable[Mapping[str, Any]],
    test_rows: Iterable[Mapping[str, Any]],
    *,
    source_revision: str = HF_REVISION,
    golden_size: int = 800,
    development_size: int = 500,
    seed: int = 42,
    golden_minimums: Mapping[str, int] | None = None,
    development_minimums: Mapping[str, int] | None = None,
    split_strategy: SplitStrategy = "provider_test",
    semantic_dedup: SemanticDeduplicator | None = None,
) -> PreparedData:
    """Clean both provider partitions, deduplicate together, then split.

    ``provider_test`` preserves the old default for existing callers/tests.
    The CLI explicitly opts into ``combined_stratified`` via configuration.
    Retain ORIGINAL source rows from both provider partitions, because a
    combined Golden pool can contain former train records.

    ``semantic_dedup`` (RAG-04, see ``deduplication.semantic_deduplicator``)
    removes near-duplicates after exact deduplication and before splitting,
    preferring original test posts like exact deduplication does.
    """
    cleaning = CleaningReport()
    train_sources: dict[tuple[str, str], NormalizedAITACase] = {}
    test_sources: dict[tuple[str, str], NormalizedAITACase] = {}
    train_cases, n_train = _label_rows(
        train_rows, cleaning, source_index=train_sources
    )
    test_cases, n_test = _label_rows(
        test_rows, cleaning, source_index=test_sources
    )
    # Match DATA-04's preferred_ids policy if identical labeled records came
    # from both original sources: prefer the original test source row.
    indexed_sources = {**train_sources, **test_sources}

    test_ids = {case.post_id for case in test_cases}
    dedup: DeduplicationResult = deduplicate_cases(
        [*train_cases, *test_cases], preferred_ids=test_ids
    )
    semantic = (
        semantic_dedup(dedup.cases, test_ids) if semantic_dedup is not None else None
    )
    unique_cases = semantic.cases if semantic is not None else dedup.cases
    eligible_test_counts = Counter(
        case.derived_fields.consensus_label
        for case in unique_cases
        if case.post_id in test_ids
    )
    eligible_combined_counts = Counter(
        case.derived_fields.consensus_label for case in unique_cases
    )
    effective_golden_minimums = (
        dict(DEFAULT_GOLDEN_MINIMUMS)
        if golden_minimums is None
        else dict(golden_minimums)
    )
    try:
        splits = split_cases(
            unique_cases,
            test_ids=test_ids,
            source_revision=source_revision,
            golden_size=golden_size,
            development_size=development_size,
            seed=seed,
            golden_minimums=effective_golden_minimums,
            development_minimums=development_minimums,
            strategy=split_strategy,
        )
    except ValueError as error:
        raise ValueError(
            f"DATA-04 splitting failed: {error}. "
            f"Eligible combined counts: {dict(sorted(eligible_combined_counts.items()))}; "
            f"Eligible provider-test counts: {dict(sorted(eligible_test_counts.items()))}. "
            "Coordinate allocations with EVAL-01 rather than silently relaxing quotas."
        ) from error

    semantic_report: dict[str, Any] | None = None
    if semantic is not None:
        leakage = check_partition_leakage(
            {
                "held_out": splits.manifest.held_out_ids,
                "development": splits.manifest.development_ids,
                "retrieval": splits.manifest.retrieval_ids,
            },
            semantic.pairs,
        )
        if leakage["cross_partition_pairs"] or leakage["within_partition_pairs"]:
            raise ValueError(f"Semantic near-duplicates remain after splitting: {leakage}")
        # Verified: no near-duplicate group remains among retained partitions.
        splits = replace(splits, manifest=attach_semantic_scan(splits.manifest, ()))
        semantic_report = {**semantic.summary(), "leakage_check": leakage}

    golden_sources: dict[str, NormalizedAITACase] = {}
    for case in splits.held_out:
        source = indexed_sources.get((case.post_id, case.model_dump_json()))
        if source is None:
            raise ValueError(
                f"Held-out case {case.post_id} has no matching original source row"
            )
        golden_sources[case.post_id] = source

    def label_counts(cases: list[AITACase]) -> dict[str, int]:
        return dict(sorted(Counter(c.derived_fields.consensus_label for c in cases).items()))

    def source_counts(cases: list[AITACase]) -> dict[str, int]:
        count_test = sum(case.post_id in test_ids for case in cases)
        return {"original_train": len(cases) - count_test, "original_test": count_test}

    report: dict[str, Any] = {
        "schema_version": 1,
        "source_dataset": HF_DATASET,
        "source_revision": source_revision,
        "seed": seed,
        "cleaning_config": asdict(DEFAULT_CLEANING_CONFIG),
        "consensus_threshold": 0.70,
        "partition_strategy": split_strategy,
        "golden_minimums": dict(sorted(effective_golden_minimums.items())),
        "development_minimums": dict(sorted((development_minimums or {}).items())),
        "original_counts": {"train": n_train, "test": n_test},
        "cleaning": cleaning.to_dict(),
        "deduplication": {
            "input_count": dedup.input_count,
            "unique_count": len(dedup.cases),
            "removed_count": dedup.removed_count,
            "removal_reasons": dict(sorted(Counter(d.reason for d in dedup.duplicates).items())),
        },
        "splits": {
            "golden_candidate_pool": len(splits.held_out),
            "development": len(splits.development),
            "retrieval": len(splits.retrieval),
            "unused_test": len(splits.unused_test),
            "label_counts": {
                "held_out": label_counts(splits.held_out),
                "development": label_counts(splits.development),
                "retrieval": label_counts(splits.retrieval),
            },
            "source_partition_counts": {
                "held_out": source_counts(splits.held_out),
                "development": source_counts(splits.development),
                "retrieval": source_counts(splits.retrieval),
            },
            "eligible_test_counts": dict(sorted(eligible_test_counts.items())),
            "eligible_combined_counts": dict(sorted(eligible_combined_counts.items())),
        },
        "manifest_id": splits.manifest.manifest_id,
        "semantic_near_duplicate_scan": "completed" if semantic else "not_run",
        "semantic_deduplication": semantic_report,
        "golden_selection": "not_run_by_DATA-05",
    }
    return PreparedData(splits, golden_sources, report, semantic)


def _manifest_to_json(manifest: SplitManifest) -> dict[str, Any]:
    def groups(value: tuple[frozenset[str], ...] | None) -> list[list[str]] | None:
        return None if value is None else [sorted(group) for group in value]

    return {
        "manifest_id": manifest.manifest_id,
        "source_revision": manifest.source_revision,
        "strategy": manifest.strategy,
        "held_out_ids": sorted(manifest.held_out_ids),
        "development_ids": sorted(manifest.development_ids),
        "retrieval_ids": sorted(manifest.retrieval_ids),
        "partition_sizes": list(manifest.partition_sizes),
        "exact_groups": groups(manifest.exact_groups),
        "semantic_groups": groups(manifest.semantic_groups),
    }


def _manifest_from_json(data: Mapping[str, Any]) -> SplitManifest:
    def groups(value: list[list[str]] | None) -> tuple[frozenset[str], ...] | None:
        return None if value is None else tuple(frozenset(group) for group in value)

    return SplitManifest(
        manifest_id=data["manifest_id"],
        source_revision=data["source_revision"],
        strategy=data.get("strategy", "provider_test"),
        held_out_ids=frozenset(data["held_out_ids"]),
        development_ids=frozenset(data["development_ids"]),
        retrieval_ids=frozenset(data["retrieval_ids"]),
        partition_sizes=tuple(data["partition_sizes"]),
        exact_groups=groups(data["exact_groups"]),
        semantic_groups=groups(data["semantic_groups"]),
    )


def _write_jsonl(path: Path, records: Iterable[AITACase | NormalizedAITACase]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(record.model_dump_json() + "\n")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_prepared(prepared: PreparedData, output_dir: Path) -> None:
    """Write private local artifacts. Refuse nonempty folders to avoid stale mixing."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    split = prepared.splits
    _write_jsonl(output_dir / "golden_pool.jsonl", split.held_out)
    _write_jsonl(output_dir / "development.jsonl", split.development)
    _write_jsonl(output_dir / "rag_candidates.jsonl", split.retrieval)
    _write_jsonl(output_dir / "unused_test.jsonl", split.unused_test)
    _write_jsonl(
        output_dir / "golden_source_rows.jsonl",
        (prepared.golden_sources[case.post_id] for case in split.held_out),
    )
    _write_json(output_dir / "split_manifest.json", _manifest_to_json(split.manifest))
    _write_json(output_dir / "preprocessing_report.json", prepared.report)
    if prepared.semantic is not None:
        # IDs and similarity scores only; no narratives.
        _write_json(output_dir / "semantic_duplicates.json", prepared.semantic.details())


def _read_jsonl(path: Path, model: type[AITACase] | type[NormalizedAITACase]) -> list:
    with path.open(encoding="utf-8") as file:
        return [model.model_validate_json(line) for line in file if line.strip()]


def _reported_counts(value: Any, field: str) -> dict[str, int]:
    if not isinstance(value, dict) or any(
        type(count) is not int or count < 0 for count in value.values()
    ):
        raise ValueError(f"Invalid preprocessing counts in {field}")
    return value


def _verify_distributions(
    partitions: dict[str, list[AITACase]], report: dict, strategy: SplitStrategy
) -> None:
    stats = report["splits"]
    retained = partitions.keys() - {"unused_test"}
    for field in ("label_counts", "source_partition_counts"):
        table = stats.get(field)
        if not isinstance(table, dict) or table.keys() != retained:
            raise ValueError(f"Invalid partition keys in {field}")

    labels = {
        name: Counter(case.derived_fields.consensus_label for case in cases)
        for name, cases in partitions.items()
    }
    combined_labels = sum(labels.values(), Counter())
    if _reported_counts(
        stats.get("eligible_combined_counts"), "eligible_combined_counts"
    ) != dict(combined_labels):
        raise ValueError("eligible_combined_counts disagree with exported cases")

    # Unused provider-test cases occur only under the legacy strategy.
    total_test = len(partitions["unused_test"])
    for name in sorted(retained):
        if _reported_counts(stats["label_counts"][name], "label_counts") != dict(
            labels[name]
        ):
            raise ValueError(f"label_counts disagree with {name} cases")
        sources = _reported_counts(
            stats["source_partition_counts"][name], "source_partition_counts"
        )
        size = len(partitions[name])
        if (
            sources.keys() != {"original_train", "original_test"}
            or sum(sources.values()) != size
        ):
            raise ValueError(f"Invalid source_partition_counts for {name}")
        if strategy == "provider_test" and sources["original_test"] != (
            0 if name == "retrieval" else size
        ):
            raise ValueError(
                f"source_partition_counts contradict provider_test for {name}"
            )
        total_test += sources["original_test"]

    test_labels = _reported_counts(
        stats.get("eligible_test_counts"), "eligible_test_counts"
    )
    if strategy == "provider_test" and test_labels != dict(
        combined_labels - labels["retrieval"]
    ):
        raise ValueError("eligible_test_counts disagree with provider-test cases")
    # Combined exports carry no per-post provider split. Check the margins
    # against each other and the number of input rows available from each source.
    if sum(test_labels.values()) != total_test or any(
        label not in combined_labels or count > combined_labels[label]
        for label, count in test_labels.items()
    ):
        raise ValueError("eligible_test_counts disagree with label or source totals")
    original = _reported_counts(report.get("original_counts"), "original_counts")
    if original.keys() != {"train", "test"} or (
        total_test > original["test"]
        or combined_labels.total() - total_test > original["train"]
    ):
        raise ValueError("Eligible source counts exceed the reported input inventory")


def _verify_export(data: Mapping[str, Any], split: SplitResult, report: dict) -> None:
    """Check the current export before it is used to publish persistent evidence."""
    manifest = split.manifest
    if data.get("strategy") not in ("provider_test", "combined_stratified"):
        raise ValueError("Missing or unknown split strategy; re-export with DATA-05")
    if report.get("partition_strategy") != manifest.strategy:
        raise ValueError("Preprocessing strategy disagrees with the split manifest")
    for key in ("held_out_ids", "development_ids", "retrieval_ids"):
        ids = data[key]
        if not isinstance(ids, list) or any(
            not isinstance(i, str) or not i.strip() for i in ids
        ):
            raise ValueError(f"Invalid manifest inventory: {key}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate IDs in manifest inventory: {key}")
    if any(type(size) is not int for size in manifest.partition_sizes):
        raise ValueError("Invalid partition sizes")
    if data["exact_groups"] != []:
        raise ValueError("Expected completed DATA-04 exact deduplication")
    if data["semantic_groups"] not in (None, []):
        raise ValueError("Resolve reported semantic groups upstream before indexing")
    if (
        manifest.semantic_groups is None
        and report.get("semantic_near_duplicate_scan") != "not_run"
    ):
        raise ValueError("Semantic scan status disagrees with the split manifest")
    if manifest.semantic_groups == () and report.get(
        "semantic_near_duplicate_scan"
    ) in (None, "not_run"):
        raise ValueError("Semantic scan status disagrees with the split manifest")

    partitions = {
        "held_out": split.held_out,
        "development": split.development,
        "retrieval": split.retrieval,
        "unused_test": split.unused_test,
    }
    unused_ids = {case.post_id for case in split.unused_test}
    retained = manifest.held_out_ids | manifest.development_ids | manifest.retrieval_ids
    if len(unused_ids) != len(split.unused_test) or unused_ids & retained:
        raise ValueError("Duplicate or overlapping unused_test IDs")
    if manifest.strategy == "combined_stratified" and unused_ids:
        raise ValueError("Combined split must have an empty unused_test partition")
    for name, cases in partitions.items():
        key = "golden_candidate_pool" if name == "held_out" else name
        count = report["splits"].get(key)
        if type(count) is not int or count != len(cases):
            raise ValueError(f"Preprocessing count disagrees with {name} partition")
    _verify_distributions(partitions, report, manifest.strategy)
    if (
        type(split.seed) is not int
        or type(report.get("schema_version")) is not int
        or report["schema_version"] != 1
    ):
        raise ValueError("Unsupported DATA-05 report schema or invalid split seed")
    if not all(
        isinstance(s, str) and s.strip()
        for s in (report.get("source_dataset"), manifest.source_revision)
    ):
        raise ValueError("Missing DATA-05 source provenance")
    cleaning = asdict(DEFAULT_CLEANING_CONFIG)
    cleaning["valid_verdicts"] = list(cleaning["valid_verdicts"])
    if (
        report.get("cleaning_config") != cleaning
        or report.get("consensus_threshold") != 0.70
    ):
        raise ValueError("Unsupported DATA-05 cleaning or consensus configuration")
    expected = split_manifest_id(
        {
            name: sorted(cases, key=lambda c: c.post_id)
            for name, cases in partitions.items()
        },
        source_revision=manifest.source_revision,
        seed=split.seed,
        strategy=manifest.strategy,
        golden_minimums=report["golden_minimums"],
        development_minimums=report["development_minimums"],
    )
    if manifest.manifest_id != expected:
        raise ValueError(
            "Split manifest fingerprint differs from the exported records or policy"
        )


def load_prepared(output_dir: Path, *, strict: bool = False) -> PreparedData:
    """Restore DATA-05 output. Strict mode also verifies its content fingerprint."""
    manifest_data = json.loads((output_dir / "split_manifest.json").read_text("utf-8"))
    manifest = _manifest_from_json(manifest_data)
    report = json.loads((output_dir / "preprocessing_report.json").read_text("utf-8"))
    held_out = _read_jsonl(output_dir / "golden_pool.jsonl", AITACase)
    development = _read_jsonl(output_dir / "development.jsonl", AITACase)
    retrieval = _read_jsonl(output_dir / "rag_candidates.jsonl", AITACase)
    unused = _read_jsonl(output_dir / "unused_test.jsonl", AITACase)
    sources = _read_jsonl(output_dir / "golden_source_rows.jsonl", NormalizedAITACase)
    partition_ids = (
        frozenset(c.post_id for c in held_out),
        frozenset(c.post_id for c in development),
        frozenset(c.post_id for c in retrieval),
    )
    if partition_ids != (
        manifest.held_out_ids,
        manifest.development_ids,
        manifest.retrieval_ids,
    ) or manifest.partition_sizes != tuple(map(len, partition_ids)):
        raise ValueError("Saved partitions disagree with the split manifest")
    if sum(map(len, (held_out, development, retrieval))) != sum(map(len, partition_ids)):
        raise ValueError("Duplicate IDs found in saved partitions")
    if any(partition_ids[i] & partition_ids[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Saved partitions overlap")
    source_map = {s.post_id: s for s in sources}
    if len(source_map) != len(sources) or source_map.keys() != manifest.held_out_ids:
        raise ValueError("Golden source rows don't match the held-out partition")
    if report["manifest_id"] != manifest.manifest_id or report["source_revision"] != manifest.source_revision:
        raise ValueError("Preparation report disagrees with the manifest")
    splits = SplitResult(held_out, development, retrieval, unused, manifest, report["seed"])
    if strict:
        _verify_export(manifest_data, splits, report)
    return PreparedData(splits, source_map, report)


