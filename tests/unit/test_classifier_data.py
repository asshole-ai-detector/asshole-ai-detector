"""CLF-01 tests use synthetic Scruples-shaped records, never HF downloads."""

import json

import pytest

from asshole_ai_detector.classifier.data import (
    LABEL_TO_ID,
    LABELS,
    SOURCE_LABELS,
    SOURCE_TO_LABEL,
    RejectedRow,
    ScruplesRecord,
    aita_text_fingerprint,
    export_scruples,
    load_classifier_records,
    map_label,
    prepare_row,
    prepare_scruples,
    text_fingerprint,
    tokenize_for_roberta,
)
from asshole_ai_detector.data.cleaning import normalize_text


def row(identifier, post_id, source_label="AUTHOR", **overrides):
    value = {
        "id": identifier,
        "post_id": post_id,
        "title": f"AITA for {identifier}?",
        "text": f"I had a discussion about {identifier} and wondered what was fair.",
        "label": source_label,
        "label_scores": {
            name: 7 if name == source_label else 0 for name in SOURCE_LABELS
        },
    }
    value.update(overrides)
    return value


def raw_splits():
    return {
        "train": [row("train1", "abc101", "AUTHOR"), row("train2", "abc102", "INFO")],
        "validation": [row("dev1", "abc103", "OTHER")],
        "test": [row("test1", "abc104", "NOBODY")],
    }


@pytest.mark.parametrize("source_label,expected", list(SOURCE_TO_LABEL.items()))
def test_source_label_mapping(source_label, expected):
    scores = {name: 8 if name == source_label else 0 for name in SOURCE_LABELS}
    assert map_label(source_label, scores) == expected
    prepared = prepare_row(row("id", "post123", source_label), "train")
    assert prepared.label == expected
    assert prepared.label_id == LABEL_TO_ID[expected]
    assert LABELS[prepared.label_id] == expected


def test_text_preparation_preserves_case_and_unescapes_html():
    example = row(
        "fancy", "post123", "OTHER",
        title="  Hello &amp; goodbye? ", text="Some  text.\r\n\r\nAnother paragraph.  "
    )
    item = prepare_row(example, "train")
    assert item.text == "Hello & goodbye?\nSome text.\n\nAnother paragraph."
    assert text_fingerprint(item.text) == text_fingerprint(item.text.upper())


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"label": "INVALID"}, "unsupported_label"),
        ({"id": ""}, "missing_source_id"),
        ({"post_id": ""}, "missing_post_id"),
        ({"text": " "}, "missing_text"),
        ({"label_scores": None}, "invalid_label_scores"),
        ({"label_scores": {"AUTHOR": -1}}, "invalid_label_scores"),
        ({"label_scores": {key: 0 for key in SOURCE_LABELS}}, "no_votes"),
        (
            {
                "label_scores": {
                    key: (7 if key == "OTHER" else 0) for key in SOURCE_LABELS
                }
            },
            "label_score_mismatch",
        ),
        (
            {
                "label_scores": {
                    key: (7 if key in ("AUTHOR", "OTHER") else 0)
                    for key in SOURCE_LABELS
                }
            },
            "ambiguous_tie",
        ),
    ],
)
def test_rejected_record_reasons(change, reason):
    bad = row("bad", "post100")
    bad.update(change)
    with pytest.raises(RejectedRow) as exc:
        prepare_row(bad, "train")
    assert exc.value.reason == reason


def test_preserves_source_partitions_and_reports_all_classes():
    prepared = prepare_scruples(raw_splits())
    assert set(prepared.records) == {"train", "validation", "test"}
    assert [r.label for r in prepared.records["train"]] == ["YTA", "INFO"]
    assert [r.label for r in prepared.records["validation"]] == ["NTA"]
    assert [r.label for r in prepared.records["test"]] == ["NAH"]
    for split, records in prepared.records.items():
        assert all(record.source_split == split for record in records)
        stats = prepared.report["splits"][split]
        assert stats["input_rows"] == len(records)
        assert stats["accepted_rows"] == len(records)
        assert sum(stats["class_counts"].values()) == len(records)
    assert prepared.report["aita_overlap"]["status"] == "not_checked"


def test_deduplicates_without_leaking_validation_or_test_into_train():
    raw = raw_splits()
    raw["train"].extend([
        # Cross-partition post ID; validation wins over train.
        row("train-duplicate-post", "abc103", "AUTHOR"),
        # Cross-partition identical story; test wins over train.
        row("train-duplicate-text", "xyz122", "AUTHOR", title="AITA for test1?",
            text="I had a discussion about test1 and wondered what was fair."),
        # Within-train repeated source ID.
        row("train1", "zzz999", "AUTHOR"),
    ])
    prepared = prepare_scruples(raw)
    reasons = prepared.report["splits"]["train"]["reject_reasons"]
    assert reasons["duplicate_post_id"] == 1
    assert reasons["duplicate_text"] == 1
    assert reasons["duplicate_source_id"] == 1
    assert len(prepared.records["train"]) == 2
    assert len(prepared.records["validation"]) == 1
    assert len(prepared.records["test"]) == 1


def test_order_independence_and_reported_rejections():
    raw = raw_splits()
    raw["train"].append(row("bad", "abc199", "BOGUS"))
    first = prepare_scruples(raw)
    second = prepare_scruples(
        {name: list(reversed(rows)) for name, rows in raw.items()}
    )
    assert first == second
    assert first.report["splits"]["train"]["reject_reasons"] == {"unsupported_label": 1}


def test_aita_exclusions_keep_nonempty_train_and_record_status():
    raw = raw_splits()
    raw["train"].append(row("train3", "abc105", "EVERYBODY"))
    protected_text = text_fingerprint(
        "AITA for train2?\nI had a discussion about train2 and wondered what was fair."
    )
    prepared = prepare_scruples(
        raw,
        protected_post_ids={"abc101"},
        protected_text_fingerprints={protected_text},
        aita_manifest_id="synthetic-aita-manifest",
    )
    assert [r.post_id for r in prepared.records["train"]] == ["abc105"]
    assert prepared.report["splits"]["train"]["reject_reasons"] == {
        "aita_heldout_or_development_overlap": 2
    }
    assert prepared.report["aita_overlap"]["status"] == "checked_exact_ids_and_text"
    assert prepared.report["aita_overlap"]["manifest_id"] == "synthetic-aita-manifest"


def test_aita_overlap_uses_data02_cleaning_for_urls_and_mentions():
    raw = raw_splits()
    story = row(
        "link-story",
        "unprotected-post",
        title="AITA for sharing links?",
        text=(
            "I asked u/alice for advice. "
            "Read [the evidence](https://example.com/a) "
            "and https://example.com/b before answering."
        ),
    )
    raw["train"].append(story)
    original = f"{story['title']}\n{story['text']}"
    aita_cleaned = normalize_text(original)

    # Old casefold/whitespace-only hashing would not detect this overlap.
    assert text_fingerprint(original) != text_fingerprint(aita_cleaned)
    prepared = prepare_scruples(
        raw,
        protected_text_fingerprints={aita_text_fingerprint(aita_cleaned)},
    )
    assert all(
        record.post_id != "unprotected-post"
        for record in prepared.records["train"]
    )
    assert prepared.report["splits"]["train"]["reject_reasons"] == {
        "aita_heldout_or_development_overlap": 1,
    }


def test_protected_id_blocks_copies_even_in_earlier_splits():
    raw = raw_splits()
    original = row(
        "protected-source", "golden-post", title="A shared title",
        text="An edited version of the protected AITA story.",
    )
    copy = row(
        "duplicate-source", "different-post", title="A shared title",
        text="An edited version of the protected AITA story.",
    )
    # The test partition is processed BEFORE the protected train record.
    raw["test"].append(copy)
    raw["train"].append(original)

    # One-shot iterators verify the two-pass implementation doesn't consume
    # the source splits on its first pass and silently lose their records.
    sources = {split: iter(records) for split, records in raw.items()}
    prepared = prepare_scruples(
        sources,
        protected_post_ids={"golden-post"},
        protected_text_fingerprints={
            aita_text_fingerprint("Different text in the original AITA export.")
        },
    )
    assert all(
        record.post_id != "golden-post"
        for record in prepared.records["train"]
    )
    assert all(
        record.post_id != "different-post"
        for record in prepared.records["test"]
    )
    assert prepared.report["splits"]["train"]["reject_reasons"] == {
        "aita_heldout_or_development_overlap": 1,
    }
    assert prepared.report["splits"]["test"]["reject_reasons"] == {
        "aita_heldout_or_development_overlap": 1,
    }


def test_export_reload_refuse_overwrite_and_detect_tampering(tmp_path):
    prepared = prepare_scruples(raw_splits())
    output = tmp_path / "classifier_data"
    export_scruples(prepared, output)
    for split in ("train", "validation", "test"):
        assert load_classifier_records(output, split) == prepared.records[split]
    manifest = json.loads((output / "classifier_manifest.json").read_text())
    assert len(manifest["manifest_id"]) == 64
    assert manifest["source_revision"] == prepared.report["source_revision"]
    with pytest.raises(FileExistsError):
        export_scruples(prepared, output)
    path = output / "classifier_train.jsonl"
    path.write_text(path.read_text().replace("train1", "changed"))
    with pytest.raises(ValueError, match="fingerprint"):
        load_classifier_records(output, "train")


def test_export_is_reproducible(tmp_path):
    first = prepare_scruples(raw_splits())
    second = prepare_scruples(
        {key: list(reversed(rows)) for key, rows in raw_splits().items()}
    )
    export_scruples(first, tmp_path / "a")
    export_scruples(second, tmp_path / "b")
    names = (
        "classifier_train.jsonl",
        "classifier_validation.jsonl",
        "classifier_test.jsonl",
        "preprocessing_report.json",
        "classifier_manifest.json",
    )
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()


def test_incompatible_contract_and_partition_rejected():
    with pytest.raises(ValueError, match="partitions"):
        prepare_scruples({"train": [], "validation": []})
    with pytest.raises(ValueError, match="pinned"):
        prepare_scruples(raw_splits(), source_revision="main")
    record = prepare_row(row("id", "post123"), "train")
    bad = record.model_dump()
    bad["label_id"] = 4
    with pytest.raises(ValueError, match="label_id"):
        ScruplesRecord.model_validate(bad)


def test_roberta_handoff_respects_512_token_limit():
    record = prepare_row(row("id", "post123"), "train")

    class StubTokenizer:
        def __call__(self, text, *, truncation, max_length, padding):
            assert text == record.text
            assert (truncation, max_length, padding) == (True, 512, False)
            return {"input_ids": list(range(512)), "attention_mask": [1] * 512}

    encoded = tokenize_for_roberta(record, StubTokenizer())
    assert isinstance(encoded["input_ids"], list)
    assert len(encoded["input_ids"]) == 512
    assert encoded["labels"] == 1

    class BrokenTokenizer:
        def __call__(self, text, *, truncation, max_length, padding):
            return {"input_ids": list(range(513)), "attention_mask": [1] * 513}

    with pytest.raises(ValueError, match="512"):
        tokenize_for_roberta(record, BrokenTokenizer())


def test_non_mapping_source_record_is_reported():
    samples = raw_splits()
    samples["train"].append(None)
    prepared = prepare_scruples(samples)
    assert prepared.report["splits"]["train"]["reject_reasons"] == {"invalid_row": 1}


def test_cli_with_mocked_hf_loader_no_network(tmp_path, monkeypatch):
    import runpy
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    project_root = Path(__file__).resolve().parents[2]
    script = project_root / "scripts" / "prepare_classifier_data.py"
    config = project_root / "configs" / "default.yaml"
    output = tmp_path / "prepared"

    def mocked_load_dataset(name, *, revision, data_files):
        assert name == "tasksource/scruples"
        assert len(revision) == 40
        assert data_files["validation"] == "dev.scruples-anecdotes.jsonl"
        return raw_splits()

    monkeypatch.setitem(
        sys.modules, "datasets", SimpleNamespace(load_dataset=mocked_load_dataset)
    )
    monkeypatch.setattr(
        sys, "argv", [str(script), "--config", str(config), "--output-dir", str(output)]
    )
    runpy.run_path(str(script), run_name="__main__")
    assert len(load_classifier_records(output, "train")) == 2
    assert (output / "classifier_manifest.json").exists()
    with pytest.raises(FileExistsError):
        runpy.run_path(str(script), run_name="__main__")
