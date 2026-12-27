"""Tests for the CLF-02 training script helpers (no torch or model needed)."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "train_classifier.py"
spec = importlib.util.spec_from_file_location("train_classifier", SCRIPT)
train_classifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_classifier)


def write_lines(path: Path, *lines: str, bom: bool = False) -> Path:
    path.write_text(("﻿" if bom else "") + "\n".join(lines), encoding="utf-8")
    return path


def test_load_jsonl_reads_text_and_label_and_skips_blank_lines(tmp_path):
    path = write_lines(
        tmp_path / "train.jsonl",
        json.dumps({"text": "A story", "label": "NTA", "extra": 1}),
        "",
        json.dumps({"text": "Another", "label": "INFO"}),
        bom=True,  # A UTF-8 BOM (e.g. from Windows editors) is accepted.
    )

    assert train_classifier.load_jsonl(path) == [
        {"text": "A story", "label": "NTA"},
        {"text": "Another", "label": "INFO"},
    ]


@pytest.mark.parametrize(
    ("line", "error", "message"),
    [
        ("[1, 2]", TypeError, "expected JSON object"),
        (json.dumps({"text": "  ", "label": "NTA"}), ValueError, "missing text"),
        (json.dumps({"text": "Story", "label": "AUTHOR"}), ValueError, "invalid"),
    ],
)
def test_load_jsonl_rejects_bad_rows_with_line_numbers(tmp_path, line, error, message):
    path = write_lines(tmp_path / "bad.jsonl", line)
    with pytest.raises(error, match=f"bad.jsonl:1: {message}"):
        train_classifier.load_jsonl(path)


def test_load_jsonl_rejects_an_empty_file(tmp_path):
    with pytest.raises(ValueError, match="No usable examples"):
        train_classifier.load_jsonl(write_lines(tmp_path / "empty.jsonl", ""))


@pytest.mark.parametrize(
    "variant",
    [
        "Title\nMy story &amp; more",  # HTML entity
        "  title\n\nmy   story & more ",  # case and whitespace
    ],
)
def test_exact_overlap_catches_normalized_variants(variant):
    train = [{"text": "Title\nMy story & more", "label": "NTA"}]
    with pytest.raises(ValueError, match="overlap: 1"):
        train_classifier.check_no_exact_overlap(train, [{"text": variant, "label": "YTA"}])


def test_different_stories_do_not_overlap():
    train_classifier.check_no_exact_overlap(
        [{"text": "One story", "label": "NTA"}],
        [{"text": "Another story", "label": "NTA"}],
    )


def write_manifest(directory: Path, status: str) -> Path:
    manifest = {"manifest_id": "abc123", "aita_overlap": {"status": status}}
    (directory / "classifier_manifest.json").write_text(json.dumps(manifest))
    return directory


def test_prepared_manifest_provenance_is_recorded(tmp_path):
    info = train_classifier.read_prepared_manifest(
        write_manifest(tmp_path, "checked_exact_ids_and_text")
    )
    assert info == {
        "prepared_manifest_id": "abc123",
        "aita_overlap": {"status": "checked_exact_ids_and_text"},
    }


def test_unchecked_overlap_fails_unless_explicitly_allowed(tmp_path, capsys):
    directory = write_manifest(tmp_path, "not_checked")
    with pytest.raises(ValueError, match="--aita-prepared-dir"):
        train_classifier.read_prepared_manifest(directory)

    info = train_classifier.read_prepared_manifest(
        directory, allow_unchecked_overlap=True
    )
    assert info["aita_overlap"]["status"] == "not_checked"
    assert "WARNING" in capsys.readouterr().out


def test_resolve_device_handles_auto_cpu_and_missing_cuda():
    from types import SimpleNamespace

    cpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    gpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))

    assert train_classifier.resolve_device("auto", cpu_torch) == "cpu"
    assert train_classifier.resolve_device("auto", gpu_torch) == "cuda"
    assert train_classifier.resolve_device("cpu", gpu_torch) == "cpu"
    with pytest.raises(RuntimeError, match="CUDA not detected"):
        train_classifier.resolve_device("cuda", cpu_torch)

