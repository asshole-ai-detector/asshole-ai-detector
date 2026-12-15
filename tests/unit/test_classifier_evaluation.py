"""Offline unit tests for CLF-03 AITA development evaluation & CLI."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from asshole_ai_detector.classifier.calibration import load_calibration
from asshole_ai_detector.classifier.evaluation import (
    development_input_text,
    evaluate_development_predictions,
    extract_development_cases,
    stratified_calibration_split,
    summarize_info_behavior,
    summarize_token_lengths,
    verify_checkpoint_development_provenance,
)
from asshole_ai_detector.classifier.predict import logits_to_classify_verdict_output
from asshole_ai_detector.classifier.training import TrainingConfig, save_checkpoint
from asshole_ai_detector.schemas.case import (
    VERDICTS,
    AITACase,
    AITAComment,
    DerivedFields,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_classifier.py"


def make_case(post_id: str, verdict: str, *, disputed: bool = False) -> AITACase:
    other = next(v for v in VERDICTS if v != verdict)
    comments = [
        AITAComment(
            comment_id=f"{post_id}#{rank}",
            rank=rank,
            verdict=other if disputed and rank > 3 else verdict,
            text="Synthetic comment text.",
        )
        for rank in range(1, 6)
    ]
    return AITACase(
        post_id=post_id,
        title=f"Title {post_id}",
        text=" ".join(["story"] * 60),
        url=f"https://example.com/{post_id}",
        valid_comments=comments,
        derived_fields=DerivedFields.from_comments(comments),
    )


def test_extract_development_cases_sorts_and_rejects_golden_overlap():
    c2 = make_case("p2", "NTA")
    c1 = make_case("p1", "YTA")
    prepared = SimpleNamespace(
        splits=SimpleNamespace(
            development=[c2, c1],
            manifest=SimpleNamespace(held_out_ids=frozenset({"g1"})),
        )
    )
    assert [c.post_id for c in extract_development_cases(prepared)] == ["p1", "p2"]

    leaking = SimpleNamespace(
        splits=SimpleNamespace(
            development=[c1, c2],
            manifest=SimpleNamespace(held_out_ids=frozenset({"p1"})),
        )
    )
    with pytest.raises(ValueError, match="Golden"):
        extract_development_cases(leaking)


def test_summarize_token_lengths_counts_truncations():
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=True: text.split())
    stats = summarize_token_lengths(
        ["one two three", "a " * 600],
        tokenizer,
        max_length=512,
    )
    assert stats["count"] == 2
    assert stats["truncated_count"] == 1
    assert stats["truncated_rate"] == pytest.approx(0.5)
    assert stats["max_tokens"] == 600


def test_stratified_calibration_split_is_deterministic_and_balanced():
    labels = ["NTA"] * 4 + ["YTA"] * 4 + ["ESH"] * 2 + ["NAH"] * 2
    fit1, eval1 = stratified_calibration_split(labels, fit_fraction=0.5, seed=42)
    fit2, eval2 = stratified_calibration_split(labels, fit_fraction=0.5, seed=42)
    assert (fit1, eval1) == (fit2, eval2)
    assert set(fit1).isdisjoint(eval1)
    assert len(fit1) == 6 and len(eval1) == 6

    all_fit, empty_eval = stratified_calibration_split(labels, fit_fraction=1.0, seed=42)
    assert all_fit == list(range(len(labels)))
    assert empty_eval == []

    with pytest.raises(ValueError, match="fit_fraction"):
        stratified_calibration_split(labels, fit_fraction=0.0)
    with pytest.raises(ValueError, match="seed"):
        stratified_calibration_split(labels, seed=True)


def test_evaluate_development_predictions_computes_metrics_calibration_and_info():
    cases = [
        make_case("c01", "NTA"),
        make_case("c02", "NTA"),
        make_case("c03", "YTA"),
        make_case("c04", "YTA"),
        make_case("c05", "ESH"),
        make_case("c06", "ESH"),
        make_case("c07", "NAH"),
        make_case("c08", "NAH"),
        make_case("d01", "NTA", disputed=True),
        make_case("d02", "YTA", disputed=True),
    ]
    # Overconfident logits with a couple of errors + high-INFO disputed case.
    logits = [
        [7.0, 0.0, 0.0, 0.0, 0.0],  # c01 NTA correct
        [0.0, 7.0, 0.0, 0.0, 0.0],  # c02 NTA wrong
        [0.0, 7.0, 0.0, 0.0, 0.0],  # c03 YTA correct
        [0.0, 7.0, 0.0, 0.0, 0.0],  # c04 YTA correct
        [0.0, 0.0, 7.0, 0.0, 0.0],  # c05 ESH correct
        [0.0, 0.0, 7.0, 0.0, 2.0],  # c06 ESH correct, INFO #2
        [0.0, 0.0, 0.0, 7.0, 0.0],  # c07 NAH correct
        [0.0, 0.0, 0.0, 0.0, 7.0],  # c08 NAH predicted INFO (counts as error)
        [0.5, 0.4, 0.0, 0.0, 3.0],  # d01 DISPUTED, INFO #1
        [1.0, 0.9, 0.0, 0.0, 0.0],  # d02 DISPUTED
    ]

    report, rows, params = evaluate_development_predictions(
        cases,
        logits,
        manifest_id="3d9a3091manifest",
        fit_fraction=0.5,
        seed=42,
        num_bins=5,
    )

    assert report["partition"] == "development"
    assert report["golden_data_used"] is False
    assert report["classification"]["n_consensus"] == 8
    assert report["classification"]["n_disputed"] == 2
    assert report["classification"]["accuracy"] == pytest.approx(6 / 8)
    assert report["classification"]["confusion"]["NAH"]["INFO"] == 1
    assert report["calibration"]["eval_fold"] is not None
    assert params.fitted_on_partition == "development"
    assert params.source_manifest_id == "3d9a3091manifest"

    # High-INFO interaction metrics captured on consensus + disputed cases.
    info_before = report["info_behavior"]["before_calibration"]
    assert info_before["info_top_two_margin_interaction"]["consensus"]["info_in_top_two_count"] == 2
    assert info_before["info_top_two_margin_interaction"]["disputed"]["info_predicted_count"] == 1

    # Private prediction rows contain IDs/scores only, never story text.
    assert len(rows) == len(cases)
    assert all("text" not in row and "title" not in row for row in rows)
    assert development_input_text(cases[0]).startswith("Title c01\n")


def test_summarize_info_behavior_validates_lengths():
    out = logits_to_classify_verdict_output([1.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="equal non-zero"):
        summarize_info_behavior([out], [])


def _load_eval_script():
    return runpy.run_path(str(SCRIPT), run_name="not_main")["main"].__globals__


def test_evaluate_cli_validates_args_and_saves_calibration(monkeypatch, tmp_path):
    script = _load_eval_script()
    checkpoint = tmp_path / "best"
    save_checkpoint(Mock(), Mock(), checkpoint, TrainingConfig(), [])

    out_dir = tmp_path / "eval_out"
    non_empty = tmp_path / "used"
    non_empty.mkdir()
    (non_empty / "existing.json").write_text("{}", encoding="utf-8")

    # Rejects non-empty output dir and bad batch-size / fit-fraction.
    for extra in (
        ["--output-dir", str(non_empty)],
        ["--output-dir", str(out_dir), "--batch-size", "0"],
        ["--output-dir", str(out_dir), "--fit-fraction", "1.5"],
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluate_classifier.py",
                "--checkpoint-dir",
                str(checkpoint),
                "--aita-prepared-dir",
                str(tmp_path / "aita"),
                *extra,
            ],
        )
        with pytest.raises(SystemExit):
            script["main"]()

    # Happy path with --save-calibration using mocked prepared data & service.
    dev_cases = [
        make_case("c1", "NTA"),
        make_case("c2", "NTA"),
        make_case("c3", "YTA"),
        make_case("c4", "YTA"),
        make_case("d1", "NTA", disputed=True),
    ]
    fake_prepared = SimpleNamespace(
        splits=SimpleNamespace(
            development=dev_cases,
            manifest=SimpleNamespace(
                manifest_id="3d9a3091manifest",
                held_out_ids=frozenset({"g1"}),
            ),
        )
    )
    fake_service = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda text, add_special_tokens=True: text.split()),
        max_length=512,
        device="cpu",
        is_calibrated=False,
        metadata={
            "training_config": {"max_length": 512},
            "run_info": {
                "aita_overlap": {
                    "status": "checked_exact_ids_and_text",
                    "manifest_id": "3d9a3091manifest",
                }
            },
        },
        predict_logits=lambda texts, batch_size: [
            [6.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 0.0, 0.0],
            [1.0, 0.5, 0.0, 0.0, 2.0],
        ],
    )

    monkeypatch.setitem(script, "load_prepared", lambda path, strict: fake_prepared)
    monkeypatch.setitem(script, "load_classifier_service", lambda *a, **k: fake_service)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_classifier.py",
            "--checkpoint-dir",
            str(checkpoint),
            "--aita-prepared-dir",
            str(tmp_path / "aita"),
            "--output-dir",
            str(out_dir),
            "--fit-fraction",
            "0.5",
            "--save-calibration",
        ],
    )

    script["main"]()

    assert (out_dir / "evaluation_report.json").is_file()
    assert (out_dir / "dev_predictions.jsonl").is_file()
    loaded_cal = load_calibration(checkpoint)
    assert loaded_cal.fitted_on_partition == "development"
    assert loaded_cal.source_manifest_id == "3d9a3091manifest"
    report = json.loads((out_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["checkpoint_metadata"]["probabilities_calibrated_after_run"] is True
    assert report["provenance_check"]["status"] == "verified_exact_manifest_match"
    assert report["provenance_check"]["compatible"] is True
    assert report["golden_data_used"] is False


def test_verify_checkpoint_development_provenance_rejects_missing_or_unchecked():
    with pytest.raises(ValueError, match="missing run_info"):
        verify_checkpoint_development_provenance({}, development_manifest_id="m1")

    with pytest.raises(ValueError, match="missing run_info.aita_overlap"):
        verify_checkpoint_development_provenance(
            {"run_info": {}}, development_manifest_id="m1"
        )

    for bad_status in (None, "not_checked", "unknown_jsonl_input"):
        with pytest.raises(ValueError, match="without verified AITA"):
            verify_checkpoint_development_provenance(
                {
                    "run_info": {
                        "aita_overlap": {"status": bad_status, "manifest_id": "m1"}
                    }
                },
                development_manifest_id="m1",
            )

    with pytest.raises(ValueError, match="missing manifest_id"):
        verify_checkpoint_development_provenance(
            {
                "run_info": {
                    "aita_overlap": {
                        "status": "checked_exact_ids_and_text",
                        "manifest_id": None,
                    }
                }
            },
            development_manifest_id="m1",
        )


def test_verify_checkpoint_development_provenance_cross_manifest_compatibility():
    c1 = make_case("c1", "NTA")
    c2 = make_case("c2", "YTA")
    g1 = make_case("g1", "ESH")
    unseen = make_case("c_new", "NAH")

    ckpt_meta = {
        "run_info": {
            "aita_overlap": {
                "status": "checked_exact_ids_and_text",
                "manifest_id": "train_manifest_a",
            }
        }
    }

    # Exact match passes directly without needing training_aita_prepared.
    exact = verify_checkpoint_development_provenance(
        ckpt_meta, development_manifest_id="train_manifest_a"
    )
    assert exact["status"] == "verified_exact_manifest_match"

    # Different manifest without training export fails closed.
    with pytest.raises(ValueError, match="manifest mismatch"):
        verify_checkpoint_development_provenance(
            ckpt_meta,
            development_manifest_id="eval_manifest_b",
            development_cases=[c1, c2],
        )

    # Wrong training export manifest fails closed.
    wrong_training = SimpleNamespace(
        splits=SimpleNamespace(
            held_out=[g1],
            development=[c1, c2],
            manifest=SimpleNamespace(manifest_id="other_manifest"),
        )
    )
    with pytest.raises(ValueError, match="does not match"):
        verify_checkpoint_development_provenance(
            ckpt_meta,
            development_manifest_id="eval_manifest_b",
            development_cases=[c1, c2],
            training_aita_prepared=wrong_training,
        )

    # Matching training export that excluded all evaluated dev cases (across held_out + dev) passes.
    compatible_training = SimpleNamespace(
        splits=SimpleNamespace(
            held_out=[g1, c2],
            development=[c1],
            manifest=SimpleNamespace(manifest_id="train_manifest_a"),
        )
    )
    compat = verify_checkpoint_development_provenance(
        ckpt_meta,
        development_manifest_id="eval_manifest_b",
        development_cases=[c1, c2],
        training_aita_prepared=compatible_training,
    )
    assert compat["status"] == "verified_compatible_manifest_exclusions"
    assert compat["verified_development_cases"] == 2

    # If any evaluated dev case was NOT excluded by training manifest, fail closed.
    with pytest.raises(ValueError, match="Incompatible checkpoint/development provenance"):
        verify_checkpoint_development_provenance(
            ckpt_meta,
            development_manifest_id="eval_manifest_b",
            development_cases=[c1, unseen],
            training_aita_prepared=compatible_training,
        )


def test_evaluate_cli_blocks_calibration_on_missing_or_incompatible_provenance(
    monkeypatch, tmp_path
):
    script = _load_eval_script()
    checkpoint = tmp_path / "best"
    save_checkpoint(Mock(), Mock(), checkpoint, TrainingConfig(), [])

    dev_cases = [
        make_case("c1", "NTA"),
        make_case("c2", "NTA"),
        make_case("c3", "YTA"),
        make_case("c4", "YTA"),
    ]
    eval_prepared = SimpleNamespace(
        splits=SimpleNamespace(
            development=dev_cases,
            held_out=[],
            manifest=SimpleNamespace(
                manifest_id="eval_manifest_b",
                held_out_ids=frozenset(),
            ),
        )
    )
    train_prepared = SimpleNamespace(
        splits=SimpleNamespace(
            development=dev_cases,
            held_out=[],
            manifest=SimpleNamespace(
                manifest_id="train_manifest_a",
                held_out_ids=frozenset(),
            ),
        )
    )
    predict_called = False

    def fake_predict(texts, batch_size):
        nonlocal predict_called
        predict_called = True
        return [
            [6.0, 0.0, 0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 0.0, 0.0],
            [0.0, 6.0, 0.0, 0.0, 0.0],
        ]

    # 1. Missing provenance -> fails before inference and never writes calibration.json.
    bad_service = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda text, add_special_tokens=True: text.split()),
        max_length=512,
        device="cpu",
        is_calibrated=False,
        metadata={"training_config": {"max_length": 512}, "run_info": {}},
        predict_logits=fake_predict,
    )
    monkeypatch.setitem(script, "load_prepared", lambda path, strict: eval_prepared)
    monkeypatch.setitem(script, "load_classifier_service", lambda *a, **k: bad_service)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_classifier.py",
            "--checkpoint-dir",
            str(checkpoint),
            "--aita-prepared-dir",
            str(tmp_path / "eval_aita"),
            "--output-dir",
            str(tmp_path / "out_fail"),
            "--save-calibration",
        ],
    )
    with pytest.raises(ValueError, match="missing run_info.aita_overlap"):
        script["main"]()
    assert predict_called is False
    assert not (checkpoint / "calibration.json").exists()

    # 2. Cross-manifest with verified --training-aita-prepared-dir -> succeeds.
    cross_service = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda text, add_special_tokens=True: text.split()),
        max_length=512,
        device="cpu",
        is_calibrated=False,
        metadata={
            "training_config": {"max_length": 512},
            "run_info": {
                "aita_overlap": {
                    "status": "checked_exact_ids_and_text",
                    "manifest_id": "train_manifest_a",
                }
            },
        },
        predict_logits=fake_predict,
    )
    eval_dir = tmp_path / "eval_aita"
    train_dir = tmp_path / "train_aita"

    def load_by_path(path, strict):
        return train_prepared if Path(path) == train_dir else eval_prepared

    monkeypatch.setitem(script, "load_prepared", load_by_path)
    monkeypatch.setitem(script, "load_classifier_service", lambda *a, **k: cross_service)
    out_ok = tmp_path / "out_cross"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_classifier.py",
            "--checkpoint-dir",
            str(checkpoint),
            "--aita-prepared-dir",
            str(eval_dir),
            "--training-aita-prepared-dir",
            str(train_dir),
            "--output-dir",
            str(out_ok),
            "--save-calibration",
        ],
    )
    script["main"]()
    report = json.loads((out_ok / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["provenance_check"]["status"] == "verified_compatible_manifest_exclusions"
    assert (checkpoint / "calibration.json").is_file()
