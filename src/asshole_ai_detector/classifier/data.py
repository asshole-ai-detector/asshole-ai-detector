"""Deterministic Scruples -> five-class classifier data preparation (CLF-01).

No model/tokenizer download or RoBERTa training happens in this module.
Source train/dev/test boundaries are preserved; exact duplicate source IDs,
post IDs and story texts are removed from lower-priority partitions.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from asshole_ai_detector.data.cleaning import normalize_text
from asshole_ai_detector.schemas.annotation import ClassifierLabel

SOURCE_DATASET = "tasksource/scruples"
SOURCE_REVISION = "3d8d825514313041584e63c56edc7f87ca1a5a93"
SOURCE_LABELS = ("AUTHOR", "OTHER", "EVERYBODY", "NOBODY", "INFO")
LABELS = ("NTA", "YTA", "ESH", "NAH", "INFO")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
SOURCE_TO_LABEL: dict[str, ClassifierLabel] = {
    "AUTHOR": "YTA",
    "OTHER": "NTA",
    "EVERYBODY": "ESH",
    "NOBODY": "NAH",
    "INFO": "INFO",
}
SPLITS = ("train", "validation", "test")
# Preserve both held-out partitions before training if exact duplicates exist.
DEDUP_PRIORITY = ("test", "validation", "train")
TOKENIZER_MAX_LENGTH = 512


class ScruplesRecord(BaseModel):
    """Validated CLF-02 input; labels follow configs/default.yaml order."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_id: str = Field(min_length=1)
    post_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    label: ClassifierLabel
    label_id: int = Field(ge=0, le=4)
    source_label: Literal["AUTHOR", "OTHER", "EVERYBODY", "NOBODY", "INFO"]
    source_split: Literal["train", "validation", "test"]
    label_scores: dict[str, int]

    @model_validator(mode="after")
    def consistent_mapping(self) -> ScruplesRecord:
        if self.label != SOURCE_TO_LABEL[self.source_label]:
            raise ValueError("Mapped label differs from source_label")
        if self.label_id != LABEL_TO_ID[self.label]:
            raise ValueError("label_id differs from canonical label order")
        if set(self.label_scores) != set(SOURCE_LABELS) or any(
            type(value) is not int or value < 0 for value in self.label_scores.values()
        ):
            raise ValueError("Invalid source label_scores")
        return self


class RejectedRow(ValueError):
    """Source record rejected with a stable, reportable reason."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def clean_text(value: Any) -> str:
    """Unescape HTML, preserve paragraph boundaries and original casing."""
    if not isinstance(value, str):
        return ""
    text = html.unescape(value).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def text_fingerprint(text: str) -> str:
    """SHA-256 of a casefolded, whitespace-collapsed text (exact-text guard)."""
    normalized = " ".join(clean_text(text).casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def aita_text_fingerprint(text: str) -> str:
    """Compare against DATA-02 cleaned AITA stories without altering model inputs."""
    return text_fingerprint(normalize_text(text))


def map_label(source_label: Any, scores: Any) -> ClassifierLabel:
    """Require an unambiguous source plurality; never invent INFO labels."""
    if not isinstance(source_label, str) or source_label not in SOURCE_TO_LABEL:
        raise RejectedRow("unsupported_label")
    if not isinstance(scores, Mapping) or set(scores) != set(SOURCE_LABELS) or any(
        type(value) is not int or value < 0 for value in scores.values()
    ):
        raise RejectedRow("invalid_label_scores")
    top = max(scores.values())
    if top == 0:
        raise RejectedRow("no_votes")
    winners = [label for label in SOURCE_LABELS if scores[label] == top]
    if len(winners) != 1:
        raise RejectedRow("ambiguous_tie")
    if source_label != winners[0]:
        raise RejectedRow("label_score_mismatch")
    return SOURCE_TO_LABEL[source_label]


def prepare_row(row: Mapping[str, Any], split: str) -> ScruplesRecord:
    """Prepare one raw tasksource/scruples Anecdotes row."""
    if split not in SPLITS:
        raise ValueError(f"Unknown source split: {split}")
    source_id, post_id = row.get("id"), row.get("post_id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise RejectedRow("missing_source_id")
    if not isinstance(post_id, str) or not post_id.strip():
        raise RejectedRow("missing_post_id")
    title, body = clean_text(row.get("title")), clean_text(row.get("text"))
    if not title or not body:
        raise RejectedRow("missing_text")
    label = map_label(row.get("label"), row.get("label_scores"))
    return ScruplesRecord(
        source_id=source_id.strip(),
        post_id=post_id.strip(),
        text=f"{title}\n{body}",
        source_label=row["label"],
        label=label,
        label_id=LABEL_TO_ID[label],
        source_split=split,
        label_scores={name: row["label_scores"][name] for name in SOURCE_LABELS},
    )


@dataclass(frozen=True)
class PreparedScruples:
    records: dict[str, list[ScruplesRecord]]
    report: dict[str, Any]


def _sort_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    # Stable even if HF delivers rows in another order; no dependence on hash seed.
    if not isinstance(row, Mapping):
        return ("", "", repr(row))
    raw = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
    return (str(row.get("id", "")), str(row.get("post_id", "")), raw)


def prepare_scruples(
    source_splits: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    source_revision: str = SOURCE_REVISION,
    protected_post_ids: AbstractSet[str] | None = None,
    protected_text_fingerprints: AbstractSet[str] | None = None,
    aita_manifest_id: str | None = None,
) -> PreparedScruples:
    """Validate, filter and deduplicate without moving records between splits.

    Exact overlaps prefer test > validation > train. AITA exclusions apply to all
    source partitions if provided. This does not claim semantic leakage coverage.
    """
    if set(source_splits) != set(SPLITS):
        raise ValueError(
            f"Expected Scruples partitions {SPLITS}; got {sorted(source_splits)}"
        )
    if not isinstance(source_revision, str) or not re.fullmatch(
        r"[0-9a-f]{40}", source_revision
    ):
        raise ValueError("Use a pinned, 40-character Hugging Face dataset revision")

    exclusion_checked = (
        protected_post_ids is not None or protected_text_fingerprints is not None
    )
    excluded_ids = set(protected_post_ids or ())
    excluded_fingerprints = set(protected_text_fingerprints or ())

    # Materialize each partition exactly once (including one-shot iterators).
    # Sorting retains the existing deterministic test > validation > train order.
    ordered_rows = {
        split: sorted(source_splits[split], key=_sort_key)
        for split in DEDUP_PRIORITY
    }

    # Pass 1: a protected post ID taints *all* copies of its Scruples text,
    # including copies in higher-priority splits processed before that post.
    for rows in ordered_rows.values():
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            post_id = row.get("post_id")
            if not isinstance(post_id, str) or post_id.strip() not in excluded_ids:
                continue
            title, body = clean_text(row.get("title")), clean_text(row.get("text"))
            if title and body:
                excluded_fingerprints.add(
                    aita_text_fingerprint(f"{title}\n{body}")
                )

    seen_ids: dict[str, str] = {}
    seen_posts: dict[str, str] = {}
    seen_text: dict[str, str] = {}
    accepted: dict[str, list[ScruplesRecord]] = {split: [] for split in SPLITS}
    split_stats: dict[str, dict[str, Any]] = {}

    for split in DEDUP_PRIORITY:
        rows = ordered_rows[split]
        rejects: Counter[str] = Counter()
        source_counts: Counter[str] = Counter()
        for row in rows:
            if not isinstance(row, Mapping):
                rejects["invalid_row"] += 1
                continue
            if isinstance(row.get("label"), str):
                source_counts[row["label"]] += 1
            try:
                item = prepare_row(row, split)
            except RejectedRow as exc:
                rejects[exc.reason] += 1
                continue
            content_hash = text_fingerprint(item.text)
            aita_hash = aita_text_fingerprint(item.text)
            if item.post_id in excluded_ids or aita_hash in excluded_fingerprints:
                rejects["aita_heldout_or_development_overlap"] += 1
            elif item.source_id in seen_ids:
                rejects["duplicate_source_id"] += 1
            elif item.post_id in seen_posts:
                rejects["duplicate_post_id"] += 1
            elif content_hash in seen_text:
                rejects["duplicate_text"] += 1
            else:
                accepted[split].append(item)
                seen_ids[item.source_id] = split
                seen_posts[item.post_id] = split
                seen_text[content_hash] = split
        split_stats[split] = {
            "input_rows": len(rows),
            "accepted_rows": len(accepted[split]),
            "rejected_rows": sum(rejects.values()),
            "reject_reasons": dict(sorted(rejects.items())),
            "source_label_counts": dict(sorted(source_counts.items())),
            "class_counts": {
                label: sum(r.label == label for r in accepted[split])
                for label in LABELS
            },
        }

    if not accepted["train"] or not accepted["validation"]:
        raise ValueError("No training or validation records remain after preparation")

    report = {
        "schema_version": 1,
        "source_dataset": SOURCE_DATASET,
        "source_revision": source_revision,
        "source_files": {
            "train": "train.scruples-anecdotes.jsonl",
            "validation": "dev.scruples-anecdotes.jsonl",
            "test": "test.scruples-anecdotes.jsonl",
        },
        "label_mapping": dict(SOURCE_TO_LABEL),
        "label_to_id": dict(LABEL_TO_ID),
        "source_label_policy": "require_unique_plurality_from_label_scores",
        "split_policy": (
            "preserve_original_splits; "
            "exact_duplicates_keep_test_then_validation_then_train"
        ),
        "tokenizer": {
            "model": "roberta-base",
            "max_length": TOKENIZER_MAX_LENGTH,
            "truncate_at_tokenization": True,
        },
        "aita_overlap": {
            "status": (
                "checked_exact_ids_and_text" if exclusion_checked else "not_checked"
            ),
            "manifest_id": aita_manifest_id if exclusion_checked else None,
            "note": "Semantic or paraphrased cross-dataset overlap is not certified",
        },
        "splits": {split: split_stats[split] for split in SPLITS},
        "warnings": [
            warning for warning in (
                (
                    "AITA Golden/development overlap not checked; provide "
                    "--aita-prepared-dir before final training"
                )
                if not exclusion_checked
                else None,
                "Training partition has no INFO examples"
                if not any(r.label == "INFO" for r in accepted["train"]) else None,
            ) if warning is not None
        ],
    }
    return PreparedScruples(accepted, report)


def _canonical_json(data: Any) -> bytes:
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def export_scruples(prepared: PreparedScruples, output_dir: Path) -> None:
    """Write reproducible artifacts, refusing to overwrite existing files."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    digests = {}
    for split in SPLITS:
        target = output_dir / f"classifier_{split}.jsonl"
        h = hashlib.sha256()
        with target.open("xb") as stream:
            for record in prepared.records[split]:
                line = record.model_dump_json().encode("utf-8") + b"\n"
                stream.write(line)
                h.update(line)
        digests[split] = h.hexdigest()
    (output_dir / "preprocessing_report.json").write_text(
        json.dumps(prepared.report, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    manifest_inputs = {
        "format_version": 1,
        "source_dataset": prepared.report["source_dataset"],
        "source_revision": prepared.report["source_revision"],
        "label_to_id": LABEL_TO_ID,
        "token_limit": TOKENIZER_MAX_LENGTH,
        "aita_overlap": prepared.report["aita_overlap"],
        "split_sha256": digests,
        "report_sha256": hashlib.sha256(_canonical_json(prepared.report)).hexdigest(),
    }
    manifest = {
        "manifest_id": hashlib.sha256(_canonical_json(manifest_inputs)).hexdigest(),
        **manifest_inputs,
    }
    (output_dir / "classifier_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_classifier_records(output_dir: Path, split: str) -> list[ScruplesRecord]:
    """CLF-02 input loader; fail if exported JSONL or report was tampered with."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / "classifier_manifest.json").read_text("utf-8"))
    report = json.loads((output_dir / "preprocessing_report.json").read_text("utf-8"))
    inputs = {k: v for k, v in manifest.items() if k != "manifest_id"}
    if hashlib.sha256(_canonical_json(inputs)).hexdigest() != manifest["manifest_id"]:
        raise ValueError("Classifier manifest fingerprint mismatch")
    if (
        manifest["label_to_id"] != LABEL_TO_ID
        or manifest["token_limit"] != TOKENIZER_MAX_LENGTH
    ):
        raise ValueError("Classifier label order or tokenizer configuration mismatch")
    if hashlib.sha256(_canonical_json(report)).hexdigest() != manifest["report_sha256"]:
        raise ValueError("Classifier preprocessing report fingerprint mismatch")
    path = output_dir / f"classifier_{split}.jsonl"
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["split_sha256"][split]:
        raise ValueError(f"Classifier {split} file fingerprint mismatch")
    records = [
        ScruplesRecord.model_validate_json(line) for line in payload.splitlines()
    ]
    if len(records) != report["splits"][split]["accepted_rows"] or any(
        record.source_split != split for record in records
    ):
        raise ValueError("Classifier split contents do not match report")
    return records


class RobertaTokenizer(Protocol):
    def __call__(
        self, text: str, *, truncation: bool, max_length: int, padding: bool
    ) -> Mapping[str, Sequence[int]]: ...


def tokenize_for_roberta(
    record: ScruplesRecord, tokenizer: RobertaTokenizer
) -> dict[str, list[int] | int]:
    """Reusable CLF-02 handoff: limit includes the model's special tokens."""
    encoded = tokenizer(
        record.text, truncation=True, max_length=TOKENIZER_MAX_LENGTH, padding=False
    )
    ids, mask = encoded.get("input_ids"), encoded.get("attention_mask")
    if not isinstance(ids, Sequence) or not isinstance(mask, Sequence) or not (
        1 <= len(ids) <= TOKENIZER_MAX_LENGTH and len(ids) == len(mask)
    ) or not all(type(value) is int for value in (*ids, *mask)):
        raise ValueError(
            "Tokenizer must produce matching input_ids/attention_mask within 512 tokens"
        )
    return {
        "input_ids": list(ids),
        "attention_mask": list(mask),
        "labels": record.label_id,
    }
