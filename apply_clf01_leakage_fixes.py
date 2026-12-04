"""Apply the two CLF-01 leakage fixes and regression tests to PR #39.

Run from the root of the repo, on feat/clf-01-scruples-preprocessing:
    python /path/to/apply_clf01_leakage_fixes.py

This intentionally checks the current source text before making any changes.
It does not edit docs, push commits, or fetch datasets.
"""

from pathlib import Path


DATA = Path("src/asshole_ai_detector/classifier/data.py")
CLI = Path("scripts/prepare_classifier_data.py")
TESTS = Path("tests/unit/test_classifier_data.py")

changes = {
    DATA: [
        (
            "from pydantic import BaseModel, ConfigDict, Field, model_validator\n\n"
            "from asshole_ai_detector.schemas.annotation import ClassifierLabel",
            "from pydantic import BaseModel, ConfigDict, Field, model_validator\n\n"
            "from asshole_ai_detector.data.cleaning import normalize_text\n"
            "from asshole_ai_detector.schemas.annotation import ClassifierLabel",
        ),
        (
            '''def text_fingerprint(text: str) -> str:
    """SHA-256 of a casefolded, whitespace-collapsed text (exact-text guard)."""
    normalized = " ".join(clean_text(text).casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def map_label''',
            '''def text_fingerprint(text: str) -> str:
    """SHA-256 of a casefolded, whitespace-collapsed text (exact-text guard)."""
    normalized = " ".join(clean_text(text).casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def aita_text_fingerprint(text: str) -> str:
    """Compare against DATA-02 cleaned AITA stories without altering model inputs."""
    return text_fingerprint(normalize_text(text))


def map_label''',
        ),
        (
            '''    excluded_ids = set(protected_post_ids or ())
    excluded_fingerprints = set(protected_text_fingerprints or ())
    seen_ids: dict[str, str] = {}''',
            '''    excluded_ids = set(protected_post_ids or ())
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
                    aita_text_fingerprint(f"{title}\\n{body}")
                )

    seen_ids: dict[str, str] = {}''',
        ),
        (
            '''    for split in DEDUP_PRIORITY:
        rows = sorted(source_splits[split], key=_sort_key)
        rejects: Counter[str] = Counter()''',
            '''    for split in DEDUP_PRIORITY:
        rows = ordered_rows[split]
        rejects: Counter[str] = Counter()''',
        ),
        (
            '''            content_hash = text_fingerprint(item.text)
            if item.post_id in excluded_ids or content_hash in excluded_fingerprints:
                rejects["aita_heldout_or_development_overlap"] += 1''',
            '''            content_hash = text_fingerprint(item.text)
            aita_hash = aita_text_fingerprint(item.text)
            if item.post_id in excluded_ids or aita_hash in excluded_fingerprints:
                rejects["aita_heldout_or_development_overlap"] += 1''',
        ),
    ],
    CLI: [
        (
            '''    export_scruples,
    prepare_scruples,
    text_fingerprint,
)''',
            '''    aita_text_fingerprint,
    export_scruples,
    prepare_scruples,
)''',
        ),
        (
            '''        excluded_fingerprints = {
            text_fingerprint(f"{case.title}\\n{case.text}") for case in protected
        }''',
            '''        excluded_fingerprints = {
            aita_text_fingerprint(f"{case.title}\\n{case.text}")
            for case in protected
        }''',
        ),
    ],
    TESTS: [
        (
            '''    ScruplesRecord,
    export_scruples,''',
            '''    ScruplesRecord,
    aita_text_fingerprint,
    export_scruples,''',
        ),
        (
            '''    tokenize_for_roberta,
)


def row''',
            '''    tokenize_for_roberta,
)

from asshole_ai_detector.data.cleaning import normalize_text


def row''',
        ),
        (
            '''def test_export_reload_refuse_overwrite_and_detect_tampering(tmp_path):''',
            '''def test_aita_overlap_uses_data02_cleaning_for_urls_and_mentions():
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
    original = f"{story['title']}\\n{story['text']}"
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


def test_export_reload_refuse_overwrite_and_detect_tampering(tmp_path):''',
        ),
    ],
}


def main() -> None:
    updated: dict[Path, str] = {}
    for path, replacements in changes.items():
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run this from the repository root.")
        source = path.read_text(encoding="utf-8")
        for old, new in replacements:
            count = source.count(old)
            if count != 1:
                raise SystemExit(
                    f"Expected one matching edit in {path}, found {count}. "
                    "Check out PR #39's branch and inspect its latest changes. "
                    "No files were modified."
                )
            source = source.replace(old, new, 1)
        updated[path] = source

    # Do not partially update the repository if an edit no longer matches.
    for path, source in updated.items():
        path.write_text(source, encoding="utf-8")
        print(f"Updated: {path}")
    print("\nReview with: git diff")
    print("Test with: uv run --group data pytest tests/unit/test_classifier_data.py -v")


if __name__ == "__main__":
    main()
