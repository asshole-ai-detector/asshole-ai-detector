"""RAG-04: validate the semantic near-duplicate threshold (Milestone 2, Section 3.6).

Validation must not be circular: it runs on development posts from a
preprocessing run WITHOUT ``--semantic-dedup``, so the nearest neighbours have
not already been filtered at the threshold being tested.

1. ``build_review_candidates`` samples development posts with a fixed seed,
   independent of similarity scores. For each sampled post it proposes a
   lightly edited copy and the post's nearest other development post.
2. A person labels every candidate pair ``duplicate`` or ``not_duplicate``. The
   review file shows no similarity scores, so the labels are not anchored on
   them. A nearest neighbour can turn out to be a real duplicate; it is then
   counted as one.
3. ``evaluate_reviewed_pairs`` measures the similarity of every labelled pair
   and checks the threshold: every duplicate at or above it, every
   non-duplicate below it.

Then preprocessing is run with ``--semantic-dedup`` using the chosen threshold.
No consensus labels are used, and Golden records are never read here.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from random import Random
from typing import Any, Literal

from asshole_ai_detector.schemas.case import AITACase

from .deduplication import (
    DEFAULT_SEMANTIC_THRESHOLD,
    _as_matrix,
    _check_threshold,
    _dot,
    embed_in_chunks,
)

# Section 3.6: at least 20 duplicate and 20 non-duplicate pairs.
MIN_PAIRS_PER_LABEL = 20
# Sample a few extra posts: some nearest neighbours may be labelled duplicates.
DEFAULT_SAMPLE_SIZE = 25
MIN_SENTENCES = 4

type PairLabel = Literal["duplicate", "not_duplicate"]
LABELS: tuple[str, ...] = ("duplicate", "not_duplicate")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Small, meaning-preserving changes. Applied on lowercased text (DATA-02 output).
_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (r"\bi am\b", "i'm"),
    (r"\bdo not\b", "don't"),
    (r"\bdid not\b", "didn't"),
    (r"\bit is\b", "it's"),
    (r"\breally\b", "very"),
    (r"\bbecause\b", "since"),
    (r"\bangry\b", "upset"),
    (r"\bmaybe\b", "perhaps"),
    (r"\ba lot\b", "lots"),
    (r"\bstarted\b", "began"),
)


@dataclass(frozen=True)
class _Document:
    title: str
    text: str


def sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_END.split(text.strip()) if part]


def light_edit(text: str, rng: Random) -> str:
    """A lightly edited copy: one middle sentence dropped, small word changes."""
    parts = sentences(text)
    if len(parts) < MIN_SENTENCES:
        raise ValueError(f"Light edits need at least {MIN_SENTENCES} sentences")
    del parts[rng.randrange(1, len(parts) - 1)]
    edited = " ".join(parts)
    for pattern, replacement in _REPLACEMENTS:
        edited = re.sub(pattern, replacement, edited)
    return edited


def ensure_not_semantically_filtered(report: Mapping[str, Any]) -> None:
    """Refuse data whose near-duplicates were already removed (circular check)."""
    if report.get("semantic_near_duplicate_scan") not in (None, "not_run"):
        raise ValueError(
            "Validate on a preprocessing run without --semantic-dedup; this data "
            "was already filtered at a threshold, so the check would be circular"
        )


def _sorted_unique(development: Sequence[AITACase]) -> list[AITACase]:
    cases = sorted(development, key=lambda case: case.post_id)
    if len({case.post_id for case in cases}) != len(cases):
        raise ValueError("Development post IDs must be unique")
    return cases


def build_review_candidates(
    development: Sequence[AITACase],
    embedder: Any,
    *,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = 42,
) -> dict[str, Any]:
    """Candidate pairs for human review, at most two per sampled development post.

    PRIVATE: the result contains narratives so reviewers can judge the pairs.
    Keep it under ``artifacts/`` and out of Git. It holds no similarity scores.
    """
    if sample_size < MIN_PAIRS_PER_LABEL:
        raise ValueError(f"Sample at least {MIN_PAIRS_PER_LABEL} posts")
    cases = _sorted_unique(development)
    eligible = [c for c in cases if len(sentences(c.text)) >= MIN_SENTENCES]
    if len(eligible) < sample_size or len(cases) < 2:
        raise ValueError("Not enough development posts long enough to edit")
    sampled = sorted(
        Random(seed).sample(eligible, sample_size), key=lambda c: c.post_id
    )

    vectors = _as_matrix(embed_in_chunks(embedder, cases))
    row_of = {case.post_id: index for index, case in enumerate(cases)}
    by_id = {case.post_id: case for case in cases}
    candidates = []
    seen_neighbours: set[tuple[str, str]] = set()
    for case in sampled:
        own = vectors[row_of[case.post_id]]
        nearest_id = max(
            (other.post_id for other in cases if other.post_id != case.post_id),
            key=lambda other_id: (_dot(own, vectors[row_of[other_id]]), other_id),
        )
        nearest = by_id[nearest_id]
        candidates.append(
            {
                "pair_id": f"edit:{case.post_id}",
                "kind": "edited_copy",
                "post_id": case.post_id,
                "other_id": None,
                "title": case.title,
                "text": case.text,
                "other_title": case.title,
                "other_text": light_edit(case.text, Random(f"{seed}:{case.post_id}")),
                "label": "",
            }
        )
        pair_key = tuple(sorted((case.post_id, nearest_id)))
        if pair_key in seen_neighbours:
            continue
        seen_neighbours.add(pair_key)
        candidates.append(
            {
                "pair_id": f"nearest:{case.post_id}",
                "kind": "nearest_neighbour",
                "post_id": case.post_id,
                "other_id": nearest_id,
                "title": case.title,
                "text": case.text,
                "other_title": nearest.title,
                "other_text": nearest.text,
                "label": "",
            }
        )
    return {
        "audience": "private_reviewers_only",
        "instructions": (
            "Set each label to 'duplicate' (same conflict, even if reworded) or "
            "'not_duplicate'. Do not change anything else."
        ),
        "sample_size": sample_size,
        "seed": seed,
        "embedding": embedder.manifest(),
        "candidates": candidates,
    }


def evaluate_reviewed_pairs(
    review: Mapping[str, Any],
    development: Sequence[AITACase],
    embedder: Any,
    *,
    threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
) -> dict[str, Any]:
    """Check a threshold against human-labelled pairs.

    The result has pair IDs, post IDs, labels and similarity scores only, never
    narratives.
    """
    _check_threshold(threshold)
    cases = _sorted_unique(development)
    by_id = {case.post_id: case for case in cases}
    candidates = review["candidates"]
    if len({c["pair_id"] for c in candidates}) != len(candidates):
        raise ValueError("Repeated pair IDs in the review file")
    for candidate in candidates:
        if candidate["label"] not in LABELS:
            raise ValueError(f"{candidate['pair_id']}: label must be one of {LABELS}")
        for key in ("post_id", "other_id"):
            if candidate[key] is not None and candidate[key] not in by_id:
                raise ValueError(
                    f"{candidate['pair_id']}: unknown post {candidate[key]}"
                )
        if (
            candidate["kind"] == "edited_copy"
            and candidate["text"] != by_id[candidate["post_id"]].text
        ):
            raise ValueError(f"{candidate['pair_id']}: post text changed since review")

    # Stable identities, independent of reviewer-supplied pair IDs or direction.
    unique = {}
    for candidate in sorted(candidates, key=lambda c: c["pair_id"]):
        kind = candidate["kind"]
        source = by_id[candidate["post_id"]]
        if candidate["title"] != source.title or candidate["text"] != source.text:
            raise ValueError(f"{candidate['pair_id']}: post changed since review")
        if kind == "nearest_neighbour":
            other_id = candidate["other_id"]
            if other_id is None or other_id == source.post_id:
                raise ValueError("Nearest-neighbour pairs need two distinct posts")
            other = by_id[other_id]
            if (candidate["other_title"], candidate["other_text"]) != (
                other.title,
                other.text,
            ):
                raise ValueError("Neighbour changed since review")
            key = (kind, *sorted((source.post_id, other_id)))
        elif kind == "edited_copy" and candidate["other_id"] is None:
            key = (
                kind,
                source.post_id,
                candidate["other_title"],
                candidate["other_text"],
            )
        else:
            raise ValueError("Unknown pair kind or invalid edited-copy identity")
        if key in unique and unique[key]["label"] != candidate["label"]:
            raise ValueError("Conflicting labels for the same pair")
        unique.setdefault(key, candidate)
    candidates = list(unique.values())
    counts = {label: sum(c["label"] == label for c in candidates) for label in LABELS}
    short = [label for label, n in counts.items() if n < MIN_PAIRS_PER_LABEL]
    if short:
        raise ValueError(
            f"Need at least {MIN_PAIRS_PER_LABEL} pairs per label, got {counts}; "
            "build candidates with a larger sample size"
        )

    vectors = _as_matrix(embed_in_chunks(embedder, cases))
    row_of = {case.post_id: index for index, case in enumerate(cases)}
    edited = [c for c in candidates if c["kind"] == "edited_copy"]
    edited_vectors = _as_matrix(
        embedder.embed_documents(
            [_Document(c["other_title"], c["other_text"]) for c in edited]
        )
    )
    edited_row = {c["pair_id"]: index for index, c in enumerate(edited)}

    pairs = []
    for candidate in sorted(candidates, key=lambda c: c["pair_id"]):
        own = vectors[row_of[candidate["post_id"]]]
        other = (
            edited_vectors[edited_row[candidate["pair_id"]]]
            if candidate["kind"] == "edited_copy"
            else vectors[row_of[candidate["other_id"]]]
        )
        pairs.append(
            {
                "pair_id": candidate["pair_id"],
                "kind": candidate["kind"],
                "post_id": candidate["post_id"],
                "other_id": candidate["other_id"],
                "label": candidate["label"],
                "similarity": _dot(own, other),
            }
        )

    duplicates = [p for p in pairs if p["label"] == "duplicate"]
    non_duplicates = [p for p in pairs if p["label"] == "not_duplicate"]
    missed = [p["pair_id"] for p in duplicates if p["similarity"] < threshold]
    flagged = [p["pair_id"] for p in non_duplicates if p["similarity"] >= threshold]
    lowest_duplicate = min(p["similarity"] for p in duplicates)
    highest_non_duplicate = max(p["similarity"] for p in non_duplicates)
    return {
        "threshold": threshold,
        "validated_before_semantic_filtering": True,
        "label_counts": counts,
        "seed": review["seed"],
        "embedding": embedder.manifest(),
        "passed": not missed and not flagged,
        "missed_duplicates": missed,
        "flagged_non_duplicates": flagged,
        "lowest_duplicate_similarity": lowest_duplicate,
        "highest_non_duplicate_similarity": highest_non_duplicate,
        # Any threshold in (highest non-duplicate, lowest duplicate] separates
        # these pairs; None when the two groups overlap.
        "separating_range": (
            [highest_non_duplicate, lowest_duplicate]
            if highest_non_duplicate < lowest_duplicate
            else None
        ),
        "pairs": pairs,
    }
