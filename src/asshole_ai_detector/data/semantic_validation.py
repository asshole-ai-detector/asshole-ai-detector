"""RAG-04: validate the semantic near-duplicate threshold (Milestone 2, Section 3.6).

Development data only. 20 duplicate pairs (a development post and a lightly
edited copy) and 20 non-duplicate pairs (a development post and its nearest
different development post) are embedded with the shared RAG-01 ``Embedder``.
The threshold passes when every duplicate is at or above it and every
non-duplicate is below it. No labels are used, and Golden records are never
read here.

The light edits are generated deterministically (one sentence dropped, a few
words and contractions changed, title unchanged). Hand-written edits can be
passed instead through ``edited_texts``.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from random import Random
from typing import Any

from asshole_ai_detector.schemas.case import AITACase

from .deduplication import DEFAULT_SEMANTIC_THRESHOLD, _check_threshold, _round

DEFAULT_PAIR_COUNT = 20
MIN_SENTENCES = 4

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


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def validate_threshold(
    development: Sequence[AITACase],
    embedder: Any,
    *,
    threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    pair_count: int = DEFAULT_PAIR_COUNT,
    seed: int = 42,
    edited_texts: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Check one threshold on duplicate and non-duplicate development pairs.

    The result has post IDs and similarity scores only, never narratives.
    """
    _check_threshold(threshold)
    if pair_count < 1:
        raise ValueError("Need at least one pair of each kind")
    cases = sorted(development, key=lambda case: case.post_id)
    if len({case.post_id for case in cases}) != len(cases):
        raise ValueError("Development post IDs must be unique")
    if len(cases) < pair_count + 1:
        raise ValueError("Not enough development posts for the requested pairs")

    if edited_texts is not None:
        unknown = set(edited_texts) - {case.post_id for case in cases}
        if unknown:
            raise ValueError(f"Edited texts for unknown posts: {sorted(unknown)}")
        sampled_ids = sorted(edited_texts)
        if len(sampled_ids) != pair_count:
            raise ValueError(f"Expected {pair_count} edited texts")
        edits = dict(edited_texts)
    else:
        rng = Random(seed)
        eligible = [c for c in cases if len(sentences(c.text)) >= MIN_SENTENCES]
        if len(eligible) < pair_count:
            raise ValueError("Not enough development posts long enough to edit")
        sampled_ids = sorted(c.post_id for c in rng.sample(eligible, pair_count))
        edits = {}
        for post_id in sampled_ids:
            text = next(c.text for c in cases if c.post_id == post_id)
            edits[post_id] = light_edit(text, Random(f"{seed}:{post_id}"))

    by_id = {case.post_id: case for case in cases}
    vectors = embedder.embed_documents(cases)
    vector_of = dict(zip((case.post_id for case in cases), vectors, strict=True))
    edited_vectors = embedder.embed_documents(
        [_Document(by_id[post_id].title, edits[post_id]) for post_id in sampled_ids]
    )

    duplicates = []
    non_duplicates = []
    for post_id, edited_vector in zip(sampled_ids, edited_vectors, strict=True):
        duplicates.append(
            {
                "post_id": post_id,
                "similarity": _round(_dot(vector_of[post_id], edited_vector)),
            }
        )
        nearest_id, nearest = max(
            (
                (other_id, _dot(vector_of[post_id], vector))
                for other_id, vector in vector_of.items()
                if other_id != post_id
            ),
            key=lambda item: (item[1], item[0]),
        )
        non_duplicates.append(
            {
                "post_id": post_id,
                "nearest_id": nearest_id,
                "similarity": _round(nearest),
            }
        )

    missed = [d["post_id"] for d in duplicates if d["similarity"] < threshold]
    flagged = [d["post_id"] for d in non_duplicates if d["similarity"] >= threshold]
    lowest_duplicate = min(d["similarity"] for d in duplicates)
    highest_non_duplicate = max(d["similarity"] for d in non_duplicates)
    return {
        "threshold": threshold,
        "pair_count": pair_count,
        "seed": seed,
        "edit_source": "provided" if edited_texts is not None else "generated",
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
        "duplicate_pairs": duplicates,
        "non_duplicate_pairs": non_duplicates,
    }
