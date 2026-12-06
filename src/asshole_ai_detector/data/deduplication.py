"""Deterministic deduplication of validated AITA cases.

DATA-04: exact duplicates (same post ID or same normalized narrative).
RAG-04: semantic near-duplicates (Qwen3 cosine similarity >= threshold), run on
the exact-deduplicated cases *before* splitting, as ARCH-02 prescribes. Only one
record of each near-duplicate group reaches DATA-04 splitting, so near-duplicates
cannot end up in different partitions, and split quotas are checked on the final
records.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Literal

from asshole_ai_detector.schemas.case import AITACase

from .cleaning import normalize_text


def normalize_for_dedup(text: str) -> str:
    """Reuse DATA-02 cleaning, ignoring whitespace/paragraph differences."""
    return " ".join(normalize_text(text).split())


def content_hash(case: AITACase) -> str:
    """Stable SHA-256 of the normalized narrative, independent of its title."""
    normalized = normalize_for_dedup(case.text)
    if not normalized:
        raise ValueError(f"Empty normalized narrative: {case.post_id}")
    return sha256(normalized.encode("utf-8")).hexdigest()


DuplicateReason = Literal[
    "duplicate_id", "duplicate_content", "transitive_duplicate"
]


@dataclass(frozen=True)
class DuplicateRecord:
    post_id: str
    duplicate_of: str
    reason: DuplicateReason


@dataclass
class DeduplicationResult:
    cases: list[AITACase] = field(default_factory=list)
    duplicates: list[DuplicateRecord] = field(default_factory=list)
    input_count: int = 0

    @property
    def removed_count(self) -> int:
        return len(self.duplicates)


def deduplicate_cases(
    cases: Iterable[AITACase],
    *,
    preferred_ids: Collection[str] = (),
) -> DeduplicationResult:
    """Collapse connected duplicate groups using IDs OR normalized narratives.

    A group may be connected transitively (ID match + content match).
    The canonical record is deterministic. ``preferred_ids`` can give
    original test IDs priority when collapsing train/test duplicates.

    IMPORTANT: Pass the combined train + test records, not each split alone.
    """
    records = list(cases)
    hashes = [content_hash(case) for case in records]
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    seen_ids: dict[str, int] = {}
    seen_hashes: dict[str, int] = {}
    for index, (case, digest) in enumerate(zip(records, hashes, strict=True)):
        if case.post_id in seen_ids:
            union(index, seen_ids[case.post_id])
        else:
            seen_ids[case.post_id] = index
        if digest in seen_hashes:
            union(index, seen_hashes[digest])
        else:
            seen_hashes[digest] = index

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        groups[find(index)].append(index)

    preferred = set(preferred_ids)
    result = DeduplicationResult(input_count=len(records))
    for members in groups.values():
        # model_dump_json is a stable tiebreaker for same-ID conflicting rows.
        canonical_idx = min(
            members,
            key=lambda i: (
                records[i].post_id not in preferred,
                records[i].post_id,
                records[i].model_dump_json(),
            ),
        )
        canonical = records[canonical_idx]
        result.cases.append(canonical)
        for index in members:
            if index == canonical_idx:
                continue
            rejected = records[index]
            if rejected.post_id == canonical.post_id:
                reason: DuplicateReason = "duplicate_id"
            elif hashes[index] == hashes[canonical_idx]:
                reason = "duplicate_content"
            else:
                reason = "transitive_duplicate"
            result.duplicates.append(
                DuplicateRecord(rejected.post_id, canonical.post_id, reason)
            )

    result.cases.sort(key=lambda case: case.post_id)
    result.duplicates.sort(
        key=lambda row: (row.post_id, row.duplicate_of, row.reason)
    )
    return result


# Semantic near-duplicates (RAG-04) -------------------------------------------

DEFAULT_SEMANTIC_THRESHOLD = 0.95
# Vectors from the shared Embedder are unit length; allow float rounding only.
_NORM_TOLERANCE = 1e-3

SemanticReason = Literal["semantic_duplicate", "transitive_semantic_duplicate"]


@dataclass(frozen=True)
class SimilarPair:
    """Two posts whose cosine similarity is at or above the threshold."""

    left: str
    right: str
    similarity: float


@dataclass(frozen=True)
class SemanticDuplicateRecord:
    """An excluded record and the kept record of its group.

    ``similarity`` is measured against the kept record. A transitive duplicate
    reached the group through another member and may be below the threshold.
    """

    post_id: str
    duplicate_of: str
    reason: SemanticReason
    similarity: float


@dataclass
class SemanticDeduplicationResult:
    cases: list[AITACase]
    duplicates: list[SemanticDuplicateRecord]
    pairs: list[SimilarPair]
    input_count: int
    threshold: float
    embedding: dict[str, Any]

    @property
    def removed_count(self) -> int:
        return len(self.duplicates)

    def summary(self) -> dict[str, Any]:
        """Counts for the preprocessing report (full lists go to a separate file)."""
        return {
            "threshold": self.threshold,
            "threshold_status": "initial, validate on development pairs",
            "embedding": self.embedding,
            "input_count": self.input_count,
            "unique_count": len(self.cases),
            "removed_count": self.removed_count,
            "pairs_at_or_above_threshold": len(self.pairs),
            "removal_reasons": dict(
                sorted(Counter(d.reason for d in self.duplicates).items())
            ),
        }

    def details(self) -> dict[str, Any]:
        """Every detected pair and excluded record, with similarity scores.

        Contains post IDs and scores only, never narratives.
        """
        return {
            **self.summary(),
            "pairs": [
                {"left": p.left, "right": p.right, "similarity": p.similarity}
                for p in self.pairs
            ],
            "excluded": [
                {
                    "post_id": d.post_id,
                    "duplicate_of": d.duplicate_of,
                    "reason": d.reason,
                    "similarity": d.similarity,
                }
                for d in self.duplicates
            ],
        }


def _check_vectors(vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    rows = [[float(value) for value in vector] for vector in vectors]
    if rows and len({len(row) for row in rows}) != 1:
        raise ValueError("All vectors must have the same number of dimensions")
    for row in rows:
        norm = math.sqrt(sum(value * value for value in row))
        if not math.isfinite(norm) or abs(norm - 1) > _NORM_TOLERANCE:
            raise ValueError("Vectors must be L2-normalized (use the shared Embedder)")
    return rows


def _as_matrix(vectors: Any) -> Any:
    """One compact float64 NumPy matrix (rows = vectors), or lists without NumPy.

    NumPy (installed with the ``rag`` group) keeps ~48,000 x 1,024 vectors in
    about 400 MB; plain Python lists would need several GB.
    """
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - depends on the environment
        return _check_vectors(vectors)
    if len(vectors) == 0:
        return np.zeros((0, 0))
    try:
        matrix = np.asarray(vectors, dtype=np.float64)
    except ValueError as error:
        raise ValueError("All vectors must have the same number of dimensions") from error
    if matrix.ndim != 2:
        raise ValueError("All vectors must have the same number of dimensions")
    norms = np.linalg.norm(matrix, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(np.abs(norms - 1) > _NORM_TOLERANCE):
        raise ValueError("Vectors must be L2-normalized (use the shared Embedder)")
    return matrix


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - depends on the environment
        return sum(a * b for a, b in zip(left, right, strict=True))
    return float(np.dot(left, right))


def _check_threshold(threshold: float) -> None:
    if not 0 < threshold <= 1:
        raise ValueError("Cosine threshold must be in (0, 1]")


def _round(value: float) -> float:
    # Stable report values; comparisons use the unrounded similarity.
    return round(float(value), 6)


def find_similar_pairs(
    ids: Sequence[str],
    vectors: Any,
    *,
    threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    block_size: int = 512,
) -> list[SimilarPair]:
    """All pairs with cosine similarity >= threshold, sorted by ID.

    ``vectors`` is a sequence of unit-length vectors or a NumPy matrix, so cosine
    similarity is the dot product. Uses NumPy in blocks when available (installed
    with the ``rag`` group), otherwise plain Python, which is only practical for
    small inputs such as tests.
    """
    _check_threshold(threshold)
    if len(ids) != len(vectors):
        raise ValueError("Need exactly one vector per ID")
    if len(set(ids)) != len(ids):
        raise ValueError("IDs must be unique")
    matrix = _as_matrix(vectors)
    found: list[tuple[int, int, float]] = []
    if isinstance(matrix, list):  # pragma: no cover - only without NumPy
        for i in range(len(matrix)):
            for j in range(i + 1, len(matrix)):
                similarity = _dot(matrix[i], matrix[j])
                if similarity >= threshold:
                    found.append((i, j, similarity))
    else:
        import numpy as np

        for start in range(0, len(matrix), block_size):
            block = matrix[start : start + block_size] @ matrix.T
            for offset, column in zip(*np.nonzero(block >= threshold), strict=True):
                i, j = start + int(offset), int(column)
                if i < j:
                    found.append((i, j, float(block[offset, column])))

    pairs = []
    for i, j, similarity in found:
        left, right = sorted((ids[i], ids[j]))
        pairs.append(SimilarPair(left, right, _round(similarity)))
    return sorted(pairs, key=lambda p: (p.left, p.right))


def deduplicate_semantic(
    cases: Sequence[AITACase],
    vectors: Any,
    *,
    threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    preferred_ids: Collection[str] = (),
    embedding: dict[str, Any] | None = None,
) -> SemanticDeduplicationResult:
    """Keep one record per group of near-duplicates (connected by similar pairs).

    Pass the exact-deduplicated cases of ALL provider partitions, before
    splitting, with one vector per case in the same order. The kept record is
    chosen like exact deduplication: preferred IDs first (original provider test
    posts), then the smallest post ID. Under combined stratification, provider
    origin does not determine the final Golden/development partition.
    The result does not depend on input order.
    """
    if len(cases) != len(vectors):
        raise ValueError("Need exactly one vector per case")
    position = {case.post_id: index for index, case in enumerate(cases)}
    if len(position) != len(cases):
        raise ValueError("Run exact deduplication first: repeated post IDs")
    records = sorted(cases, key=lambda case: case.post_id)
    ids = [case.post_id for case in records]
    matrix = _as_matrix(vectors)
    permutation = [position[post_id] for post_id in ids]
    rows = (
        [matrix[index] for index in permutation]
        if isinstance(matrix, list)
        else matrix[permutation]
    )
    pairs = find_similar_pairs(ids, rows, threshold=threshold)

    parent = {post_id: post_id for post_id in ids}

    def find(post_id: str) -> str:
        while parent[post_id] != post_id:
            parent[post_id] = parent[parent[post_id]]
            post_id = parent[post_id]
        return post_id

    for pair in pairs:
        left, right = find(pair.left), find(pair.right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    groups: dict[str, list[str]] = defaultdict(list)
    for post_id in ids:
        groups[find(post_id)].append(post_id)

    preferred = set(preferred_ids)
    row_of = {post_id: index for index, post_id in enumerate(ids)}
    direct = {(p.left, p.right) for p in pairs}
    removed: set[str] = set()
    duplicates = []
    for members in groups.values():
        if len(members) == 1:
            continue
        kept = min(members, key=lambda i: (i not in preferred, i))
        for post_id in members:
            if post_id == kept:
                continue
            removed.add(post_id)
            similarity = _dot(rows[row_of[post_id]], rows[row_of[kept]])
            reason: SemanticReason = (
                "semantic_duplicate"
                if tuple(sorted((post_id, kept))) in direct
                else "transitive_semantic_duplicate"
            )
            duplicates.append(
                SemanticDuplicateRecord(post_id, kept, reason, _round(similarity))
            )

    return SemanticDeduplicationResult(
        cases=[case for case in records if case.post_id not in removed],
        duplicates=sorted(duplicates, key=lambda d: (d.post_id, d.duplicate_of)),
        pairs=pairs,
        input_count=len(records),
        threshold=threshold,
        embedding=dict(embedding or {}),
    )


def embed_in_chunks(
    embedder: Any,
    cases: Sequence[AITACase],
    *,
    chunk_size: int = 2048,
    progress: Callable[[int, int], None] | None = None,
) -> Any:
    """Embed with the shared Embedder chunk by chunk into one compact matrix.

    Only one chunk exists as Python lists at a time, which keeps memory low for
    the full dataset (a Colab session has about 12 GB).
    """
    if chunk_size < 1:
        raise ValueError("Chunk size must be positive")
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - depends on the environment
        return embedder.embed_documents(cases)
    matrix = None
    for start in range(0, len(cases), chunk_size):
        chunk = np.asarray(
            embedder.embed_documents(cases[start : start + chunk_size]),
            dtype=np.float64,
        )
        if matrix is None:
            matrix = np.empty((len(cases), chunk.shape[1]))
        matrix[start : start + len(chunk)] = chunk
        if progress is not None:
            progress(start + len(chunk), len(cases))
    return matrix if matrix is not None else np.zeros((0, 0))


SemanticDeduplicator = Callable[
    [list[AITACase], Collection[str]], SemanticDeduplicationResult
]


def semantic_deduplicator(
    embedder: Any,
    *,
    threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
    chunk_size: int = 2048,
    progress: Callable[[int, int], None] | None = None,
) -> SemanticDeduplicator:
    """Bind the shared RAG-01 ``Embedder`` for use in ``pipeline.prepare``."""
    _check_threshold(threshold)

    def run(
        cases: list[AITACase], preferred_ids: Collection[str]
    ) -> SemanticDeduplicationResult:
        vectors = embed_in_chunks(
            embedder, cases, chunk_size=chunk_size, progress=progress
        )
        return deduplicate_semantic(
            cases,
            vectors,
            threshold=threshold,
            preferred_ids=preferred_ids,
            embedding=embedder.manifest(),
        )

    return run


def check_partition_leakage(
    partitions: dict[str, Collection[str]], pairs: Iterable[SimilarPair]
) -> dict[str, Any]:
    """Count detected pairs whose two posts are both still in the partitions.

    After ``deduplicate_semantic`` both counts must be zero: every near-duplicate
    group keeps exactly one record.
    """
    owner: dict[str, str] = {}
    for name, ids in partitions.items():
        for post_id in ids:
            if post_id in owner:
                raise ValueError(f"{post_id} is in more than one partition")
            owner[post_id] = name
    cross: Counter[str] = Counter()
    within: Counter[str] = Counter()
    for pair in pairs:
        left, right = owner.get(pair.left), owner.get(pair.right)
        if left is None or right is None:
            continue
        if left == right:
            within[left] += 1
        else:
            cross[" / ".join(sorted((left, right)))] += 1
    return {
        "cross_partition_pairs": sum(cross.values()),
        "within_partition_pairs": sum(within.values()),
        "cross_partition_by_pair": dict(sorted(cross.items())),
        "within_partition_by_name": dict(sorted(within.items())),
    }
