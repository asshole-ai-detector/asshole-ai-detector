"""RAG-04 semantic near-duplicate detection and leakage checks (synthetic data only)."""

import builtins
import hashlib
import json
import math
from random import Random

import pytest

from asshole_ai_detector.data.deduplication import (
    SimilarPair,
    check_partition_leakage,
    deduplicate_semantic,
    embed_in_chunks,
    find_similar_pairs,
    semantic_deduplicator,
)
from asshole_ai_detector.data.pipeline import export_prepared, load_prepared, prepare
from asshole_ai_detector.data.semantic_validation import (
    build_review_candidates,
    ensure_not_semantically_filtered,
    evaluate_reviewed_pairs,
    light_edit,
    sentences,
)
from asshole_ai_detector.rag.embeddings import Embedder, EmbeddingConfig
from asshole_ai_detector.schemas.case import AITACase, AITAComment, DerivedFields

MANIFEST = {"model_name": "fake", "revision": "test"}


# Helpers ----------------------------------------------------------------------


def unit(*values):
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values]


def with_similarity(base, similarity):
    """A unit vector whose cosine with ``base`` (a unit axis vector) is exact."""
    index = base.index(1.0)
    vector = [0.0] * len(base)
    vector[index] = similarity
    vector[(index + 1) % len(base)] = math.sqrt(1 - similarity**2)
    return vector


def axis(index, size=8):
    vector = [0.0] * size
    vector[index] = 1.0
    return vector


def case(post_id, text=None, verdict="NTA"):
    text = text or f"{post_id} " + " ".join(f"{post_id}word{i}" for i in range(60))
    comments = [
        AITAComment(
            comment_id=f"{post_id}#{rank}", rank=rank, verdict=verdict, text="reason"
        )
        for rank in range(1, 6)
    ]
    return AITACase(
        post_id=post_id,
        title=f"aita {post_id}",
        text=text,
        url=f"https://www.reddit.com/r/AmItheAsshole/comments/{post_id}/x/",
        derived_fields=DerivedFields.from_comments(comments),
        valid_comments=comments,
    )


class VectorEmbedder:
    """Returns fixed vectors by post ID, like a perfectly known model."""

    def __init__(self, vectors):
        self.vectors = vectors
        self.calls = 0

    def embed_documents(self, cases):
        self.calls += 1
        return [self.vectors[c.post_id] for c in cases]

    def manifest(self):
        return dict(MANIFEST)


class WordTokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(range(len(text.split())))

    def decode(self, token_ids):  # pragma: no cover - texts are never capped
        raise AssertionError


class BagOfWords:
    """Deterministic stand-in for Qwen3: similar wording gives similar vectors."""

    def encode(self, texts, batch_size):
        vectors = []
        for text in texts:
            vector = [0.0] * 256
            for word in text.split():
                digest = hashlib.sha256(word.encode()).digest()
                vector[int.from_bytes(digest[:4], "big") % 256] += 1.0
            vectors.append(vector)
        return vectors


def bag_of_words_embedder():
    return Embedder(BagOfWords(), WordTokenizer(), EmbeddingConfig(dimensions=256))


# find_similar_pairs ---------------------------------------------------------------


def test_identical_vectors_are_a_pair():
    pairs = find_similar_pairs(["b", "a"], [axis(0), axis(0)])
    assert pairs == [SimilarPair("a", "b", 1.0)]


def test_unrelated_vectors_are_not_pairs():
    assert find_similar_pairs(["a", "b", "c"], [axis(0), axis(1), axis(2)]) == []


@pytest.mark.parametrize(
    ("similarity", "expected"), [(0.95, 1), (0.9499, 0), (0.96, 1), (0.5, 0)]
)
def test_threshold_boundary_is_inclusive(similarity, expected):
    vectors = [axis(0), with_similarity(axis(0), similarity)]
    assert len(find_similar_pairs(["a", "b"], vectors, threshold=0.95)) == expected


def test_threshold_is_configurable():
    vectors = [axis(0), with_similarity(axis(0), 0.9)]
    assert find_similar_pairs(["a", "b"], vectors, threshold=0.95) == []
    assert len(find_similar_pairs(["a", "b"], vectors, threshold=0.85)) == 1


@pytest.mark.parametrize(
    ("ids", "vectors", "threshold"),
    [
        (["a"], [axis(0), axis(1)], 0.95),
        (["a", "a"], [axis(0), axis(1)], 0.95),
        (["a", "b"], [[2.0, 0.0], [0.0, 1.0]], 0.95),
        (["a", "b"], [[1.0, 0.0], [1.0]], 0.95),
        (["a", "b"], [axis(0), axis(1)], 0),
        (["a", "b"], [axis(0), axis(1)], 1.5),
    ],
)
def test_invalid_inputs_are_rejected(ids, vectors, threshold):
    with pytest.raises(ValueError):
        find_similar_pairs(ids, vectors, threshold=threshold)


def test_plain_python_and_numpy_give_the_same_pairs(monkeypatch):
    pytest.importorskip("numpy")
    rng = Random(7)
    vectors = [unit(*(rng.uniform(-1, 1) for _ in range(6))) for _ in range(30)]
    vectors += [unit(*(v + rng.uniform(0, 0.01) for v in vectors[0]))]
    ids = [f"p{i:02d}" for i in range(len(vectors))]
    with_numpy = find_similar_pairs(ids, vectors, threshold=0.9, block_size=7)

    real_import = builtins.__import__

    def no_numpy(name, *args, **kwargs):
        if name == "numpy":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_numpy)
    assert find_similar_pairs(ids, vectors, threshold=0.9) == with_numpy
    assert with_numpy


# deduplicate_semantic -------------------------------------------------------------


def test_keeps_one_record_per_group_and_prefers_test_posts():
    cases = [case("a"), case("b"), case("c"), case("d")]
    vectors = [axis(0), with_similarity(axis(0), 0.97), axis(2), axis(3)]
    result = deduplicate_semantic(cases, vectors, preferred_ids={"b"})

    assert [c.post_id for c in result.cases] == ["b", "c", "d"]
    [removed] = result.duplicates
    assert (removed.post_id, removed.duplicate_of, removed.reason) == (
        "a",
        "b",
        "semantic_duplicate",
    )
    assert removed.similarity == pytest.approx(0.97)


def test_without_preference_the_smallest_id_is_kept():
    result = deduplicate_semantic([case("y"), case("x")], [axis(0), axis(0)])
    assert [c.post_id for c in result.cases] == ["x"]


def test_transitive_members_are_marked():
    # a~b and b~c, but a and c are below the threshold.
    a = axis(0, 3)
    b = unit(1.0, 0.25, 0.0)
    c = unit(1.0, 0.6, 0.0)
    result = deduplicate_semantic(
        [case("a"), case("b"), case("c")], [a, b, c], threshold=0.95
    )
    reasons = {d.post_id: d.reason for d in result.duplicates}
    assert reasons == {"b": "semantic_duplicate", "c": "transitive_semantic_duplicate"}
    assert next(d for d in result.duplicates if d.post_id == "c").similarity < 0.95


def test_result_does_not_depend_on_input_order():
    cases = [case("a"), case("b"), case("c")]
    vectors = [axis(0), axis(0), axis(1)]
    forward = deduplicate_semantic(cases, vectors)
    backward = deduplicate_semantic(cases[::-1], vectors[::-1])
    assert forward.details() == backward.details()
    assert [c.post_id for c in forward.cases] == [c.post_id for c in backward.cases]


def test_repeated_ids_are_rejected():
    with pytest.raises(ValueError, match="exact deduplication"):
        deduplicate_semantic([case("a"), case("a")], [axis(0), axis(1)])


def test_report_lists_scores_but_no_narratives():
    cases = [case("a", "secret story " * 30), case("b", "secret story " * 30 + "x")]
    result = deduplicate_semantic(cases, [axis(0), axis(0)], embedding=MANIFEST)
    details = result.details()

    assert details["removed_count"] == 1
    assert details["pairs"] == [{"left": "a", "right": "b", "similarity": 1.0}]
    assert details["excluded"][0]["duplicate_of"] == "a"
    assert details["embedding"] == MANIFEST
    assert "secret" not in json.dumps(details)


def test_semantic_deduplicator_uses_the_shared_embedder():
    embedder = VectorEmbedder({"a": axis(0), "b": axis(0)})
    result = semantic_deduplicator(embedder, threshold=0.9)(
        [case("a"), case("b")], {"b"}
    )
    assert embedder.calls == 1
    assert [c.post_id for c in result.cases] == ["b"]
    assert result.threshold == 0.9 and result.embedding == MANIFEST


def test_embedding_in_chunks_keeps_order_and_reports_progress():
    np = pytest.importorskip("numpy")
    vectors = {f"p{i}": axis(i % 8) for i in range(5)}
    embedder = VectorEmbedder(vectors)
    seen = []
    matrix = embed_in_chunks(
        embedder,
        [case(f"p{i}") for i in range(5)],
        chunk_size=2,
        progress=lambda done, total: seen.append((done, total)),
    )
    assert embedder.calls == 3
    assert seen == [(2, 5), (4, 5), (5, 5)]
    assert np.array_equal(matrix, np.asarray([vectors[f"p{i}"] for i in range(5)]))


def test_real_embedder_flags_light_rewording_but_not_unrelated_posts():
    """End to end through the RAG-01 Embedder with a word-based stand-in model."""
    story = " ".join(f"word{i}" for i in range(80))
    reworded = story.replace("word3 ", "other3 ").replace("word40", "other40")
    cases = [case("a", story), case("b", reworded), case("c")]
    result = semantic_deduplicator(bag_of_words_embedder(), threshold=0.95)(cases, ())
    assert [c.post_id for c in result.cases] == ["a", "c"]


# Leakage ------------------------------------------------------------------------------


def test_leakage_check_counts_cross_and_within_partition_pairs():
    pairs = [
        SimilarPair("g1", "r1", 0.99),
        SimilarPair("d1", "r2", 0.97),
        SimilarPair("r1", "r2", 0.96),
        SimilarPair("gone", "r1", 0.99),
    ]
    leakage = check_partition_leakage(
        {"held_out": {"g1"}, "development": {"d1"}, "retrieval": {"r1", "r2"}}, pairs
    )
    assert leakage["cross_partition_pairs"] == 2
    assert leakage["within_partition_pairs"] == 1
    assert leakage["cross_partition_by_pair"] == {
        "development / retrieval": 1,
        "held_out / retrieval": 1,
    }


def test_leakage_check_rejects_overlapping_partitions():
    with pytest.raises(ValueError):
        check_partition_leakage({"held_out": {"x"}, "retrieval": {"x"}}, [])


# Pipeline (before splitting) -----------------------------------------------------------


def raw_row(post_id, words):
    row = {
        "submission_url": f"https://www.reddit.com/r/AmItheAsshole/comments/{post_id}/s/",
        "submission_title": f"AITA {post_id}",
        "submission_text": " ".join(words),
        "submission_date": "2022-01-10 12:00:00",
    }
    for rank in range(1, 6):
        row[f"top_comment_{rank}"] = f"opinion {rank}"
        row[f"top_comment_{rank}_classification"] = "NTA"
    return row


def story_words(topic):
    return [f"{topic}{i}" for i in range(60)]


def pipeline_rows():
    # train001 rewords test002; test004 rewords test003.
    train = [
        raw_row("train001", story_words("shared")[:-1] + ["changed"]),
        raw_row("train002", story_words("garden")),
    ]
    test = [
        raw_row("test001", story_words("money")),
        raw_row("test002", story_words("shared")),
        raw_row("test003", story_words("party")),
        raw_row("test004", story_words("party")[:-1] + ["edited"]),
    ]
    return train, test


def run_pipeline(semantic):
    train, test = pipeline_rows()
    return prepare(
        train,
        test,
        source_revision="synthetic",
        golden_size=2,
        development_size=1,
        golden_minimums={},
        semantic_dedup=semantic,
    )


def test_pipeline_removes_near_duplicates_before_splitting(tmp_path):
    semantic = semantic_deduplicator(bag_of_words_embedder(), threshold=0.9)
    prepared = run_pipeline(semantic)
    split = prepared.splits
    retained = {c.post_id for c in split.held_out + split.development + split.retrieval}

    # Test posts win over train posts; the smaller ID wins among test posts.
    assert retained | {c.post_id for c in split.unused_test} == {
        "test001",
        "test002",
        "test003",
        "train002",
    }
    assert split.manifest.semantic_groups == ()
    report = prepared.report
    assert report["semantic_near_duplicate_scan"] == "completed"
    semantic_report = report["semantic_deduplication"]
    assert semantic_report["removed_count"] == 2
    assert semantic_report["leakage_check"]["cross_partition_pairs"] == 0
    assert semantic_report["leakage_check"]["within_partition_pairs"] == 0
    assert report["splits"]["eligible_test_counts"] == {"NTA": 3}

    output = tmp_path / "data"
    export_prepared(prepared, output)
    details = json.loads((output / "semantic_duplicates.json").read_text())
    assert {d["post_id"] for d in details["excluded"]} == {"train001", "test004"}
    assert load_prepared(output).splits.manifest == split.manifest


def test_pipeline_without_semantic_step_is_unchanged():
    prepared = run_pipeline(None)
    assert prepared.report["semantic_near_duplicate_scan"] == "not_run"
    assert prepared.report["semantic_deduplication"] is None
    assert prepared.splits.manifest.semantic_groups is None
    assert prepared.semantic is None


# Threshold validation (development pairs) ---------------------------------------------


LONG_TEXT = ". ".join(f"sentence{i} i am really angry because of it" for i in range(6))


def test_light_edit_drops_one_middle_sentence_and_is_deterministic():
    edited = light_edit(LONG_TEXT + ".", Random(1))
    assert edited == light_edit(LONG_TEXT + ".", Random(1))
    assert len(sentences(edited)) == len(sentences(LONG_TEXT + ".")) - 1
    assert edited.startswith("sentence0") and "sentence5" in edited
    assert "i'm very upset since" in edited
    with pytest.raises(ValueError):
        light_edit("one. two. three.", Random(1))


def development_cases(count=25):
    """Distinct stories of 8 sentences; the light edit also changes "really"."""

    def sentence(i, j):
        return " ".join(f"s{i}w{j}x{k}" for k in range(12)) + (
            " really" if j == 0 else ""
        )

    return [
        case(f"dev{i:02d}", ". ".join(sentence(i, j) for j in range(8)) + ".")
        for i in range(count)
    ]


def reviewed(cases, sample_size=25, nearest_label="not_duplicate", overrides=()):
    """Candidates labelled the way a careful reviewer would for these stories."""
    review = build_review_candidates(
        cases, bag_of_words_embedder(), sample_size=sample_size
    )
    for candidate in review["candidates"]:
        candidate["label"] = (
            "duplicate" if candidate["kind"] == "edited_copy" else nearest_label
        )
    for candidate in review["candidates"]:
        if candidate["pair_id"] in overrides:
            candidate["label"] = overrides[candidate["pair_id"]]
    return review


def test_candidates_are_sampled_independently_of_similarity_and_hide_scores():
    cases = development_cases(30)
    review = build_review_candidates(cases, bag_of_words_embedder())
    candidates = review["candidates"]

    assert len(candidates) == 46  # Four reciprocal neighbour rows are collapsed.
    assert {c["kind"] for c in candidates} == {"edited_copy", "nearest_neighbour"}
    assert all(c["label"] == "" for c in candidates)
    assert all("similarity" not in c for c in candidates)
    assert review["audience"] == "private_reviewers_only"
    nearest = [c for c in candidates if c["kind"] == "nearest_neighbour"]
    assert all(c["other_id"] not in (None, c["post_id"]) for c in nearest)

    # The sample depends on the seed only, not on the embedding scores.
    other = build_review_candidates(
        cases, VectorEmbedder({c.post_id: axis(i % 8) for i, c in enumerate(cases)})
    )
    sampled = {c["post_id"] for c in candidates}
    assert {c["post_id"] for c in other["candidates"]} == sampled
    assert build_review_candidates(cases, bag_of_words_embedder()) == review


def test_candidates_need_enough_posts():
    with pytest.raises(ValueError):
        build_review_candidates(development_cases(10), bag_of_words_embedder())
    with pytest.raises(ValueError):
        build_review_candidates(
            development_cases(), bag_of_words_embedder(), sample_size=19
        )


def test_reviewed_pairs_pass_a_separating_threshold():
    cases = development_cases()
    result = evaluate_reviewed_pairs(
        reviewed(cases), cases, bag_of_words_embedder(), threshold=0.8
    )

    assert result["label_counts"] == {"duplicate": 25, "not_duplicate": 20}
    assert result["passed"] is True
    assert result["validated_before_semantic_filtering"] is True
    low, high = result["separating_range"]
    assert low < 0.8 <= high
    assert all("text" not in pair for pair in result["pairs"])


def test_reviewed_pairs_list_misses_and_false_flags():
    cases = development_cases()
    review = reviewed(cases)
    too_high = evaluate_reviewed_pairs(
        review, cases, bag_of_words_embedder(), threshold=0.999
    )
    assert too_high["passed"] is False and too_high["missed_duplicates"]
    too_low = evaluate_reviewed_pairs(
        review, cases, bag_of_words_embedder(), threshold=0.01
    )
    assert too_low["passed"] is False and too_low["flagged_non_duplicates"]


def test_a_nearest_neighbour_labelled_duplicate_counts_as_duplicate():
    cases = development_cases(40)
    review = reviewed(cases, sample_size=40)
    first = next(
        c["pair_id"] for c in review["candidates"] if c["kind"] == "nearest_neighbour"
    )
    initial_counts = len(review["candidates"]) - 40
    review = reviewed(cases, sample_size=40, overrides={first: "duplicate"})
    result = evaluate_reviewed_pairs(
        review, cases, bag_of_words_embedder(), threshold=0.8
    )

    assert result["label_counts"] == {
        "duplicate": 41,
        "not_duplicate": initial_counts - 1,
    }
    assert first in result["missed_duplicates"]


@pytest.mark.parametrize(
    "problem", ["unlabelled", "too_few", "changed_text", "unknown"]
)
def test_review_problems_are_rejected(problem):
    cases = development_cases()
    review = reviewed(cases, sample_size=20)
    candidate = review["candidates"][0]
    if problem == "unlabelled":
        candidate["label"] = ""
    elif problem == "too_few":
        candidate = next(
            c for c in review["candidates"] if c["kind"] == "nearest_neighbour"
        )
        candidate["label"] = "duplicate"
    elif problem == "changed_text":
        candidate["text"] += " edited"
    else:
        candidate["post_id"] = "missing"
    with pytest.raises(ValueError):
        evaluate_reviewed_pairs(review, cases, bag_of_words_embedder())


@pytest.mark.parametrize("status", ["completed", "anything"])
def test_semantically_filtered_data_is_refused(status):
    with pytest.raises(ValueError, match="circular"):
        ensure_not_semantically_filtered({"semantic_near_duplicate_scan": status})


@pytest.mark.parametrize("report", [{"semantic_near_duplicate_scan": "not_run"}, {}])
def test_unfiltered_data_is_accepted(report):
    ensure_not_semantically_filtered(report)


# Review regressions -----------------------------------------------------------


@pytest.mark.parametrize(
    "similarity",
    [0.9499996, math.nextafter(0.95, 0), 0.95, math.nextafter(0.95, 1), 0.9500004],
)
@pytest.mark.parametrize("edited_label", ["duplicate", "not_duplicate"])
def test_validation_decides_using_full_precision(similarity, edited_label):
    cases = development_cases()
    review = reviewed(cases)
    for candidate in review["candidates"]:
        candidate["label"] = (
            edited_label
            if candidate["kind"] == "edited_copy"
            else "not_duplicate"
            if edited_label == "duplicate"
            else "duplicate"
        )
    original_texts = {c.text for c in cases}

    class BoundaryEmbedder:
        def embed_documents(self, documents):
            return [
                axis(0)
                if d.text in original_texts
                else with_similarity(axis(0), similarity)
                for d in documents
            ]

        def manifest(self):
            return MANIFEST

    result = evaluate_reviewed_pairs(review, cases, BoundaryEmbedder())
    edits = {c["pair_id"] for c in review["candidates"] if c["kind"] == "edited_copy"}
    accepted = bool(
        find_similar_pairs(["a", "b"], [axis(0), with_similarity(axis(0), similarity)])
    )
    errors = result[
        "missed_duplicates" if edited_label == "duplicate" else "flagged_non_duplicates"
    ]
    should_error = not accepted if edited_label == "duplicate" else accepted
    assert edits.intersection(errors) == (edits if should_error else set())
    assert all(
        p["similarity"] == similarity
        for p in result["pairs"]
        if p["kind"] == "edited_copy"
    )


def reciprocal(candidate, pair_id):
    return {
        **candidate,
        "pair_id": pair_id,
        "post_id": candidate["other_id"],
        "other_id": candidate["post_id"],
        "title": candidate["other_title"],
        "other_title": candidate["title"],
        "text": candidate["other_text"],
        "other_text": candidate["text"],
    }


def test_repeated_and_reciprocal_pairs_count_once_and_order_is_stable():
    cases = development_cases()
    review = reviewed(cases)
    expected = evaluate_reviewed_pairs(review, cases, bag_of_words_embedder())
    neighbour = next(
        c for c in review["candidates"] if c["kind"] == "nearest_neighbour"
    )
    review["candidates"].extend(
        [reciprocal(neighbour, "z-reciprocal"), {**neighbour, "pair_id": "z-repeat"}]
    )
    review["candidates"].reverse()
    assert evaluate_reviewed_pairs(review, cases, bag_of_words_embedder()) == expected


def test_ten_pairs_cannot_satisfy_twenty_pair_minimum_via_reciprocals():
    cases = development_cases()
    review = reviewed(cases)
    edits = [c for c in review["candidates"] if c["kind"] == "edited_copy"]
    nearest = [c for c in review["candidates"] if c["kind"] == "nearest_neighbour"][:10]
    review["candidates"] = (
        edits + nearest + [reciprocal(c, f"reverse:{i}") for i, c in enumerate(nearest)]
    )
    with pytest.raises(ValueError, match="'not_duplicate': 10"):
        evaluate_reviewed_pairs(review, cases, bag_of_words_embedder())


def test_conflicting_reciprocal_labels_are_rejected():
    cases = development_cases()
    review = reviewed(cases)
    neighbour = next(
        c for c in review["candidates"] if c["kind"] == "nearest_neighbour"
    )
    review["candidates"].append(
        {**reciprocal(neighbour, "reverse"), "label": "duplicate"}
    )
    with pytest.raises(ValueError, match="Conflicting labels"):
        evaluate_reviewed_pairs(review, cases, bag_of_words_embedder())


def test_changed_neighbour_evidence_is_rejected():
    cases = development_cases()
    review = reviewed(cases)
    neighbour = next(
        c for c in review["candidates"] if c["kind"] == "nearest_neighbour"
    )
    neighbour["other_text"] += " changed"
    with pytest.raises(ValueError, match="Neighbour changed"):
        evaluate_reviewed_pairs(review, cases, bag_of_words_embedder())


def historical_runs(seed=42):
    train, test = pipeline_rows()
    options = {
        "source_revision": "synthetic",
        "golden_size": 2,
        "development_size": 1,
        "golden_minimums": {},
        "seed": seed,
        "split_strategy": "combined_stratified",
    }
    before = prepare(train, test, **options)
    after = prepare(
        train,
        test,
        **options,
        semantic_dedup=semantic_deduplicator(bag_of_words_embedder(), threshold=0.9),
    )
    return before, after


@pytest.mark.parametrize("seed", [42, 15])
def test_historical_development_and_its_survivor_are_excluded_after_reload(
    tmp_path, seed
):
    from asshole_ai_detector.data.semantic_provenance import (
        select_semantic_golden,
        tuning_inventory,
    )
    from asshole_ai_detector.evaluation.golden_selection import select_golden_candidates

    before, after = historical_runs(seed)
    inventory = tuning_inventory(before)
    historical = set(inventory["development_ids"])
    unsafe = historical | {
        d.duplicate_of for d in after.semantic.duplicates if d.post_id in historical
    }
    # Reproduce the original public workflow: final split alone loses history.
    assert unsafe & {c.case_id for c in select_golden_candidates(after.splits).selected}
    export_prepared(before, tmp_path / "before")
    export_prepared(after, tmp_path / "after")
    path = tmp_path / "before" / "semantic_tuning_inventory.json"
    path.write_text(json.dumps(inventory))
    details = json.loads((tmp_path / "after" / "semantic_duplicates.json").read_text())
    selection, audit = select_semantic_golden(
        load_prepared(tmp_path / "after"),
        [(load_prepared(tmp_path / "before"), json.loads(path.read_text()))],
        details,
    )
    assert not unsafe & {c.case_id for c in selection.selected}
    assert unsafe <= set(audit["excluded_ids"])
    assert (
        after.report["semantic_deduplication"]["leakage_check"]["cross_partition_pairs"]
        == 0
    )


@pytest.mark.parametrize(
    "problem",
    [
        "missing_history",
        "changed_inventory",
        "missing_removed",
        "changed_threshold",
        "changed_revision",
        "changed_payload",
    ],
)
def test_semantic_handoff_fails_closed(problem):
    from asshole_ai_detector.data.semantic_provenance import (
        select_semantic_golden,
        tuning_inventory,
    )

    before, after = historical_runs()
    inventory = tuning_inventory(before)
    histories = [(before, inventory)]
    details = after.semantic.details()
    if problem == "missing_history":
        histories = []
    elif problem == "changed_inventory":
        inventory["development_ids"] = []
    elif problem == "missing_removed":
        details["excluded"].pop()
    elif problem == "changed_threshold":
        details["threshold"] = 0.8
    elif problem == "changed_revision":
        details["embedding"] = {**details["embedding"], "revision": "different"}
    else:
        after.splits.held_out[0].title += " changed"
    with pytest.raises(ValueError):
        select_semantic_golden(after, histories, details)


@pytest.mark.parametrize("setting", ["threshold", "embedding"])
def test_semantic_audit_binds_configuration_without_changing_split_manifest(setting):
    from asshole_ai_detector.data.semantic_provenance import (
        select_semantic_golden,
        tuning_inventory,
    )

    before, after = historical_runs()
    histories = [(before, tuning_inventory(before))]
    _, first = select_semantic_golden(after, histories, after.semantic.details())
    manifest_id = after.splits.manifest.manifest_id
    if setting == "threshold":
        after.semantic.threshold = 0.91
        after.report["semantic_deduplication"]["threshold"] = 0.91
    else:
        after.semantic.embedding = {**after.semantic.embedding, "revision": "other"}
        after.report["semantic_deduplication"]["embedding"] = after.semantic.embedding
    _, second = select_semantic_golden(after, histories, after.semantic.details())
    assert first["audit_id"] != second["audit_id"]
    assert after.splits.manifest.manifest_id == manifest_id


def test_multiple_tuning_runs_are_unioned():
    from asshole_ai_detector.data.semantic_provenance import (
        select_semantic_golden,
        tuning_inventory,
    )

    before, after = historical_runs(42)
    earlier, _ = historical_runs(1)
    selection, audit = select_semantic_golden(
        after,
        [(before, tuning_inventory(before)), (earlier, tuning_inventory(earlier))],
        after.semantic.details(),
    )
    historical = (
        before.splits.manifest.development_ids | earlier.splits.manifest.development_ids
    )
    assert historical <= set(audit["excluded_ids"])
    assert not historical & {c.case_id for c in selection.selected}


def test_audit_verification_rejects_tampering_and_other_semantic_settings():
    from asshole_ai_detector.data.semantic_provenance import (
        select_semantic_golden,
        tuning_inventory,
        verify_semantic_audit,
    )

    before, after = historical_runs()
    details = after.semantic.details()
    _, audit = select_semantic_golden(
        after, [(before, tuning_inventory(before))], details
    )
    verify_semantic_audit(audit, after, details)
    with pytest.raises(ValueError, match="differs"):
        verify_semantic_audit(audit, after, {**details, "threshold": 0.8})
    audit["excluded_ids"] = []
    with pytest.raises(ValueError, match="checksum"):
        verify_semantic_audit(audit, after, details)


def test_synthetic_cli_workflow_persists_and_consumes_tuning_inventory(
    tmp_path, monkeypatch
):
    import runpy
    import sys

    from asshole_ai_detector.data.semantic_provenance import verify_semantic_audit

    # Public preparation, candidate generation/review, threshold evaluation,
    # semantic preparation/repartition and guarded EVAL-01 selection.
    cases = development_cases(80)
    rows = [raw_row(c.post_id, c.text.split()) for c in cases]
    options = {
        "source_revision": "synthetic",
        "golden_size": 10,
        "development_size": 50,
        "golden_minimums": {},
        "development_minimums": {},
        "split_strategy": "combined_stratified",
    }
    before = prepare(rows[:40], rows[40:], **options)
    first = tmp_path / "preliminary"
    export_prepared(before, first)
    review_path = tmp_path / "review.json"
    validator = runpy.run_path("scripts/validate_semantic_threshold.py")["main"]
    monkeypatch.setitem(
        validator.__globals__,
        "load_qwen3_embedder",
        lambda config: bag_of_words_embedder(),
    )
    for step in ("candidates", "evaluate"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "validate",
                step,
                "--data-dir",
                str(first),
                "--review",
                str(review_path),
                "--sample-size",
                "50",
                "--threshold",
                ".8",
            ],
        )
        validator()
        if step == "candidates":
            assert (first / "semantic_tuning_inventory.json").exists()
            review = json.loads(review_path.read_text())
            for candidate in review["candidates"]:
                candidate["label"] = (
                    "duplicate"
                    if candidate["kind"] == "edited_copy"
                    else "not_duplicate"
                )
            review_path.write_text(json.dumps(review))
    validation = json.loads((first / "semantic_threshold_validation.json").read_text())
    assert validation["passed"]
    final = prepare(
        rows[:40],
        rows[40:],
        **options,
        seed=7,
        semantic_dedup=semantic_deduplicator(bag_of_words_embedder(), threshold=0.8),
    )
    last = tmp_path / "final"
    export_prepared(final, last)
    output = tmp_path / "golden"
    selector = runpy.run_path("scripts/select_semantic_golden.py")["main"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select",
            "--data-dir",
            str(last),
            "--tuning-dir",
            str(first),
            "--output-dir",
            str(output),
        ],
    )
    selector()
    audit = json.loads((output / "semantic_selection_audit.json").read_text())
    selected = json.loads((output / "golden_candidates.json").read_text())
    assert (
        not {c["case_id"] for c in selected["candidates"]}
        & before.splits.manifest.development_ids
    )
    assert set(audit["excluded_ids"]) == before.splits.manifest.development_ids
    verify_semantic_audit(audit, load_prepared(last), final.semantic.details())
    with pytest.raises(FileExistsError):
        selector()
    (first / "semantic_tuning_inventory.json").unlink()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select",
            "--data-dir",
            str(last),
            "--tuning-dir",
            str(first),
            "--output-dir",
            str(tmp_path / "missing"),
        ],
    )
    with pytest.raises(FileNotFoundError):
        selector()


def test_candidate_builder_collapses_mutual_nearest_neighbours():
    cases = development_cases(20)
    vectors = {c.post_id: axis(i // 2, 10) for i, c in enumerate(cases)}
    review = build_review_candidates(cases, VectorEmbedder(vectors), sample_size=20)
    nearest = [c for c in review["candidates"] if c["kind"] == "nearest_neighbour"]
    assert len(nearest) == 10
    assert len({tuple(sorted((c["post_id"], c["other_id"]))) for c in nearest}) == 10
    assert (
        build_review_candidates(cases[::-1], VectorEmbedder(vectors), sample_size=20)
        == review
    )


def test_register_tuning_needs_no_model_and_refuses_changed_inventory(
    tmp_path, monkeypatch
):
    import runpy
    import sys

    before, _ = historical_runs()
    export_prepared(before, tmp_path)
    main = runpy.run_path("scripts/validate_semantic_threshold.py")["main"]

    def no_model(config):
        raise AssertionError("Registration must not load a model")

    monkeypatch.setitem(main.__globals__, "load_qwen3_embedder", no_model)
    monkeypatch.setattr(
        sys, "argv", ["validate", "register", "--data-dir", str(tmp_path)]
    )
    main()
    main()  # Idempotent registration of the same inventory.
    path = tmp_path / "semantic_tuning_inventory.json"
    inventory = json.loads(path.read_text())
    inventory["development_ids"] = []
    path.write_text(json.dumps(inventory))
    with pytest.raises(ValueError, match="Persisted tuning inventory differs"):
        main()


def test_transitive_tuning_duplicate_excludes_its_group_survivor():
    from asshole_ai_detector.data.semantic_provenance import (
        select_semantic_golden,
        tuning_inventory,
    )

    rows = [raw_row(name, story_words(name)) for name in ("a", "b", "c", "d", "e", "f")]
    vectors = {
        "a": axis(0),
        "b": unit(1, 0.25, 0, 0, 0, 0, 0, 0),
        "c": unit(1, 0.6, 0, 0, 0, 0, 0, 0),
        "d": axis(3),
        "e": axis(4),
        "f": axis(5),
    }
    options = {
        "source_revision": "synthetic",
        "golden_size": 2,
        "development_size": 3,
        "golden_minimums": {},
        "split_strategy": "combined_stratified",
    }
    # Use a reproducible preliminary split that exposes c (transitively linked to a).
    before = next(
        p
        for seed in range(20)
        if "c"
        in (
            p := prepare([], rows, **options, seed=seed)
        ).splits.manifest.development_ids
    )
    final = prepare(
        [],
        rows,
        **{**options, "development_size": 1},
        semantic_dedup=semantic_deduplicator(VectorEmbedder(vectors)),
    )
    assert (
        next(d for d in final.semantic.duplicates if d.post_id == "c").reason
        == "transitive_semantic_duplicate"
    )
    _, audit = select_semantic_golden(
        final, [(before, tuning_inventory(before))], final.semantic.details()
    )
    assert {"a", "c"} <= set(audit["excluded_ids"])
