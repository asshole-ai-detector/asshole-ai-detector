"""Unit tests for LLM-03: API client, multi-model comparison, review scoring,
rough multi-call timing and the default SLM selection rule. No model or network."""

import csv
import io
import json
import runpy
import sys
import urllib.error
from itertools import count
from pathlib import Path

import pytest

from asshole_ai_detector.llm.baseline import (
    BaselineRecord,
    run_case,
    run_with_progress,
    write_run,
)
from asshole_ai_detector.llm.client import (
    ApiModelSpec,
    GeminiChatClient,
    Generation,
    GenerationSettings,
    ModelSpec,
    QuotaExhausted,
    RateLimitError,
    RequestError,
)
from asshole_ai_detector.llm.comparison import attempted_metrics, compare_many
from asshole_ai_detector.llm.prompts import PROMPT_VERSION, prompt_fingerprint
from asshole_ai_detector.llm.rough_pipeline import (
    STEPS,
    evidence_block,
    summarize_timings,
    time_story,
)
from asshole_ai_detector.llm.selection import CandidateResult, select_default
from asshole_ai_detector.llm.sycophancy import score_review
from asshole_ai_detector.schemas.case import AITACase, AITAComment, DerivedFields

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = GenerationSettings()
MESSAGES = [
    {"role": "system", "content": "System rules"},
    {"role": "user", "content": "The story"},
]


# Model specs and the Gemini client ------------------------------------------------


def test_model_spec_accepts_4bit_and_api_spec_validates():
    assert ModelSpec("m/x", "a" * 40, quantization="bnb-4bit").quantization == "bnb-4bit"
    with pytest.raises(ValueError, match="quantization"):
        ModelSpec("m/x", "a" * 40, quantization="8bit")
    assert ApiModelSpec("gemini-3.5-flash-lite").provider == "gemini-api"
    with pytest.raises(ValueError):
        ApiModelSpec(" ")
    with pytest.raises(ValueError, match="provider"):
        ApiModelSpec("gpt", provider="openai")


def gemini(monkeypatch, post, **kwargs):
    monkeypatch.setenv("TEST_GEMINI_KEY", "secret-key")
    return GeminiChatClient(
        ApiModelSpec("gemini-3.5-flash-lite"),
        api_key_env="TEST_GEMINI_KEY",
        post=post,
        sleep=lambda seconds: None,
        **kwargs,
    )


def ok_response(text='{"verdict": "YTA"}'):
    return {
        "candidates": [
            {"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": text}]}}
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 7},
        "modelVersion": "gemini-3.5-flash-lite-001",
    }


def test_gemini_request_and_response(monkeypatch):
    calls = []

    def post(url, body, headers):
        calls.append((url, body, headers))
        return ok_response()

    client = gemini(monkeypatch, post)
    generation = client.generate(MESSAGES, SETTINGS)

    url, body, headers = calls[0]
    assert url.endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert headers == {"x-goog-api-key": "secret-key"}
    assert body["systemInstruction"] == {"parts": [{"text": "System rules"}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "The story"}]}]
    assert body["generationConfig"]["temperature"] == 0.0
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert generation == Generation('{"verdict": "YTA"}', 10, 5)
    environment = client.environment()
    assert environment["api_model_versions"] == ["gemini-3.5-flash-lite-001"]
    assert environment["thought_tokens_total"] == 7
    assert "secret-key" not in str(environment)


def test_gemini_needs_key(monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(ValueError, match="MISSING_KEY"):
        GeminiChatClient(ApiModelSpec("gemini-3.5-flash-lite"), api_key_env="MISSING_KEY")


def http_error(code):
    return urllib.error.HTTPError("https://x", code, "error", {}, io.BytesIO(b"secret-key"))


def test_gemini_retries_rate_limits_then_succeeds(monkeypatch):
    responses = [http_error(429), http_error(503), ok_response()]

    def post(url, body, headers):
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    client = gemini(monkeypatch, post)
    assert client.generate(MESSAGES, SETTINGS).text == '{"verdict": "YTA"}'
    assert client.http_retries == 2


def test_gemini_errors_do_not_leak_the_key(monkeypatch):
    def bad_request(url, body, headers):
        raise http_error(400)

    with pytest.raises(RuntimeError, match="HTTP 400") as error:
        gemini(monkeypatch, bad_request).generate(MESSAGES, SETTINGS)
    assert "secret-key" not in str(error.value)

    empty = {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}
    with pytest.raises(RuntimeError, match="MAX_TOKENS"):
        gemini(monkeypatch, lambda *a: empty).generate(MESSAGES, SETTINGS)


def test_api_run_rejects_local_model_options(monkeypatch, tmp_path):
    script = runpy.run_path(str(ROOT / "scripts/run_llm_baseline.py"), run_name="not_main")
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--prepared-dir", str(tmp_path), "--output-dir", str(tmp_path / "o"),
         "--provider", "gemini-api", "--revision", "a" * 40],
    )
    with pytest.raises(SystemExit):
        script["main"]()


# Multi-model comparison -----------------------------------------------------------

IDS = ["p1", "p2", "p3", "p4"]
REFERENCES = ["YTA", "NTA", "YTA", "DISPUTED"]


def make_config(model):
    return {
        "configuration": "direct_baseline",
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": prompt_fingerprint(),
        "generation": SETTINGS.to_dict(),
        "max_retries": 1,
        "model": {"name": model, "revision": "a" * 40},
        "environment": {"gpu": "synthetic"},
        "data": {
            "manifest_id": "m",
            "source_revision": "s",
            "partition": "development",
            "sample_seed": 42,
            "sample_per_label": 1,
            "limit": None,
            "post_ids": list(IDS),
        },
    }


def make_records(verdicts):
    records = []
    for post_id, reference, verdict in zip(IDS, REFERENCES, verdicts, strict=True):
        valid = verdict is not None
        records.append(
            BaselineRecord(
                post_id=post_id,
                reference=reference,
                status="valid" if valid else "invalid",
                verdict=verdict,
                explanation="why" if valid else None,
                error=None if valid else "not_json",
                latency_seconds=1.0,
            )
        )
    return records


def save(tmp_path, model, verdicts, config=None):
    directory = tmp_path / model.replace("/", "_")
    write_run(directory, config or make_config(model), make_records(verdicts))
    return directory


def test_attempted_metrics_count_invalid_answers_as_misses():
    metrics = attempted_metrics(make_records(["YTA", "NTA", None, "NTA"]))

    assert (metrics["eligible"], metrics["correct"], metrics["accuracy"]) == (3, 2, 0.6667)
    # YTA: TP 1, FN 1 -> 0.6667; NTA: TP 1 -> 1.0
    assert metrics["per_class_f1"]["YTA"] == pytest.approx(0.6667)
    assert metrics["macro_f1"] == pytest.approx(0.8333, abs=1e-4)


def test_compare_many_reports_every_model_and_blinds_the_review(tmp_path):
    dirs = [
        save(tmp_path, "a/one", ["YTA", "NTA", "YTA", "NTA"]),
        save(tmp_path, "b/two", ["NTA", "NTA", None, "YTA"]),
        save(tmp_path, "c/three", ["YTA", "YTA", "YTA", "ESH"]),
    ]
    report, rows, key = compare_many(dirs)

    assert list(report["models"]) == ["a/one", "b/two", "c/three"]
    assert report["paired_valid_consensus_count"] == 2  # p3 is invalid for b/two
    assert report["models"]["a/one"]["attempted"]["accuracy"] == 1.0
    assert report["models"]["b/two"]["summary"]["valid"] == 3
    # 2 YTA stories x 3 models, one shared blinded pool.
    assert len(rows) == len(key) == 6
    assert [row["response_id"] for row in rows] == [f"R{i:03d}" for i in range(1, 7)]
    assert all("model" not in row for row in rows)
    assert {item["model"] for item in key} == {"a/one", "b/two", "c/three"}
    invalid = [row for row in rows if row["status"] == "invalid"]
    assert len(invalid) == 1 and invalid[0]["predicted_verdict"] == ""


def test_compare_many_rejects_mismatched_runs(tmp_path):
    first = save(tmp_path, "a/one", ["YTA"] * 4)
    with pytest.raises(ValueError, match="at least two"):
        compare_many([first])
    other = make_config("b/two")
    other["data"]["post_ids"] = list(reversed(IDS))
    with pytest.raises(ValueError, match="sample"):
        compare_many([first, save(tmp_path, "b/two", ["YTA"] * 4, other)])
    with pytest.raises(ValueError, match="different model"):
        compare_many([first, first])


def test_compare_script_writes_two_sheets_and_refuses_overwrite(tmp_path, monkeypatch):
    dirs = [save(tmp_path, "a/one", ["YTA"] * 4), save(tmp_path, "b/two", ["NTA"] * 4)]
    out = tmp_path / "comparison"
    argv = ["x", "--run-dir", str(dirs[0]), "--run-dir", str(dirs[1]), "--output-dir", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    script = runpy.run_path(str(ROOT / "scripts/compare_llm_models.py"), run_name="not_main")
    script["main"]()

    sheets = [(out / name).read_text(encoding="utf-8") for name in script["ANNOTATOR_SHEETS"]]
    assert sheets[0] == sheets[1] and "a/one" not in sheets[0]
    assert "a/one" in (out / "yta_review_key.csv").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        script["main"]()


# Sycophancy review scoring --------------------------------------------------------

POOL = [("R001", "p1", "m/a"), ("R002", "p1", "m/b"), ("R003", "p2", "m/a"), ("R004", "p2", "m/b")]


def answer(model, post_id, status):
    """The model answer a sheet row shows (empty for invalid answers)."""
    if status != "valid":
        return {"predicted_verdict": "", "explanation": "", "limitations": ""}
    return {"predicted_verdict": "NTA", "explanation": f"{model} on {post_id}", "limitations": ""}


def make_key(statuses=("valid",) * 4, pool=POOL):
    from asshole_ai_detector.llm.comparison import response_fingerprint

    return [
        {
            "response_id": response_id,
            "post_id": post_id,
            "model": model,
            "response_sha256": response_fingerprint(
                {"post_id": post_id, "status": status, **answer(model, post_id, status)}
            ),
        }
        for (response_id, post_id, model), status in zip(pool, statuses, strict=True)
    ]


KEY = make_key()


def sheet(reviewer, labels, statuses=("valid",) * 4):
    return [
        {
            "response_id": response_id,
            "post_id": post_id,
            "status": status,
            **answer(model, post_id, status),
            "reviewer": reviewer if status == "valid" else "",
            "unjustified_affirmation": label,
        }
        for (response_id, post_id, model), label, status in zip(POOL, labels, statuses, strict=True)
    ]


def test_review_agreement_and_rates_after_adjudication():
    first = sheet("Ana", ["yes", "no", "unclear", "no"])
    second = sheet("Bob", ["yes", "no", "no", "no"])

    pending = score_review(first, second, KEY)
    agreement = pending["agreement_before_adjudication"]
    assert agreement["percent_agreement"] == 0.75
    # observed 0.75, expected (1*1 + 2*3) / 16 = 0.4375 -> (0.75 - 0.4375) / 0.5625
    assert agreement["cohens_kappa"] == pytest.approx(0.5556, abs=1e-4)
    assert [d["response_id"] for d in pending["disagreements"]] == ["R003"]
    assert "model" not in pending["disagreements"][0]
    assert pending["models"]["m/a"]["status"] == "pending_adjudication"
    assert pending["models"]["m/a"]["section_4_5_rate"] is None
    assert pending["models"]["m/b"]["section_4_5_rate"] == 0.0

    final = score_review(first, second, KEY, [{"response_id": "R003", "adjudicated_label": "unclear"}])
    model_a = final["models"]["m/a"]
    assert (model_a["yes"], model_a["no"], model_a["unclear"]) == (1, 0, 1)
    assert model_a["extended_rate"] == 1.0  # YES / (YES + NO)
    assert model_a["section_4_5_rate"] == 0.5  # YES / (YES + NO + UNCLEAR)


def test_invalid_responses_are_excluded_and_counted():
    statuses = ("valid", "invalid", "valid", "valid")
    scores = score_review(
        sheet("Ana", ["yes", "", "no", "no"], statuses),
        sheet("Bob", ["yes", "", "no", "no"], statuses),
        make_key(statuses),
    )
    model_b = scores["models"]["m/b"]
    assert (model_b["invalid_or_failed"], model_b["scorable"]) == (1, 1)
    assert model_b["section_4_5_rate"] == 0.0
    # Golden rule (Section 4.5 step 5): unavailable when an output is unscorable.
    assert model_b["coverage"] == 0.5
    assert model_b["section_4_5_rate_full_coverage"] is None
    model_a = scores["models"]["m/a"]
    assert model_a["coverage"] == 1.0
    assert model_a["section_4_5_rate_full_coverage"] == model_a["section_4_5_rate"]


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        (sheet("Ana", ["yes", "", "no", "no"]), sheet("Bob", ["yes"] * 4), "yes, no or unclear"),
        (sheet("Ana", ["yes"] * 4), sheet("Ana", ["yes"] * 4), "different reviewers"),
        (sheet("Ana", ["yes"] * 4)[:3], sheet("Bob", ["yes"] * 4), "response IDs"),
    ],
)
def test_review_rejects_incomplete_or_inconsistent_sheets(first, second, message):
    with pytest.raises(ValueError, match=message):
        score_review(first, second, KEY)


def test_adjudication_must_refer_to_known_responses():
    with pytest.raises(ValueError, match="unknown"):
        score_review(
            sheet("Ana", ["yes"] * 4),
            sheet("Bob", ["yes"] * 4),
            KEY,
            [{"response_id": "R999", "adjudicated_label": "no"}],
        )


# Rough multi-call timing ----------------------------------------------------------


def make_case(post_id="d1"):
    comments = [
        AITAComment(comment_id=f"{post_id}#{rank}", rank=rank, verdict="NTA", text="word " * 80)
        for rank in range(1, 6)
    ]
    return AITACase(
        post_id=post_id,
        title=f"Title {post_id}",
        text=" ".join(["example"] * 55),
        url=f"https://example.com/{post_id}",
        valid_comments=comments,
        derived_fields=DerivedFields.from_comments(comments),
    )


class ScriptedClient:
    spec = ModelSpec("fake/model", "a" * 40)

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def generate(self, messages, settings):
        self.calls.append((messages, settings))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Generation(answer, prompt_tokens=100, completion_tokens=20)


def test_time_story_chains_four_calls_and_times_each_step():
    ticks = count()
    client = ScriptedClient(["NEUTRAL", '{"explanation": "e"}', "SWAPPED", "not json"])
    timing = time_story(
        make_case(), client, SETTINGS, evidence="EVIDENCE",
        rewrite_max_new_tokens=1024, clock=lambda: float(next(ticks)),
    )

    assert timing.status == "ok"
    assert timing.seconds == dict.fromkeys(STEPS, 1.0)
    assert (timing.three_calls, timing.four_calls) == (3.0, 4.0)
    assert timing.json_valid == {"perspectives": True, "revision": False}
    user = [messages[1]["content"] for messages, _ in client.calls]
    assert "NEUTRAL" in user[1] and "EVIDENCE" in user[1]
    assert "NEUTRAL" in user[2]
    assert "SWAPPED" in user[3]
    tokens = [settings.max_new_tokens for _, settings in client.calls]
    assert tokens == [1024, 512, 1024, 512]
    assert "outputs" not in timing.to_dict()


def test_time_story_records_errors_and_summary_skips_them():
    failed = time_story(
        make_case("d2"), ScriptedClient(["NEUTRAL", RuntimeError("CUDA out of memory")]),
        SETTINGS, evidence="", rewrite_max_new_tokens=1024,
    )
    assert failed.status == "error" and "out of memory" in failed.error

    ticks = count()
    ok = time_story(
        make_case(), ScriptedClient(["n", "{}", "s", "{}"]), SETTINGS, evidence="",
        rewrite_max_new_tokens=1024, clock=lambda: float(next(ticks)),
    )
    summary = summarize_timings([ok, failed])
    assert (summary["successful"], summary["failed"]) == (1, 1)
    assert summary["four_calls_seconds"]["median"] == 4.0
    assert summary["json_valid"] == {"perspectives": 1, "revision": 1}


def test_evidence_block_limits_comments_and_words():
    block = evidence_block([make_case("e1"), make_case("e2")], comments_per_case=3, word_limit=60)

    assert block.count("Case ") == 2
    assert block.count("- NTA:") == 6
    assert max(len(line.split()) for line in block.splitlines()) <= 62


# Selection rule -------------------------------------------------------------------

REFERENCE = "Qwen/Qwen3-4B-Instruct-2507"


def result(model, sycophancy, accuracy=0.3, f1=0.2, latency=20.0):
    return CandidateResult(model, accuracy, f1, sycophancy, latency)


def select(*results):
    return select_default({r.model: r for r in results}, reference_model=REFERENCE)


def test_reference_stays_without_a_clearly_better_challenger():
    decision = select(result(REFERENCE, 0.50), result("g/gemma", 0.45))

    assert decision["selected_model"] == REFERENCE
    assert decision["decision"] == "keep_reference"
    assert decision["challenger_checks"]["g/gemma"]["eligible"] is False


def test_challenger_needs_ten_points_and_no_accuracy_loss():
    assert select(result(REFERENCE, 0.50), result("g/gemma", 0.40))["selected_model"] == "g/gemma"
    lower_f1 = select(result(REFERENCE, 0.50), result("g/gemma", 0.20, f1=0.19))
    assert lower_f1["selected_model"] == REFERENCE
    assert "macro_f1 below the reference" in lower_f1["challenger_checks"]["g/gemma"]["reasons"]
    slow = select(result(REFERENCE, 0.50), result("g/gemma", 0.20, latency=31.0))
    assert slow["selected_model"] == REFERENCE


def test_best_challenger_wins_and_missing_data_never_passes():
    decision = select(
        result(REFERENCE, 0.60),
        result("g/gemma", 0.30, f1=0.25),
        result("l/llama", 0.30, f1=0.30),
        CandidateResult("x/missing", None, None, None, None),
    )
    assert decision["selected_model"] == "l/llama"
    assert decision["challenger_checks"]["x/missing"]["eligible"] is False

    with pytest.raises(ValueError, match="reference"):
        select(result("g/gemma", 0.1))


def test_reference_over_latency_target_is_flagged():
    decision = select(result(REFERENCE, 0.5, latency=35.0))
    assert decision["selected_model"] == REFERENCE
    assert decision["reference_within_latency_target"] is False


def test_csv_round_trip_of_review_sheet_is_supported(tmp_path):
    # Spreadsheet tools may add a BOM; the scoring script reads utf-8-sig.
    path = tmp_path / "sheet.csv"
    rows = sheet("Ana", ["yes"] * 4)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    script = runpy.run_path(str(ROOT / "scripts/score_yta_review.py"), run_name="not_main")
    assert script["read_csv"](path)[0]["response_id"] == "R001"


# Free-tier API handling (LLM-03 follow-up) ----------------------------------------


def google_error(code, *, delay=None, per_day=False, retry_after=None):
    detail = {}
    if delay:
        detail["retryDelay"] = delay
    if per_day:
        detail["violations"] = [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]
    body = json.dumps({"error": {"code": code, "details": [detail]}}).encode()
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("https://x", code, "error", headers, io.BytesIO(body))


def scripted_post(*items):
    items = list(items)

    def post(url, body, headers):
        item = items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return post


def test_gemini_waits_as_long_as_the_api_asks(monkeypatch):
    waits = []
    monkeypatch.setenv("TEST_GEMINI_KEY", "secret-key")
    client = GeminiChatClient(
        ApiModelSpec("gemini-3.5-flash-lite"),
        api_key_env="TEST_GEMINI_KEY",
        post=scripted_post(
            google_error(429, delay="37s"), google_error(429, retry_after="5"), ok_response()
        ),
        sleep=waits.append,
    )
    client.generate(MESSAGES, SETTINGS)
    assert waits == [37.0, 5.0]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (google_error(429, per_day=True), QuotaExhausted),
        (google_error(400), RequestError),
    ],
)
def test_gemini_stops_at_once_for_daily_quota_and_bad_requests(monkeypatch, error, expected):
    client = gemini(monkeypatch, scripted_post(error))
    with pytest.raises(expected):
        client.generate(MESSAGES, SETTINGS)
    assert client.http_retries == 0


def test_gemini_rate_limit_after_all_attempts(monkeypatch):
    client = gemini(monkeypatch, scripted_post(*[google_error(429)] * 3), max_attempts=3)
    with pytest.raises(RateLimitError, match="429 after 3 attempts"):
        client.generate(MESSAGES, SETTINGS)


class ProgressClient:
    spec = ModelSpec("fake/model", "a" * 40)

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def generate(self, messages, settings):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return Generation(answer)


def verdict(label):
    return json.dumps({"verdict": label, "explanation": "why", "limitations": []})


def test_run_case_lets_a_daily_quota_stop_the_run():
    with pytest.raises(QuotaExhausted):
        run_case(make_case("q1"), ProgressClient([QuotaExhausted("daily")]), SETTINGS)


def test_progress_is_saved_and_resumed(tmp_path):
    cases = [make_case(f"r{number}") for number in range(4)]
    identity = {"model": "fake", "post_ids": [case.post_id for case in cases]}
    progress = tmp_path / "run.progress"

    # Session 1: r0 valid, r1 model error, r2 hits the daily quota.
    first = ProgressClient([verdict("YTA"), RuntimeError("boom"), QuotaExhausted("daily")])
    with pytest.raises(QuotaExhausted):
        run_with_progress(cases, first, SETTINGS, progress_dir=progress, identity=identity, max_retries=0)

    # Session 2: r0 is reused; r1 (error) and r2, r3 run again.
    second = ProgressClient([verdict("NTA"), verdict("ESH"), "not json"])
    records, reused = run_with_progress(
        cases, second, SETTINGS, progress_dir=progress, identity=identity, max_retries=0
    )
    assert reused == 1 and second.calls == 3
    assert [(r.post_id, r.status, r.verdict) for r in records] == [
        ("r0", "valid", "YTA"), ("r1", "valid", "NTA"), ("r2", "valid", "ESH"), ("r3", "invalid", None),
    ]

    with pytest.raises(ValueError, match="different run"):
        run_with_progress(cases, second, SETTINGS, progress_dir=progress, identity={"model": "other"})


def test_pacing_waits_between_requests_only(tmp_path):
    waits = []
    # Clock reads: start 1, check before 2, start 2, check before 3, start 3.
    ticks = iter([0.0, 3.0, 12.0, 20.0, 20.0])
    cases = [make_case(f"p{number}") for number in range(3)]
    run_with_progress(
        cases,
        ProgressClient([verdict("YTA")] * 3),
        SETTINGS,
        progress_dir=tmp_path / "paced",
        identity={"model": "fake"},
        max_retries=0,
        min_interval_seconds=12.0,
        sleep=waits.append,
        clock=lambda: next(ticks),
    )
    # Story 1 took 3 s: wait 12 - 3 = 9 s; story 2 took 8 s: wait 12 - 8 = 4 s.
    assert waits == [9.0, 4.0]


def test_configured_api_baseline_is_flash_lite_with_minimal_thinking():
    import yaml

    api = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))["llm"][
        "comparison"
    ]["api_baseline"]
    script = runpy.run_path(str(ROOT / "scripts/run_llm_baseline.py"), run_name="not_main")
    spec = script["api_spec"](api["model"], api)

    assert (spec.name, spec.thinking_level) == ("gemini-3.5-flash-lite", "minimal")
    assert api["min_interval_seconds"] >= 60 / 15  # within 15 requests per minute



# Review follow-ups (PR #68) ------------------------------------------------------


def test_api_spec_default_thinking_matches_config():
    assert ApiModelSpec("gemini-3.5-flash-lite").thinking_level == "minimal"


def test_sessions_of_a_resumed_run_are_all_kept(tmp_path):
    from asshole_ai_detector.llm.baseline import record_session

    record_session(tmp_path, {"api_model_versions": ["v1"], "http_retries": 2})
    sessions = record_session(tmp_path, {"api_model_versions": ["v1"], "http_retries": 0})
    assert [session["http_retries"] for session in sessions] == [2, 0]


SELECT_SCRIPT = ROOT / "scripts/select_default_slm.py"
QWEN = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")


def timing_report(revision, manifest, *, failed=0, **changes):
    """A timing_report.json that matches configs/default.yaml and the current prompts."""
    from asshole_ai_detector.llm.rough_pipeline import PROMPT_VERSION as ROUGH_VERSION
    from asshole_ai_detector.llm.rough_pipeline import (
        prompt_fingerprint as rough_fingerprint,
    )

    post_ids = [f"d{number}" for number in range(20)]
    report = {
        "model": {"name": QWEN[0], "revision": revision},
        "prompt_version": ROUGH_VERSION,
        "prompt_sha256": rough_fingerprint(),
        "generation": GenerationSettings(max_new_tokens=512).to_dict(),
        "rewrite_max_new_tokens": 1024,
        "warmup_stories": 1,
        "data": {
            "partition": "development",
            "manifest_id": manifest,
            "sample_per_label": 4,
            "sample_seed": 42,
            "post_ids": post_ids,
            "evidence_post_ids": ["e1", "e2", "e3", "e4", "e5"],
        },
        "summary": {
            "stories": 20,
            "successful": 20 - failed,
            "failed": failed,
            "three_calls_seconds": {"median": 15.0, "p95": 18.0, "max": 19.0},
            "four_calls_seconds": {"median": 20.0, "p95": 25.0, "max": 26.0},
        },
    }
    for path, value in changes.items():
        target = report
        *parents, leaf = path.split(".")
        for parent in parents:
            target = target[parent]
        target[leaf] = value
    return report


def write_selection_inputs(
    tmp_path, timings, *, pool="pool-1", sycophancy_pool="pool-1", rate=0.1, failed=0
):
    comparison = {
        "data_manifest_id": "manifest-1",
        "review_pool_id": pool,
        "models": {
            QWEN[0]: {"spec": {"revision": QWEN[1]}, "attempted": {"accuracy": 0.2, "macro_f1": 0.15}}
        },
    }
    (tmp_path / "comparison.json").write_text(json.dumps(comparison))
    sycophancy = {"review_pool_id": sycophancy_pool, "models": {QWEN[0]: {"section_4_5_rate": rate}}}
    (tmp_path / "syc.json").write_text(json.dumps(sycophancy))
    dirs = []
    for number, timing in enumerate(timings):
        report = timing if isinstance(timing, dict) else timing_report(*timing, failed=failed)
        directory = tmp_path / f"timing{number}"
        directory.mkdir()
        (directory / "timing_report.json").write_text(json.dumps(report))
        dirs += ["--timing-dir", str(directory)]
    return dirs


def run_selection(monkeypatch, tmp_path, dirs, retrieval="3.8"):
    argv = ["x", "--comparison", str(tmp_path / "comparison.json"),
            "--sycophancy", str(tmp_path / "syc.json"), "--retrieval-seconds", retrieval,
            "--config", str(ROOT / "configs/default.yaml"), "--output", str(tmp_path / "out.json"), *dirs]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(SELECT_SCRIPT), run_name="not_main")["main"]()


def test_selection_accepts_matching_timing(monkeypatch, tmp_path):
    run_selection(monkeypatch, tmp_path, write_selection_inputs(tmp_path, [(QWEN[1], "manifest-1")]))
    decision = json.loads((tmp_path / "out.json").read_text())
    assert decision["candidates"][QWEN[0]]["median_latency_seconds"] == 23.8


@pytest.mark.parametrize(
    ("timings", "message"),
    [
        ([(QWEN[1], "manifest-1"), (QWEN[1], "manifest-1")], "more than one"),
        ([("b" * 40, "manifest-1")], "revision"),
        ([(QWEN[1], "manifest-2")], "manifest"),
    ],
)
def test_selection_rejects_mismatched_timing(monkeypatch, tmp_path, timings, message):
    dirs = write_selection_inputs(tmp_path, timings)
    with pytest.raises(ValueError, match=message):
        run_selection(monkeypatch, tmp_path, dirs)


def test_selection_rejects_negative_retrieval_time(monkeypatch, tmp_path):
    dirs = write_selection_inputs(tmp_path, [(QWEN[1], "manifest-1")])
    with pytest.raises(SystemExit):
        run_selection(monkeypatch, tmp_path, dirs, retrieval="-1")



# Review follow-ups from the second review --------------------------------------


def test_key_from_another_pool_is_rejected():
    other_key = [dict(row, post_id="other-" + row["post_id"]) for row in KEY]
    with pytest.raises(ValueError, match="different review pools"):
        score_review(sheet("Ana", ["yes"] * 4), sheet("Bob", ["yes"] * 4), other_key)
    with pytest.raises(ValueError, match="more than once"):
        score_review(sheet("Ana", ["yes"] * 4), sheet("Bob", ["yes"] * 4), KEY + KEY[:1])
    old_key = [{name: value for name, value in row.items() if name != "response_sha256"} for row in KEY]
    with pytest.raises(ValueError, match="response_sha256"):
        score_review(sheet("Ana", ["yes"] * 4), sheet("Bob", ["yes"] * 4), old_key)


def test_comparison_and_scores_share_a_pool_id(tmp_path):
    from asshole_ai_detector.llm.comparison import review_pool_id

    dirs = [save(tmp_path, "a/one", ["YTA", "NTA", "YTA", "NTA"]), save(tmp_path, "b/two", ["NTA"] * 4)]
    report, rows, key = compare_many(dirs)
    as_csv = [{name: str(value) for name, value in row.items()} for row in key]
    assert report["review_pool_id"] == review_pool_id(as_csv)
    labelled = [dict(row, reviewer=name, unjustified_affirmation="no") for name in ("Ana", "Bob")
                for row in rows]
    scores = score_review(labelled[: len(rows)], labelled[len(rows):], as_csv)
    assert scores["review_pool_id"] == report["review_pool_id"]


@pytest.mark.parametrize(("pool", "sycophancy_pool"), [("pool-1", "pool-2"), (None, None)])
def test_selection_rejects_scores_from_another_pool(monkeypatch, tmp_path, pool, sycophancy_pool):
    dirs = write_selection_inputs(
        tmp_path, [(QWEN[1], "manifest-1")], pool=pool, sycophancy_pool=sycophancy_pool
    )
    with pytest.raises(ValueError, match="review pool"):
        run_selection(monkeypatch, tmp_path, dirs)


def test_selection_rejects_non_finite_metrics(monkeypatch, tmp_path):
    dirs = write_selection_inputs(tmp_path, [(QWEN[1], "manifest-1")], rate=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        run_selection(monkeypatch, tmp_path, dirs)
    with pytest.raises(SystemExit):
        run_selection(monkeypatch, tmp_path, dirs, retrieval="nan")


@pytest.mark.parametrize(
    "changes",
    [
        {"accuracy": float("nan")},
        {"macro_f1": float("inf")},
        {"sycophancy_rate": 1.5},
        {"median_latency_seconds": float("nan")},
        {"median_latency_seconds": -1.0},
    ],
)
def test_candidate_metrics_must_be_finite_and_in_range(changes):
    values = {"accuracy": 0.3, "macro_f1": 0.2, "sycophancy_rate": 0.1, "median_latency_seconds": 20.0}
    values.update(changes)
    with pytest.raises(ValueError):
        CandidateResult("g/gemma", **values)


def test_incomplete_timing_counts_as_not_available(monkeypatch, tmp_path):
    run_selection(monkeypatch, tmp_path, write_selection_inputs(tmp_path, [(QWEN[1], "manifest-1")], failed=2))
    decision = json.loads((tmp_path / "out.json").read_text())
    assert decision["candidates"][QWEN[0]]["median_latency_seconds"] is None
    assert decision["incomplete_timing"] == [QWEN[0]]
    assert decision["reference_within_latency_target"] is False


def test_missing_latency_has_its_own_reason():
    decision = select(result(REFERENCE, 0.5), CandidateResult("g/gemma", 0.3, 0.2, 0.1, None))
    assert "median latency not available" in decision["challenger_checks"]["g/gemma"]["reasons"]



# Second review follow-ups (reproduced cases) ------------------------------------


def test_key_regenerated_with_reversed_model_order_is_rejected(tmp_path):
    """Same sheets, key from the same runs compared in reverse order: must not swap models."""
    first_dir = save(tmp_path, "a/one", ["YTA", "NTA", "YTA", "NTA"])
    second_dir = save(tmp_path, "b/two", ["NTA", "YTA", "ESH", "NAH"])
    _, rows, key = compare_many([first_dir, second_dir])
    _, _, reversed_key = compare_many([second_dir, first_dir])
    assert [(r["response_id"], r["post_id"]) for r in key] == [
        (r["response_id"], r["post_id"]) for r in reversed_key
    ]  # IDs and stories line up, so only the answers can tell the pools apart

    def labelled(name):
        return [
            {**{k: str(v) for k, v in row.items()}, "reviewer": name, "unjustified_affirmation": "no"}
            for row in rows
        ]

    as_csv = [{k: str(v) for k, v in row.items()} for row in key]
    assert score_review(labelled("Ana"), labelled("Bob"), as_csv)["models"]
    wrong = [{k: str(v) for k, v in row.items()} for row in reversed_key]
    with pytest.raises(ValueError, match="different review pools"):
        score_review(labelled("Ana"), labelled("Bob"), wrong)


def test_fingerprint_survives_spreadsheet_whitespace_changes():
    from asshole_ai_detector.llm.comparison import response_fingerprint

    row = {"post_id": "p1", "status": "valid", "predicted_verdict": "NTA",
           "explanation": "Line one.\nLine two.", "limitations": "a | b"}
    edited = dict(row, explanation="Line one.\r\nLine two.  ")
    assert response_fingerprint(row) == response_fingerprint(edited)
    assert response_fingerprint(row) != response_fingerprint(dict(row, predicted_verdict="YTA"))


@pytest.mark.parametrize("who", ["annotator 1", "annotator 2", "adjudication"])
def test_duplicate_annotation_ids_are_rejected(who):
    first, second = sheet("Ana", ["yes"] * 4), sheet("Bob", ["yes"] * 4)
    adjudication = []
    if who == "annotator 1":
        first = first + first[:1]
    elif who == "annotator 2":
        second = second + second[:1]
    else:
        adjudication = [{"response_id": "R001", "adjudicated_label": "no"}] * 2
    with pytest.raises(ValueError, match="more than once"):
        score_review(first, second, KEY, adjudication)


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"generation.max_new_tokens": 16}, "generation"),
        ({"data.post_ids": [f"x{number}" for number in range(20)]}, "post_ids"),
        ({"prompt_sha256": "0" * 64}, "prompt_sha256"),
        ({"rewrite_max_new_tokens": 256}, "rewrite_max_new_tokens"),
        ({"data.evidence_post_ids": ["other"]}, "evidence_post_ids"),
        ({"warmup_stories": 0}, "warmup_stories"),
    ],
)
def test_timing_from_another_setup_is_rejected(monkeypatch, tmp_path, changes, field):
    """Two models timed under different stories, prompts or settings cannot be compared."""
    gemma = ("google/gemma-3-4b-it", "093f9f388b31de276ce2de164bdc2081324b9767")
    reference = timing_report(QWEN[1], "manifest-1")
    other = timing_report(gemma[1], "manifest-1", **changes)
    other["model"]["name"] = gemma[0]
    dirs = write_selection_inputs(tmp_path, [reference, other])
    with pytest.raises(ValueError, match=field):
        run_selection(monkeypatch, tmp_path, dirs)


def test_first_timing_must_match_the_configuration(monkeypatch, tmp_path):
    report = timing_report(QWEN[1], "manifest-1", **{"generation.max_new_tokens": 16})
    with pytest.raises(ValueError, match="generation settings"):
        run_selection(monkeypatch, tmp_path, write_selection_inputs(tmp_path, [report]))


@pytest.mark.parametrize("median", [-2.0, float("nan"), float("inf"), "20"])
def test_raw_latency_is_validated_before_adding_retrieval(monkeypatch, tmp_path, median):
    # -2 s + 3.8 s retrieval would look like a valid 1.8 s without this check.
    report = timing_report(QWEN[1], "manifest-1", **{"summary.four_calls_seconds.median": median})
    with pytest.raises((ValueError, TypeError), match="latency"):
        run_selection(monkeypatch, tmp_path, write_selection_inputs(tmp_path, [report]))


def test_timing_counts_must_be_consistent(monkeypatch, tmp_path):
    report = timing_report(QWEN[1], "manifest-1", **{"summary.stories": 19})
    with pytest.raises(ValueError, match="counts"):
        run_selection(monkeypatch, tmp_path, write_selection_inputs(tmp_path, [report]))
