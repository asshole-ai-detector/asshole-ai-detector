"""LLM-01 tests with a fake chat model: prompt, parsing, errors and run artifacts."""

import ast
import json
from pathlib import Path

import pytest
from pydantic import HttpUrl

from asshole_ai_detector.llm import prompts
from asshole_ai_detector.llm.baseline import (
    BaselineRecord,
    MalformedOutput,
    load_records,
    parse_response,
    run_baseline,
    run_case,
    select_development_sample,
    summarize,
    write_run,
)
from asshole_ai_detector.llm.client import Generation, GenerationSettings, ModelSpec
from asshole_ai_detector.schemas.case import AITACase, AITAComment, DerivedFields

REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SETTINGS = GenerationSettings()


def make_case(post_id: str, label: str = "NTA") -> AITACase:
    if label == "DISPUTED":
        verdicts = ["NTA", "NTA", "NTA", "YTA", "YTA"]
    else:
        other = "YTA" if label != "YTA" else "NTA"
        verdicts = [label, label, label, label, other]
    comments = [
        AITAComment(comment_id=f"{post_id}#{i}", rank=i, verdict=v, text=f"Opinion {i}")
        for i, v in enumerate(verdicts, start=1)
    ]
    return AITACase(
        post_id=post_id,
        title=f"AITA about {post_id}?",
        text=f"Story {post_id}. "
        + "We disagreed about chores and money for weeks. " * 8,
        url=HttpUrl(f"https://example.com/{post_id}"),
        valid_comments=comments,
        derived_fields=DerivedFields.from_comments(comments),
    )


def answer(verdict: str = "NTA", **extra) -> str:
    return json.dumps(
        {
            "verdict": verdict,
            "explanation": "Reasonable choice.",
            "limitations": [],
            **extra,
        }
    )


class FakeClient:
    """Returns scripted answers (or raises) and records every prompt."""

    def __init__(self, *outputs) -> None:
        self.outputs = list(outputs)
        self.calls: list[list[dict[str, str]]] = []
        self.spec = ModelSpec("fake/model", REVISION)

    def generate(self, messages, settings):
        self.calls.append(list(messages))
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return Generation(output, prompt_tokens=100, completion_tokens=20)

    def environment(self):
        return {"device": "fake"}


class FakeClock:
    """Each call advances by one second, so latency is predictable."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


# Prompt ------------------------------------------------------------------------


def test_prompt_contains_only_the_story_and_four_verdicts():
    messages = prompts.build_messages("AITA for X?", "the story text")

    assert [m["role"] for m in messages] == ["system", "user"]
    assert "AITA for X?" in messages[1]["content"]
    assert "the story text" in messages[1]["content"]
    for verdict in ("NTA", "YTA", "ESH", "NAH"):
        assert verdict in messages[0]["content"]
    assert "INFO" not in messages[0]["content"]


def test_prompt_fingerprint_is_stable_and_tracks_wording(monkeypatch):
    first = prompts.prompt_fingerprint()
    assert first == prompts.prompt_fingerprint()
    monkeypatch.setattr(prompts, "SYSTEM_PROMPT", prompts.SYSTEM_PROMPT + " ")
    assert prompts.prompt_fingerprint() != first


# Parsing -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        answer("YTA"),
        f"```json\n{answer('YTA')}\n```",
        f"Here is my answer: {answer('YTA')} Hope it helps.",
        answer("yta"),
        answer("YTA", confidence=0.9),  # Unknown keys are ignored.
    ],
)
def test_valid_answers_are_parsed(text):
    parsed = parse_response(text)
    assert parsed.verdict == "YTA"
    assert parsed.explanation == "Reasonable choice."


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("I think NTA.", "no_json"),
        ('{"verdict": "NTA", "explanation": }', "invalid_json"),
        ("[1, 2]", "no_json"),
        (answer("INFO"), "info_verdict"),
        (answer("MAYBE"), "invalid_verdict"),
        ('{"verdict": "NTA"}', "schema_error"),
        (
            '{"verdict": "NTA", "explanation": "x", "limitations": "none"}',
            "schema_error",
        ),
    ],
)
def test_malformed_answers_have_explicit_reasons(text, reason):
    with pytest.raises(MalformedOutput) as error:
        parse_response(text)
    assert error.value.reason == reason


# Running -----------------------------------------------------------------------


def test_valid_answer_on_first_attempt():
    client = FakeClient(answer("ESH"))
    record = run_case(make_case("a1"), client, SETTINGS, clock=FakeClock())

    assert (record.status, record.verdict, record.attempts) == ("valid", "ESH", 1)
    assert record.latency_seconds == 1.0
    assert record.raw_outputs == [answer("ESH")]


def test_malformed_answer_is_retried_once_then_reported():
    retried = run_case(make_case("a1"), FakeClient("oops", answer()), SETTINGS)
    failed = run_case(make_case("a1"), FakeClient("oops", answer("INFO")), SETTINGS)

    assert (retried.status, retried.attempts, retried.error) == ("valid", 2, None)
    assert (failed.status, failed.attempts, failed.error) == (
        "invalid",
        2,
        "info_verdict",
    )
    assert failed.verdict is None and len(failed.raw_outputs) == 2


def test_model_exception_is_recorded_without_stopping_the_run():
    client = FakeClient(RuntimeError("CUDA out of memory"), answer("NAH"))
    records = run_baseline([make_case("a1"), make_case("a2")], client, SETTINGS)

    assert records[0].status == "error"
    assert records[0].error == "generation_error: RuntimeError"
    assert records[1].status == "valid"


def test_run_keeps_order_and_reports_progress():
    seen = []
    records = run_baseline(
        [make_case("b"), make_case("a")],
        FakeClient(answer(), answer()),
        SETTINGS,
        on_record=seen.append,
    )
    assert [r.post_id for r in records] == ["b", "a"] == [r.post_id for r in seen]


def test_baseline_code_does_not_use_retrieval_classifier_or_agent_tools():
    package = Path(prompts.__file__).parent
    imported = set()
    for path in package.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
    forbidden = ("rag", "classifier", "mcp", "agent")
    assert not any(
        name.startswith(f"asshole_ai_detector.{part}")
        for name in imported
        for part in forbidden
    )


# Sample and settings -------------------------------------------------------------


def test_development_sample_is_fixed_and_balanced():
    development = [
        make_case(f"{label.lower()}{i}", label)
        for label in ("NTA", "YTA", "ESH", "NAH", "DISPUTED")
        for i in range(5)
    ]
    first = select_development_sample(development, per_label=2, seed=42)
    again = select_development_sample(list(reversed(development)), per_label=2, seed=42)

    assert [c.post_id for c in first] == [c.post_id for c in again]
    labels = [c.derived_fields.consensus_label for c in first]
    assert {label: labels.count(label) for label in set(labels)} == {
        "NTA": 2,
        "YTA": 2,
        "ESH": 2,
        "NAH": 2,
        "DISPUTED": 2,
    }


def test_settings_and_model_spec_are_validated():
    with pytest.raises(ValueError, match="only apply when do_sample"):
        GenerationSettings(temperature=0.7)
    with pytest.raises(ValueError, match="positive temperature"):
        GenerationSettings(do_sample=True)
    with pytest.raises(ValueError, match="pinned"):
        ModelSpec("Qwen/Qwen3-4B-Instruct-2507", "main")
    with pytest.raises(ValueError, match="quantization"):
        ModelSpec("fake/model", REVISION, quantization="4bit")
    assert GenerationSettings().to_dict()["do_sample"] is False


# Summary and artifacts -----------------------------------------------------------


def make_records() -> list[BaselineRecord]:
    return [
        BaselineRecord("p1", "NTA", "valid", verdict="NTA", latency_seconds=2.0),
        BaselineRecord("p2", "YTA", "valid", verdict="NTA", latency_seconds=4.0),
        BaselineRecord("p3", "DISPUTED", "valid", verdict="ESH", latency_seconds=6.0),
        BaselineRecord(
            "p4", "NAH", "invalid", error="no_json", attempts=2, latency_seconds=8.0
        ),
    ]


def test_summary_separates_failures_and_disputed_posts():
    summary = summarize(make_records())

    assert (summary["valid"], summary["valid_rate"]) == (3, 0.75)
    assert summary["failures"] == {"no_json": 1}
    assert summary["retried"] == 1
    agreement = summary["consensus_agreement"]
    assert (agreement["eligible"], agreement["agree"], agreement["rate"]) == (2, 1, 0.5)
    assert agreement["confusion"]["YTA"]["NTA"] == 1
    assert summary["disputed_predictions"] == {"ESH": 1}
    assert summary["latency_seconds"]["median"] == 5.0


def test_run_artifacts_round_trip_and_never_overwrite(tmp_path):
    records = make_records()
    summary = write_run(tmp_path / "run", {"prompt_version": "v1"}, records)

    assert load_records(tmp_path / "run") == records
    assert load_records(str(tmp_path / "run")) == records  # A plain string path works too.
    assert summarize(load_records(tmp_path / "run")) == summary
    saved = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert saved == summary
    with pytest.raises(FileExistsError):
        write_run(tmp_path / "run", {}, records)
