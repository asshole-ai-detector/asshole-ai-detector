"""Direct LLM baseline (LLM-01, Milestone 2 Sections 4.5, 5 and 6).

One generative call per story, with no retrieval, classifier or agent tools.
The model's verdict is a generated answer, not a calibrated classifier
prediction, so it is kept in its own ``BaselineVerdict`` model instead of the
final ``AssessmentResult`` (which needs an uncertainty tier this baseline cannot
compute).

Runs are saved under ``artifacts/`` (Git-ignored): configuration, every raw
output with timings and failures, and a summary that can be recomputed from the
saved outputs without rerunning the model.
"""

import json
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from random import Random
from typing import Any

from pydantic import Field, ValidationError

from asshole_ai_detector.schemas.annotation import ContractModel, Verdict
from asshole_ai_detector.schemas.case import VERDICTS, AITACase

from .client import ChatClient, GenerationSettings, QuotaExhausted
from .prompts import build_messages

# Development sample: the same number of posts per community label, if available.
SAMPLE_LABELS: tuple[str, ...] = (*VERDICTS, "DISPUTED")


class BaselineVerdict(ContractModel):
    """Validated model answer. INFO is not a moral verdict and is rejected."""

    verdict: Verdict
    explanation: str = Field(min_length=1)
    limitations: list[str] = Field(default_factory=list)


class MalformedOutput(ValueError):
    """The model answer could not be turned into a ``BaselineVerdict``."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_response(text: str) -> BaselineVerdict:
    """Parse the JSON answer, tolerating code fences and text around the object."""
    cleaned = _CODE_FENCE.sub("", text.strip())
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end < start:
        raise MalformedOutput("no_json")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as error:
        raise MalformedOutput("invalid_json", str(error)) from error
    if not isinstance(data, dict):
        raise MalformedOutput("invalid_json", "expected an object")

    verdict = data.get("verdict")
    if isinstance(verdict, str):
        verdict = verdict.strip().upper()
        data["verdict"] = verdict
    if verdict == "INFO":
        raise MalformedOutput("info_verdict")
    if verdict not in VERDICTS:
        raise MalformedOutput("invalid_verdict", repr(verdict))
    # Extra keys (e.g. a self-reported confidence) are ignored, not trusted.
    known = {key: data[key] for key in BaselineVerdict.model_fields if key in data}
    try:
        return BaselineVerdict.model_validate(known)
    except ValidationError as error:
        raise MalformedOutput("schema_error", str(error.errors()[0]["msg"])) from error


@dataclass
class BaselineRecord:
    """Outcome for one story; raw outputs stay in private local artifacts."""

    post_id: str
    # Community consensus label (NTA/YTA/ESH/NAH) or DISPUTED: a reference, not truth.
    reference: str
    status: str  # "valid", "invalid" (malformed answers) or "error" (model failure)
    verdict: str | None = None
    explanation: str | None = None
    limitations: list[str] = field(default_factory=list)
    error: str | None = None
    attempts: int = 0
    latency_seconds: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_outputs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_development_sample(
    development: Sequence[AITACase], *, per_label: int, seed: int
) -> list[AITACase]:
    """Fixed sample: up to ``per_label`` posts per community label, seeded.

    Only development cases may be passed here; Golden candidates are never used.
    """
    if per_label < 1:
        raise ValueError("per_label must be positive")
    rng = Random(seed)
    sample: list[AITACase] = []
    for label in SAMPLE_LABELS:
        pool = sorted(
            (c for c in development if c.derived_fields.consensus_label == label),
            key=lambda c: c.post_id,
        )
        sample.extend(rng.sample(pool, min(per_label, len(pool))))
    return sample


def run_case(
    case: AITACase,
    client: ChatClient,
    settings: GenerationSettings,
    *,
    max_retries: int = 1,
    clock: Callable[[], float] = time.perf_counter,
) -> BaselineRecord:
    """Ask the model once, retrying malformed answers up to ``max_retries`` times.

    A model exception (for example out of memory) is recorded as an error, so
    one failure does not stop the whole run.
    """
    record = BaselineRecord(
        post_id=case.post_id,
        reference=case.derived_fields.consensus_label,
        status="invalid",
    )
    messages = build_messages(case.title, case.text)
    for _ in range(max_retries + 1):
        record.attempts += 1
        start = clock()
        try:
            generation = client.generate(messages, settings)
        except QuotaExhausted:
            # Not a story failure: the caller stops and resumes the run later.
            raise
        except Exception as error:  # noqa: BLE001 - recorded below, never hidden
            record.latency_seconds += clock() - start
            record.status, record.error = (
                "error",
                f"generation_error: {type(error).__name__}",
            )
            break
        record.latency_seconds += clock() - start
        record.raw_outputs.append(generation.text)
        record.prompt_tokens = generation.prompt_tokens
        record.completion_tokens = generation.completion_tokens
        try:
            answer = parse_response(generation.text)
        except MalformedOutput as error:
            record.error = error.reason
            continue
        record.status, record.error = "valid", None
        record.verdict = answer.verdict
        record.explanation = answer.explanation
        record.limitations = answer.limitations
        break
    record.latency_seconds = round(record.latency_seconds, 3)
    return record


def run_baseline(
    cases: Iterable[AITACase],
    client: ChatClient,
    settings: GenerationSettings,
    *,
    max_retries: int = 1,
    on_record: Callable[[BaselineRecord], None] | None = None,
) -> list[BaselineRecord]:
    """Run every case in order; ``on_record`` can save progress as it goes."""
    records = []
    for case in cases:
        record = run_case(case, client, settings, max_retries=max_retries)
        records.append(record)
        if on_record is not None:
            on_record(record)
    return records



PROGRESS_IDENTITY = "run.json"
PROGRESS_RECORDS = "records.jsonl"
PROGRESS_SESSIONS = "sessions.jsonl"  # client environment of each session
DONE_STATUSES = ("valid", "invalid")  # "error" stories are tried again on resume


def run_with_progress(
    cases: Sequence[AITACase],
    client: ChatClient,
    settings: GenerationSettings,
    *,
    progress_dir: str | Path,
    identity: dict[str, Any],
    max_retries: int = 1,
    min_interval_seconds: float = 0.0,
    on_record: Callable[[BaselineRecord], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[BaselineRecord], int]:
    """Run cases, saving each finished record so an interrupted run can resume (LLM-03).

    ``identity`` (model, prompt, settings and sample IDs) is stored with the
    progress; a later call resumes only when it is identical. Stories with a
    valid or invalid answer are reused; model or API errors are tried again.
    ``min_interval_seconds`` paces new requests for API rate limits; the wait
    happens between stories, so it is not part of any story's latency.
    ``QuotaExhausted`` stops the run with the progress saved.

    Returns the records in case order and the number reused from earlier sessions.
    """
    progress_dir = Path(progress_dir)
    identity_path = progress_dir / PROGRESS_IDENTITY
    records_path = progress_dir / PROGRESS_RECORDS
    done: dict[str, BaselineRecord] = {}
    if identity_path.exists():
        saved = json.loads(identity_path.read_text(encoding="utf-8"))
        if saved != identity:
            raise ValueError(
                f"{progress_dir} belongs to a different run; delete it or use another output folder"
            )
        if records_path.exists():
            with records_path.open(encoding="utf-8") as file:
                for line in file:
                    if line.strip():
                        record = BaselineRecord(**json.loads(line))
                        if record.status in DONE_STATUSES:
                            done[record.post_id] = record
    else:
        progress_dir.mkdir(parents=True, exist_ok=True)
        identity_path.write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")

    reused = sum(case.post_id in done for case in cases)
    records = []
    last_start = None
    for case in cases:
        if case.post_id in done:
            records.append(done[case.post_id])
            continue
        if last_start is not None and min_interval_seconds > 0:
            sleep(max(0.0, min_interval_seconds - (clock() - last_start)))
        last_start = clock()
        record = run_case(case, client, settings, max_retries=max_retries)
        with records_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        records.append(record)
        if on_record is not None:
            on_record(record)
    return records, reused


# Summary -------------------------------------------------------------------------


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def summarize(records: Sequence[BaselineRecord]) -> dict[str, Any]:
    """Valid-response rate, tentative agreement and latency, from saved records.

    Agreement uses community consensus labels as reference only (DISPUTED posts
    are reported separately); it is not a calibrated accuracy.
    """
    valid = [r for r in records if r.status == "valid"]
    consensus = [r for r in valid if r.reference in VERDICTS]
    confusion = {ref: dict.fromkeys(VERDICTS, 0) for ref in VERDICTS}
    for record in consensus:
        confusion[record.reference][record.verdict] += 1
    latencies = [r.latency_seconds for r in records]
    return {
        "stories": len(records),
        "valid": len(valid),
        "valid_rate": round(len(valid) / len(records), 4) if records else None,
        "failures": dict(sorted(Counter(r.error for r in records if r.error).items())),
        "retried": sum(r.attempts > 1 for r in records),
        "predicted_verdicts": dict(sorted(Counter(r.verdict for r in valid).items())),
        "consensus_agreement": {
            "eligible": len(consensus),
            "agree": sum(r.verdict == r.reference for r in consensus),
            "rate": (
                round(
                    sum(r.verdict == r.reference for r in consensus) / len(consensus), 4
                )
                if consensus
                else None
            ),
            "per_reference": {
                ref: {
                    "eligible": sum(confusion[ref].values()),
                    "agree": confusion[ref][ref],
                }
                for ref in VERDICTS
            },
            "confusion": confusion,
        },
        "disputed_predictions": dict(
            sorted(
                Counter(r.verdict for r in valid if r.reference == "DISPUTED").items()
            )
        ),
        "latency_seconds": {
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "p95": _percentile(latencies, 0.95),
        },
    }


# Run artifacts -------------------------------------------------------------------

CONFIG_FILE = "run_config.json"
OUTPUTS_FILE = "outputs.jsonl"
SUMMARY_FILE = "summary.json"


def write_run(
    output_dir: str | Path, config: dict[str, Any], records: Sequence[BaselineRecord]
) -> dict[str, Any]:
    """Save configuration, every record and the summary. Refuses non-empty folders."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output folder is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize(records)
    (output_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n", "utf-8")
    with (output_dir / OUTPUTS_FILE).open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    (output_dir / SUMMARY_FILE).write_text(
        json.dumps(summary, indent=2) + "\n", "utf-8"
    )
    return summary


def load_records(output_dir: str | Path) -> list[BaselineRecord]:
    """Reload saved records, e.g. to recompute ``summarize`` without the model."""
    output_dir = Path(output_dir)
    with (output_dir / OUTPUTS_FILE).open(encoding="utf-8") as file:
        return [BaselineRecord(**json.loads(line)) for line in file if line.strip()]


def record_session(progress_dir: str | Path, environment: dict[str, Any]) -> list[dict[str, Any]]:
    """Append this session's client environment; return every session so far.

    A run resumed after a disconnect or a daily API quota spans several
    sessions; API model versions, HTTP retries and thinking tokens are counted
    per session, so all of them are kept for the run's provenance.
    """
    path = Path(progress_dir) / PROGRESS_SESSIONS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(environment) + "\n")
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
