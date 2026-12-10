"""Rough multi-call timing for SLM selection (LLM-03, Milestone 2 Sections 4.1 and 5).

Times the four generative calls of the planned agent on one story, in order:

1. neutralize the narrative;
2. alternative perspectives and a preliminary explanation (one JSON answer);
3. role-swapped version of the narrative (bias check);
4. revision of the explanation (optional in the agent; always run here).

These prompts are rough stand-ins written only to measure latency with
realistic input and output lengths. They are not the Week 11 agent prompts, and
their answers are not evaluated. Classification and retrieval are not run here;
their time is added separately (RAG-05 measured retrieval and reranking).
"""

import json
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from typing import Any

from asshole_ai_detector.llm.client import ChatClient, GenerationSettings
from asshole_ai_detector.schemas.case import AITACase

PROMPT_VERSION = "rough-pipeline-v1"
STEPS = ("neutralize", "perspectives", "role_swap", "revision")

NEUTRALIZE = """\
Rewrite the story below as a neutral, third-person account. Call the narrator \
"Person A" and the other main party "Person B". Keep every fact and event; remove \
emotional wording, insults and self-justification. Do not judge anyone. Output \
only the rewritten account."""

PERSPECTIVES = """\
You analyse an interpersonal conflict. You get a neutral account, a classifier \
verdict and short summaries of similar past cases. Answer with a single JSON \
object and nothing else:
{"perspectives": [{"party": "<who>", "view": "<1-2 sentences>"}, ...], \
"explanation": "<3-5 sentences explaining the verdict>"}"""

ROLE_SWAP = """\
Rewrite the neutral account below with the roles of Person A and Person B \
swapped: Person B now does what Person A did, and Person A what Person B did. \
Keep everything else the same. Output only the rewritten account."""

REVISION = """\
A bias check found that the explanation below may not treat both parties \
consistently. Using the role-swapped account, revise the explanation so the same \
behaviour gets the same judgment whoever does it. Answer with a single JSON \
object and nothing else: {"explanation": "<3-5 sentences>", "changes": "<1 sentence>"}"""

# Stand-in for the classifier output; no labels are used in this timing check.
CLASSIFIER_PLACEHOLDER = "Classifier verdict: not available in this timing check."

_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def prompt_fingerprint() -> str:
    """SHA-256 of all four rough prompts, recorded with every timing run."""
    text = f"{NEUTRALIZE}\n---\n{PERSPECTIVES}\n---\n{ROLE_SWAP}\n---\n{REVISION}\n---\n{CLASSIFIER_PLACEHOLDER}"
    return sha256(text.encode()).hexdigest()


def evidence_block(
    cases: Sequence[AITACase], *, comments_per_case: int, word_limit: int
) -> str:
    """Similar-case summaries with realistic length (Section 3.5, step 6).

    Built from other development stories (title plus up to ``comments_per_case``
    top comments of at most ``word_limit`` words), only to give step 2 a prompt
    as long as the real one. Retrieval is not run here.
    """
    blocks = []
    for number, case in enumerate(cases, start=1):
        lines = [f"Case {number}: {case.title}"]
        for comment in case.valid_comments[:comments_per_case]:
            words = comment.text.split()[:word_limit]
            lines.append(f"- {comment.verdict}: {' '.join(words)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(_CODE_FENCE.sub("", text.strip())), dict)
    except json.JSONDecodeError:
        return False


@dataclass
class StoryTiming:
    """Per-step latency and tokens for one story (answers stay private)."""

    post_id: str
    status: str = "ok"  # "ok" or "error"
    error: str | None = None
    seconds: dict[str, float] = field(default_factory=dict)
    completion_tokens: dict[str, int | None] = field(default_factory=dict)
    prompt_tokens: dict[str, int | None] = field(default_factory=dict)
    json_valid: dict[str, bool] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)

    @property
    def three_calls(self) -> float:
        return sum(self.seconds[step] for step in STEPS[:3])

    @property
    def four_calls(self) -> float:
        return sum(self.seconds[step] for step in STEPS)

    def to_dict(self, *, include_outputs: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_outputs:
            data.pop("outputs")
        if self.status == "ok":
            data["three_calls_seconds"] = round(self.three_calls, 3)
            data["four_calls_seconds"] = round(self.four_calls, 3)
        return data


def time_story(
    case: AITACase,
    client: ChatClient,
    settings: GenerationSettings,
    *,
    evidence: str,
    rewrite_max_new_tokens: int,
    clock: Callable[[], float] = time.perf_counter,
) -> StoryTiming:
    """Run the four calls in order; each step uses the previous step's output.

    The rewrite steps (neutralize, role swap) get ``rewrite_max_new_tokens``
    because they reproduce the whole story; JSON steps use ``settings``. A model
    error stops the story and is recorded, so one failure does not stop the run.
    """
    timing = StoryTiming(post_id=case.post_id)
    rewrite = replace(settings, max_new_tokens=rewrite_max_new_tokens)

    def call(step: str, system: str, user: str, step_settings: GenerationSettings) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        start = clock()
        try:
            generation = client.generate(messages, step_settings)
        finally:
            timing.seconds[step] = round(clock() - start, 3)
        timing.prompt_tokens[step] = generation.prompt_tokens
        timing.completion_tokens[step] = generation.completion_tokens
        timing.outputs[step] = generation.text
        return generation.text

    try:
        neutral = call(
            "neutralize", NEUTRALIZE, f"Title: {case.title}\n\nStory:\n{case.text}", rewrite
        )
        preliminary = call(
            "perspectives",
            PERSPECTIVES,
            f"Neutral account:\n{neutral}\n\n{CLASSIFIER_PLACEHOLDER}\n\n"
            f"Similar cases:\n{evidence}",
            settings,
        )
        swapped = call("role_swap", ROLE_SWAP, f"Neutral account:\n{neutral}", rewrite)
        revised = call(
            "revision",
            REVISION,
            f"Explanation:\n{preliminary}\n\nRole-swapped account:\n{swapped}",
            settings,
        )
    except Exception as error:  # noqa: BLE001 - recorded, never hidden
        timing.status, timing.error = "error", f"{type(error).__name__}: {str(error)[:200]}"
        return timing
    timing.json_valid = {
        "perspectives": _is_json_object(preliminary),
        "revision": _is_json_object(revised),
    }
    return timing


def percentile(values: Sequence[float], q: float) -> float:
    """Percentile with linear interpolation (NumPy's default), as in RAG-05."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_timings(timings: Sequence[StoryTiming]) -> dict[str, Any]:
    """Median / p95 / max per step and for 3 and 4 calls (successful stories only)."""

    def stats(values: list[float]) -> dict[str, float | None]:
        if not values:
            return {"median": None, "p95": None, "max": None}
        return {
            "median": round(percentile(values, 50), 3),
            "p95": round(percentile(values, 95), 3),
            "max": round(max(values), 3),
        }

    ok = [timing for timing in timings if timing.status == "ok"]
    return {
        "stories": len(timings),
        "successful": len(ok),
        "failed": len(timings) - len(ok),
        "errors": dict(sorted(Counter(t.error for t in timings if t.error).items())),
        "per_step_seconds": {step: stats([t.seconds[step] for t in ok]) for step in STEPS},
        "three_calls_seconds": stats([t.three_calls for t in ok]),
        "four_calls_seconds": stats([t.four_calls for t in ok]),
        "json_valid": {
            step: sum(t.json_valid.get(step, False) for t in ok)
            for step in ("perspectives", "revision")
        },
    }

