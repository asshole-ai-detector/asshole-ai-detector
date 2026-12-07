"""UI-02 adapter for the LLM-01 *direct* baseline.

This produces BaselineVerdict, deliberately not the agent's AssessmentResult.
It does not use retrieval, a classifier, MCP, or any persistent story storage.
"""

import os
import time
from pathlib import Path
from threading import Lock

import yaml

from asshole_ai_detector.llm.baseline import (
    BaselineVerdict,
    MalformedOutput,
    parse_response,
)
from asshole_ai_detector.llm.client import (
    ChatClient,
    GenerationSettings,
    ModelSpec,
    TransformersChatClient,
)
from asshole_ai_detector.llm.prompts import PROMPT_VERSION, build_messages

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"
MAX_SCENARIO_CHARS = 12_000


class BaselineUIError(Exception):
    """Safe user-facing error; does not embed prompts or model responses."""


class InvalidScenario(BaselineUIError):
    """The submitted scenario cannot be assessed."""


class BaselineUnavailable(BaselineUIError):
    """The live model is unavailable in this runtime."""


class BaselineTimedOut(BaselineUIError):
    """The inference client timed out or exceeded the response-time budget."""


class BaselineInvalidResponse(BaselineUIError):
    """No schema-valid verdict was produced after the bounded retries."""


def validate_scenario(scenario: str) -> str:
    """Reject empty and excessively long input without echoing private text."""
    cleaned = scenario.strip()
    if not cleaned:
        raise InvalidScenario("Please describe the conflict before submitting.")
    if len(cleaned) > MAX_SCENARIO_CHARS:
        raise InvalidScenario(
            f"The scenario is too long (maximum {MAX_SCENARIO_CHARS:,} characters)."
        )
    return cleaned


class BaselineAssessmentBackend:
    """Generate and validate a preliminary direct-baseline response.

    This is injectable: tests can supply a tiny fake ChatClient without GPUs.
    A shared instance uses a lock to avoid concurrent access to one model.
    """

    def __init__(
        self,
        client: ChatClient,
        settings: GenerationSettings,
        *,
        max_retries: int = 1,
        timeout_seconds: float = 60.0,
    ) -> None:
        if max_retries < 0 or timeout_seconds <= 0:
            raise ValueError("Invalid baseline UI limits")
        self._client = client
        self._settings = settings
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds
        self._lock = Lock()

    def assess(self, scenario: str) -> BaselineVerdict:
        """Return a real generated verdict, never synthetic fields.

        Client TimeoutError is handled. The elapsed-time budget is checked
        *after* a synchronous inference: local Transformers cannot safely be
        interrupted mid-generation by a Streamlit thread timeout.
        """
        story = validate_scenario(scenario)
        messages = build_messages("User-submitted conflict", story)
        started = time.monotonic()
        with self._lock:
            for _ in range(self._max_retries + 1):
                if time.monotonic() - started > self._timeout_seconds:
                    raise BaselineTimedOut(
                        "The baseline took too long. You can retry or use mock mode."
                    )
                try:
                    generation = self._client.generate(messages, self._settings)
                except TimeoutError as error:
                    raise BaselineTimedOut(
                        "The baseline request timed out. You can retry or use mock mode."
                    ) from error
                except Exception as error:
                    # Intentionally do not expose exception text: providers may
                    # include portions of the private prompt in error messages.
                    raise BaselineUnavailable(
                        "The baseline could not generate a response. "
                        "Check the model runtime or use mock mode."
                    ) from error
                if time.monotonic() - started > self._timeout_seconds:
                    raise BaselineTimedOut(
                        "The baseline took too long. You can retry or use mock mode."
                    )
                try:
                    return parse_response(generation.text)
                except MalformedOutput:
                    continue
        raise BaselineInvalidResponse(
            "The baseline returned an invalid response. Please retry."
        )


def build_local_baseline_backend(
    config_path: Path = CONFIG_PATH,
) -> BaselineAssessmentBackend:
    """Load the pinned LLM-01 model on a CUDA host, only when requested.

    No model is downloaded when Streamlit runs in mock mode. UI-only installs
    work without torch/transformers; those are imported lazily here.
    """
    try:
        import torch
    except ImportError as error:
        raise BaselineUnavailable(
            "Install the LLM dependencies: uv sync --group ui --group llm."
        ) from error
    if not torch.cuda.is_available():
        raise BaselineUnavailable(
            "The direct baseline needs a CUDA GPU in the same runtime as Streamlit "
            "(for example a Colab T4). Mock mode is still available."
        )

    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        options = config["llm"]["direct_baseline"]
        if options["prompt_version"] != PROMPT_VERSION:
            raise ValueError("Prompt version mismatch")
        spec = ModelSpec(
            name=options["model"],
            revision=options["revision"],
            dtype=options["dtype"],
            quantization=options["quantization"],
        )
        settings = GenerationSettings(
            max_new_tokens=options["max_new_tokens"],
            do_sample=options["do_sample"],
            seed=options["seed"],
        )
        retries = int(options["max_retries"])
        timeout = float(os.environ.get("AITA_UI_TIMEOUT_SECONDS", "60"))
        if retries < 0 or timeout <= 0:
            raise ValueError("Invalid limits")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise BaselineUnavailable(
            "The baseline configuration is invalid or unavailable."
        ) from error
    try:
        client = TransformersChatClient(spec, device="cuda")
    except Exception as error:
        raise BaselineUnavailable(
            "Could not load the pinned baseline model. Check GPU memory, model "
            "dependencies and network access, or use mock mode."
        ) from error
    return BaselineAssessmentBackend(
        client, settings, max_retries=retries, timeout_seconds=timeout
    )
