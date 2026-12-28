"""Chat model clients for direct LLM calls (LLM-01, Milestone 2 Sections 5 and 6).

``ChatClient`` is the interface the baseline uses, so tests can use a fake model
and later model comparisons (LLM-02) can add other clients. The Transformers
client loads a model at a pinned revision and decodes greedily by default.
LLM-03 adds 4-bit loading (the first step of the Section 5 latency mitigation
ladder) and a Gemini API client for the external API baseline.
"""

import json
import os
import platform
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

_PINNED_REVISION = re.compile(r"[0-9a-f]{40}")
# "none" loads the weights in ``dtype``; "bnb-4bit" uses bitsandbytes NF4 4-bit
# weights with ``dtype`` compute (needs ``pip install bitsandbytes``).
QUANTIZATIONS = ("none", "bnb-4bit")


@dataclass(frozen=True)
class ModelSpec:
    """Which model runs and how it is loaded."""

    name: str
    revision: str
    dtype: str = "float16"
    quantization: str = "none"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Model name must not be empty")
        if not _PINNED_REVISION.fullmatch(self.revision):
            raise ValueError("Use a pinned 40-character model revision")
        if self.dtype not in ("float16", "bfloat16", "float32"):
            raise ValueError(f"Unsupported dtype: {self.dtype}")
        if self.quantization not in QUANTIZATIONS:
            raise ValueError(f"Unsupported quantization: {self.quantization}")


@dataclass(frozen=True)
class GenerationSettings:
    """Decoding settings, recorded with every run.

    Greedy decoding (``do_sample=False``) is the default so repeated runs on the
    same hardware give the same output.
    """

    max_new_tokens: int = 512
    do_sample: bool = False
    temperature: float | None = None
    top_p: float | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if not self.do_sample and (
            self.temperature is not None or self.top_p is not None
        ):
            raise ValueError("temperature/top_p only apply when do_sample is true")
        if self.do_sample and not (self.temperature and self.temperature > 0):
            raise ValueError("Sampling needs a positive temperature")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Generation:
    """Raw model text plus token counts (None when the client cannot tell)."""

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class ApiModelSpec:
    """An external API model (LLM-03 API baseline).

    API models have no downloadable revision; the exact version string the API
    reports is recorded by the client for every run instead.
    """

    name: str
    provider: str = "gemini-api"
    thinking_level: str | None = "minimal"  # same as llm.comparison.api_baseline
    max_output_tokens: int = 8192

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Model name must not be empty")
        if self.provider != "gemini-api":
            raise ValueError(f"Unsupported API provider: {self.provider}")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")


class ChatClient(Protocol):
    """A chat model that turns messages into text."""

    spec: ModelSpec | ApiModelSpec

    def generate(
        self, messages: Sequence[dict[str, str]], settings: GenerationSettings
    ) -> Generation: ...

    def environment(self) -> dict[str, Any]: ...


class TransformersChatClient:
    """Local Hugging Face model (Colab or a GPU machine); needs ``--group llm``."""

    def __init__(self, spec: ModelSpec, *, device: str | None = None) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise ImportError(
                "The direct baseline needs the 'llm' dependency group: uv sync --group llm"
            ) from error

        self.spec = spec
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            spec.name, revision=spec.revision
        )
        dtype = getattr(torch, spec.dtype)
        if spec.quantization == "bnb-4bit":
            from transformers import BitsAndBytesConfig

            if not self.device.startswith("cuda"):
                raise ValueError("4-bit loading needs a CUDA GPU")
            self.model = AutoModelForCausalLM.from_pretrained(
                spec.name,
                revision=spec.revision,
                dtype=dtype,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                ),
                device_map={"": self.device},
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                spec.name, revision=spec.revision, dtype=dtype
            ).to(self.device)
        self.model.eval()

    def generate(
        self, messages: Sequence[dict[str, str]], settings: GenerationSettings
    ) -> Generation:
        torch = self._torch
        torch.manual_seed(settings.seed)
        prompt = self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        options: dict[str, Any] = {
            "max_new_tokens": settings.max_new_tokens,
            "do_sample": settings.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        if settings.do_sample:
            options.update(temperature=settings.temperature, top_p=settings.top_p)
        else:
            # The model's own generation_config samples; switch those off explicitly.
            options.update(temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **options)
        prompt_length = inputs["input_ids"].shape[1]
        new_tokens = output[0, prompt_length:]
        return Generation(
            text=self.tokenizer.decode(new_tokens, skip_special_tokens=True),
            prompt_tokens=int(prompt_length),
            completion_tokens=int(new_tokens.shape[0]),
        )

    def environment(self) -> dict[str, Any]:
        import transformers

        torch = self._torch
        gpu = torch.cuda.get_device_name(0) if self.device.startswith("cuda") else None
        peak = (
            round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if self.device.startswith("cuda")
            else None
        )
        return {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": self.device,
            "gpu": gpu,
            "peak_gpu_memory_mb": peak,
        }


# External API baseline -------------------------------------------------------------

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
_RETRY_STATUS = (429, 500, 503)
REQUEST_TIMEOUT_SECONDS = 300  # thinking requests can take minutes on the free tier
MAX_RETRY_WAIT_SECONDS = 120.0


class ApiError(RuntimeError):
    """An API request failed; the class name shows the kind of failure in run logs."""


class RateLimitError(ApiError):
    """HTTP 429 that did not clear after the allowed retries."""


class ServerError(ApiError):
    """HTTP 5xx that did not clear after the allowed retries."""


class RequestError(ApiError):
    """Any other HTTP error (bad request, key or model not allowed, ...)."""


class QuotaExhausted(ApiError):
    """A daily quota is used up: stop the run and resume it later.

    Raised immediately (no retries), and never recorded as a story failure.
    """


def _post_json(url: str, body: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def _error_details(error: urllib.error.HTTPError) -> tuple[float | None, bool]:
    """Suggested wait in seconds and whether a per-day quota is exhausted.

    Uses the Retry-After header or the ``retryDelay`` (for example "37s") and
    quota IDs in Google's error body. Unknown formats give (None, False).
    """
    wait = None
    header = error.headers.get("Retry-After") if error.headers else None
    if header and str(header).strip().isdigit():
        wait = float(header)
    try:
        payload = json.loads(error.read().decode("utf-8"))
    except (OSError, ValueError, AttributeError):
        return wait, False
    details = (payload.get("error") or {}).get("details") or []
    per_day = False
    for detail in details:
        delay = str(detail.get("retryDelay", ""))
        if wait is None and re.fullmatch(r"\d+(\.\d+)?s", delay):
            wait = float(delay[:-1])
        for violation in detail.get("violations") or []:
            if "PerDay" in str(violation.get("quotaId", "")):
                per_day = True
    return wait, per_day


class GeminiChatClient:
    """Gemini API (generateContent) with the same messages as the local models.

    The key is read from an environment variable (a Colab secret), never from
    the configuration or the command line. Temperature 0 approximates greedy
    decoding. Rate-limit and server errors are retried with backoff; the wait is
    part of the measured latency, so API latency is not comparable to local GPU
    latency. Every model version the API reports is recorded.
    """

    def __init__(
        self,
        spec: ApiModelSpec,
        *,
        api_key_env: str = "GEMINI_API_KEY",
        max_attempts: int = 8,
        post: Callable[[str, dict[str, Any], dict[str, str]], dict[str, Any]] = _post_json,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise ValueError(f"Set the {api_key_env} environment variable (never commit keys)")
        self.spec = spec
        self._key = key
        self._post = post
        self._sleep = sleep
        self.max_attempts = max_attempts
        self.model_versions: set[str] = set()
        self.http_retries = 0
        self.thought_tokens = 0

    def _body(
        self, messages: Sequence[dict[str, str]], settings: GenerationSettings
    ) -> dict[str, Any]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {
                "role": "model" if message["role"] == "assistant" else "user",
                "parts": [{"text": message["content"]}],
            }
            for message in messages
            if message["role"] != "system"
        ]
        config: dict[str, Any] = {
            # Thinking tokens count toward this limit, so it is larger than the
            # local models' max_new_tokens; the answer itself is still short JSON.
            "maxOutputTokens": self.spec.max_output_tokens,
            "temperature": settings.temperature if settings.do_sample else 0.0,
        }
        if settings.do_sample and settings.top_p is not None:
            config["topP"] = settings.top_p
        if self.spec.thinking_level is not None:
            config["thinkingConfig"] = {"thinkingLevel": self.spec.thinking_level}
        body: dict[str, Any] = {"contents": contents, "generationConfig": config}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    def generate(
        self, messages: Sequence[dict[str, str]], settings: GenerationSettings
    ) -> Generation:
        url = GEMINI_URL.format(model=self.spec.name)
        body = self._body(messages, settings)
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self._post(url, body, {"x-goog-api-key": self._key})
                break
            except urllib.error.HTTPError as error:
                # Messages never contain the key (it is sent in a header).
                wait, per_day = _error_details(error)
                if error.code == 429 and per_day:
                    raise QuotaExhausted("Gemini API daily quota exhausted (HTTP 429)") from None
                if error.code not in _RETRY_STATUS:
                    raise RequestError(f"Gemini API HTTP {error.code}") from None
                if attempt == self.max_attempts:
                    kind = RateLimitError if error.code == 429 else ServerError
                    raise kind(f"Gemini API HTTP {error.code} after {attempt} attempts") from None
                self.http_retries += 1
                # Wait as long as the API asks (per-minute limits), else back off.
                self._sleep(min(MAX_RETRY_WAIT_SECONDS, wait or 2.0**attempt))
        version = response.get("modelVersion")
        if version:
            self.model_versions.add(str(version))
        candidates = response.get("candidates") or []
        if not candidates:
            raise ApiError("Gemini API returned no candidates")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(
            part.get("text", "") for part in parts if not part.get("thought", False)
        )
        if not text:
            reason = candidates[0].get("finishReason", "unknown")
            raise ApiError(f"Gemini API returned no text (finishReason={reason})")
        usage = response.get("usageMetadata") or {}
        self.thought_tokens += int(usage.get("thoughtsTokenCount") or 0)
        return Generation(
            text=text,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
        )

    def environment(self) -> dict[str, Any]:
        return {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": "external_api",
            "provider": self.spec.provider,
            "api_model_versions": sorted(self.model_versions),
            "http_retries": self.http_retries,
            "thought_tokens_total": self.thought_tokens,
        }
