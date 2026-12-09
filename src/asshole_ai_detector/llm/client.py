"""Chat model clients for direct LLM calls (LLM-01, Milestone 2 Sections 5 and 6).

``ChatClient`` is the interface the baseline uses, so tests can use a fake model
and later model comparisons (LLM-02) can add other clients. The Transformers
client loads a model at a pinned revision and decodes greedily by default.
"""

import platform
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

_PINNED_REVISION = re.compile(r"[0-9a-f]{40}")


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
        if self.quantization != "none":
            # Only unquantized loading is implemented; record anything else explicitly.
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


class ChatClient(Protocol):
    """A chat model that turns messages into text."""

    spec: ModelSpec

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
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.name, revision=spec.revision, dtype=getattr(torch, spec.dtype)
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
        return {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "device": self.device,
            "gpu": gpu,
        }
