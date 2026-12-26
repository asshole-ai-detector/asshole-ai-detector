"""Backends behind the live MCP tools (MCP-02): local services or a remote adapter.

``classify_verdict`` delegates to the CLF-03 ``ClassifierService`` and
``retrieve_similar_cases`` to the RAG-06 ``RetrievalService``. Either can also
call an authenticated HTTPS inference service (ARCH-02 Section 8). Every backend
returns the same contract model, so the MCP success payload is identical
whatever runs behind it; a backend that cannot answer raises a structured
error and never produces a fallback verdict or evidence.

Heavy imports (torch, Chroma, model loading) happen only inside loaders, which
run in a background thread after the server starts.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from asshole_ai_detector.schemas import tools

from .services import BackendError, ServiceTimeout, ServiceUnavailable

logger = logging.getLogger(__name__)

# Set by the server for each tool call; read in worker threads for logs and
# remote request headers (asyncio.to_thread copies the context).
current_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_request_id", default="-"
)

Call = Callable[[BaseModel], BaseModel]
# A loader returns the blocking call and an optional cleanup function.
Loader = Callable[[], tuple[Call, Callable[[], None] | None]]


class BlockingBackend:
    """Run a blocking service in worker threads: one call at a time, with a timeout.

    The loader runs once in a background thread (``start``), so the MCP server
    can answer discovery while models load. A call made before loading finishes
    waits for it within the same timeout. A timed-out call cannot be stopped
    inside the model; the next call waits for it behind the lock and may time
    out too, which is reported, never hidden.
    """

    def __init__(self, name: str, loader: Loader, *, timeout: float) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.name = name
        self.timeout = timeout
        self._loader = loader
        self._call: Call | None = None
        self._close: Callable[[], None] | None = None
        self._ready = threading.Event()
        self._started = False
        self._start_lock = threading.Lock()
        self._call_lock = (
            threading.Lock()
        )  # models and indexes are not shared concurrently

    def start(self) -> None:
        with self._start_lock:
            if self._started:
                return
            self._started = True
        threading.Thread(
            target=self._load, name=f"load-{self.name}", daemon=True
        ).start()

    def _load(self) -> None:
        try:
            self._call, self._close = self._loader()
            logger.info("backend=%s status=ready", self.name)
        except Exception as error:  # noqa: BLE001 -- reported as load_failed
            logger.error(
                "backend=%s category=load_failed error_type=%s",
                self.name,
                type(error).__name__,
            )
        finally:
            self._ready.set()

    def close(self) -> None:
        if self._close is not None:
            try:
                self._close()
            finally:
                self._close = None

    async def __call__(self, request: BaseModel) -> BaseModel:
        self.start()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout
        if not self._ready.is_set():
            loaded = await asyncio.to_thread(self._ready.wait, self.timeout)
            if not loaded:
                raise ServiceUnavailable("loading")
        if self._call is None:
            raise ServiceUnavailable("load_failed")
        call = self._call

        def run() -> BaseModel:
            with self._call_lock:
                return call(request)

        remaining = max(deadline - loop.time(), 0.001)
        try:
            return await asyncio.wait_for(asyncio.to_thread(run), remaining)
        except TimeoutError:
            raise ServiceTimeout from None
        except (ServiceUnavailable, ServiceTimeout, BackendError):
            raise
        except Exception as error:  # noqa: BLE001 -- sanitized into BackendError
            # Exception text may contain the scenario: keep only its type.
            logger.error(
                "backend=%s request_id=%s category=backend_error error_type=%s",
                self.name,
                current_request_id.get(),
                type(error).__name__,
            )
            raise BackendError from None


# Local services ---------------------------------------------------------------


def local_classifier_loader(
    checkpoint_dir: str | Path, *, device: str | None = None
) -> Loader:
    """CLF-03 calibrated checkpoint; fails to load if it is not calibrated."""

    def load() -> tuple[Call, None]:
        from asshole_ai_detector.classifier.predict import load_classifier_service

        service = load_classifier_service(
            Path(checkpoint_dir), device=device, require_calibrated=True
        )
        return service.classify_verdict, None

    return load


def default_retrieval_parameters_to_config(service: Any) -> Call:
    """Call RAG-06 so that default tool parameters use the configured RAG values.

    ``RetrievalService`` applies its configuration when ``parameters`` is
    omitted. The MCP layer has already filled the schema defaults, so default
    parameters are dropped here; explicitly different values are kept.
    """

    def call(request: BaseModel) -> BaseModel:
        assert isinstance(request, tools.RetrieveSimilarCasesInput)
        if request.parameters == tools.RetrievalParameters():
            return service.retrieve_similar_cases(
                request.model_dump(exclude={"parameters"})
            )
        return service.retrieve_similar_cases(request)

    return call


def local_retrieval_loader(
    prepared_dir: str | Path,
    index_root: str | Path,
    *,
    semantic_audit: str | Path | None = None,
    config_path: str | Path | None = None,
    device: str | None = None,
) -> Loader:
    """RAG-02 index (verified by ``open_index``), RAG-01 embedder, Qwen3 reranker."""

    def load() -> tuple[Call, Callable[[], None]]:
        import yaml

        from asshole_ai_detector.data.pipeline import load_prepared
        from asshole_ai_detector.rag.embeddings import (
            DEFAULT_CONFIG_PATH,
            EmbeddingConfig,
            load_qwen3_embedder,
        )
        from asshole_ai_detector.rag.index import SamplingConfig, open_index
        from asshole_ai_detector.rag.latency import index_readiness, index_settings
        from asshole_ai_detector.rag.reranker import RerankerConfig, load_qwen3_reranker
        from asshole_ai_detector.rag.retrieval import RetrievalConfig, RetrievalService

        path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        rag = config["rag"]
        source = config["data_sources"]["aita"]
        embedding_config = EmbeddingConfig.from_mapping(rag)
        # Same sampling as scripts/build_index.py, so open_index finds that build.
        sampling = SamplingConfig(
            seed=config["project"]["seed"],
            max_per_top_verdict=rag["max_per_top_verdict"],
            max_posts=rag["index_max_posts"],
        )
        stack = ExitStack()
        try:
            opened = stack.enter_context(
                open_index(
                    Path(prepared_dir),
                    Path(index_root),
                    embedding_config=embedding_config,
                    sampling=sampling,
                    expected_source=(source["hf_dataset"], source["revision"]),
                    semantic_audit=Path(semantic_audit) if semantic_audit else None,
                )
            )
            settings = index_settings(
                opened.manifest,
                collection_metric=opened.collection.configuration_json["hnsw"]["space"],
                embedding_manifest=embedding_config.manifest(),
            )
            semantic_scan = load_prepared(Path(prepared_dir)).report[
                "semantic_near_duplicate_scan"
            ]
            readiness = index_readiness(semantic_scan, settings)
            logger.info(
                "backend=retrieve_similar_cases build_id=%s evaluation_safe=%s",
                settings["build_id"],
                readiness["evaluation_safe"],
            )
            service = RetrievalService(
                index=opened.collection,
                get_case=opened.get_case,
                score_pairs=load_qwen3_reranker(
                    RerankerConfig.from_mapping(rag), device=device
                ),
                embedder=load_qwen3_embedder(embedding_config, device=device),
                config=RetrievalConfig.from_mapping(rag),
            )
        except BaseException:
            stack.close()
            raise
        return default_retrieval_parameters_to_config(service), stack.close

    return load


# Remote inference adapter (ARCH-02 Section 8) ----------------------------------

LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


def _post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> bytes:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def remote_loader(
    base_url: str,
    tool_name: str,
    output_model: type[BaseModel],
    *,
    token_env: str,
    timeout: float,
    post: Callable[[str, bytes, dict[str, str], float], bytes] = _post,
) -> Loader:
    """POST the tool input to ``{base_url}/tools/{tool_name}`` with a bearer token.

    The remote service answers with the tool's output contract as JSON. HTTPS
    is required except for a local test host. The token comes from the
    environment only and is never logged.
    """
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in LOCAL_HOSTS
    ):
        raise ValueError(
            "Remote inference URLs must use https (http only for localhost)"
        )
    token = os.environ.get(token_env, "").strip()
    if not token:
        raise ValueError(
            f"Set {token_env} for the remote inference service (never commit it)"
        )
    url = f"{base_url.rstrip('/')}/tools/{tool_name}"

    def call(request: BaseModel) -> BaseModel:
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "X-Request-ID": current_request_id.get(),
        }
        body = json.dumps(request.model_dump(mode="json")).encode("utf-8")
        try:
            raw = post(url, body, headers, timeout)
        except urllib.error.HTTPError as error:
            if error.code in (502, 503, 504):
                raise ServiceUnavailable("remote_unreachable") from None
            raise BackendError from None
        except (urllib.error.URLError, OSError):
            raise ServiceUnavailable("remote_unreachable") from None
        try:
            return output_model.model_validate(json.loads(raw.decode("utf-8")))
        except ValueError:
            raise BackendError from None

    def load() -> tuple[Call, None]:
        return call, None

    return load
