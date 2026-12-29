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
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from asshole_ai_detector.schemas import tools

from .services import BackendError, InvalidRequest, ServiceTimeout, ServiceUnavailable

logger = logging.getLogger(__name__)

# Set by the server for each tool call; read in worker threads for logs and
# remote request headers (asyncio.to_thread copies the context).
current_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_request_id", default="-"
)

Call = Callable[[BaseModel], BaseModel]
# A loader returns the blocking call and an optional cleanup function.
Loader = Callable[[], tuple[Call, Callable[[], None] | None]]


class _Expired(Exception):
    """A queued call reached its deadline before it could start."""


class BlockingBackend:
    """Run a blocking service in worker threads: one call at a time, with a timeout.

    The loader runs once in a background thread (``start``), so the MCP server
    can answer discovery while models load. A call made before loading finishes
    waits for it within the same timeout. A call whose deadline passes while it
    waits for the backend is never started afterwards. A call that is already
    running cannot be stopped inside the model: it finishes in the background
    and its result is discarded; later calls wait behind it within their own
    timeout. ``prepare`` turns a validated request into the one the backend
    receives (for example resolving retrieval parameters) and may raise
    ``InvalidRequest``.
    """

    def __init__(
        self,
        name: str,
        loader: Loader,
        *,
        timeout: float,
        prepare: Callable[[BaseModel], BaseModel] | None = None,
    ) -> None:
        if not timeout > 0:
            raise ValueError("timeout must be positive")
        self.name = name
        self.timeout = timeout
        self._loader = loader
        self._prepare = prepare
        self._call: Call | None = None
        self._cleanup: Callable[[], None] | None = None
        self._ready = threading.Event()
        self._state_lock = threading.Lock()  # guards started/closed/cleanup
        self._started = False
        self._closed = False
        self._call_lock = (
            threading.Lock()
        )  # models and indexes are not shared concurrently

    def start(self) -> None:
        with self._state_lock:
            if self._started or self._closed:
                return
            self._started = True
        threading.Thread(
            target=self._load, name=f"load-{self.name}", daemon=True
        ).start()

    def _load(self) -> None:
        try:
            call, cleanup = self._loader()
        except Exception as error:  # noqa: BLE001 -- reported as load_failed
            logger.error(
                "backend=%s category=load_failed error_type=%s",
                self.name,
                type(error).__name__,
            )
            self._ready.set()
            return
        with self._state_lock:
            closed = self._closed
            if not closed:
                self._call, self._cleanup = call, cleanup
        if closed and cleanup is not None:
            # The server shut down while this backend was loading.
            _run_cleanup(self.name, cleanup)
        elif not closed:
            logger.info("backend=%s status=ready", self.name)
        self._ready.set()

    def close(self, *, wait_seconds: float = 30.0) -> None:
        """Release backend resources once; later calls report ``closed``.

        Waits up to ``wait_seconds`` for a load in progress so its resources
        are released here; a load that finishes later releases them itself.
        """
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            started = self._started
        if started:
            self._ready.wait(wait_seconds)
        with self._state_lock:
            cleanup, self._cleanup, self._call = self._cleanup, None, None
        if cleanup is not None:
            # Wait for a running call so an index is not closed under it.
            acquired = self._call_lock.acquire(timeout=wait_seconds)
            try:
                _run_cleanup(self.name, cleanup)
            finally:
                if acquired:
                    self._call_lock.release()

    async def __call__(self, request: BaseModel) -> BaseModel:
        if self._prepare is not None:
            request = self._prepare(request)  # may raise InvalidRequest
        self.start()
        deadline = time.monotonic() + self.timeout
        if self._closed:
            raise ServiceUnavailable("closed")
        if not self._ready.is_set():
            loaded = await asyncio.to_thread(self._ready.wait, self.timeout)
            if not loaded:
                raise ServiceUnavailable("loading")
        with self._state_lock:
            call = self._call
            closed = self._closed
        if closed:
            raise ServiceUnavailable("closed")
        if call is None:
            raise ServiceUnavailable("load_failed")
        abandoned = threading.Event()

        def run() -> BaseModel:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._call_lock.acquire(timeout=remaining):
                raise _Expired
            try:
                # Re-check after waiting in the queue: never start an expired call.
                if abandoned.is_set() or time.monotonic() >= deadline:
                    raise _Expired
                return call(request)
            finally:
                self._call_lock.release()

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(run), max(deadline - time.monotonic(), 0.001)
            )
        except (TimeoutError, _Expired):
            abandoned.set()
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


def _run_cleanup(name: str, cleanup: Callable[[], None]) -> None:
    try:
        cleanup()
    except Exception as error:  # noqa: BLE001 -- shutdown must continue
        logger.error(
            "backend=%s category=cleanup_failed error_type=%s",
            name,
            type(error).__name__,
        )


# Retrieval parameters -----------------------------------------------------------


def configured_retrieval_parameters(
    rag: Mapping[str, Any],
) -> tools.RetrievalParameters:
    """The server's retrieval defaults from the ``rag`` section of the config."""
    return tools.RetrievalParameters(
        dense_top_k=int(rag["dense_top_k"]),
        rerank_top_k=int(rag["rerank_top_k"]),
        evidence_top_k=int(rag["evidence_cases"]),
        reranker_threshold=float(rag["rerank_retry_threshold"]),
    )


def retrieval_preparer(
    configured: tools.RetrievalParameters,
) -> Callable[[BaseModel], BaseModel]:
    """Fill every retrieval parameter the caller did not set with the configured value.

    A partial override such as ``{"dense_top_k": 50}`` keeps the configured
    ``rerank_top_k`` and ``evidence_top_k`` instead of the schema defaults, and
    the backend (local or remote) always receives the complete parameters.
    Overrides that break ``dense >= rerank >= evidence`` once merged raise
    ``InvalidRequest``.
    """

    def prepare(request: BaseModel) -> BaseModel:
        if not isinstance(request, tools.RetrieveSimilarCasesInput):
            raise InvalidRequest
        explicit: dict[str, Any] = {}
        if "parameters" in request.model_fields_set:
            parameters = request.parameters
            explicit = parameters.model_dump(include=parameters.model_fields_set)
        try:
            resolved = tools.RetrievalParameters.model_validate(
                {**configured.model_dump(), **explicit}
            )
            return tools.RetrieveSimilarCasesInput.model_validate(
                {
                    **request.model_dump(exclude={"parameters"}),
                    "parameters": resolved.model_dump(),
                }
            )
        except ValidationError:
            raise InvalidRequest from None

    return prepare


# Local services -----------------------------------------------------------------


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


def local_retrieval_loader(
    prepared_dir: str | Path,
    index_root: str | Path,
    *,
    semantic_audit: str | Path | None = None,
    config_path: str | Path | None = None,
    device: str | None = None,
) -> Loader:
    """RAG-02 index (verified by ``open_index``), RAG-01 embedder, Qwen3 reranker.

    Requests reach the service with complete parameters (``retrieval_preparer``).
    """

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
        return service.retrieve_similar_cases, stack.close

    return load


# Remote inference adapter (ARCH-02 Section 8) -----------------------------------

LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow redirects: they could carry the bearer token to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib then raises HTTPError for the 3xx response


_OPENER = urllib.request.build_opener(_NoRedirect)


def _post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> bytes:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with _OPENER.open(request, timeout=timeout) as response:
        return response.read()


def check_remote_url(base_url: str) -> str:
    """HTTPS only (plain HTTP just for a local test host), no credentials or query."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in LOCAL_HOSTS
    ):
        raise ValueError(
            "Remote inference URLs must use https (http only for localhost)"
        )
    if (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "Remote inference URLs need a host and no credentials, query or fragment"
        )
    return base_url.rstrip("/")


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

    The remote service answers with the tool's output contract as JSON.
    Redirects are refused, so the token only ever goes to the configured host.
    The token comes from the environment only and is never logged.
    """
    url = f"{check_remote_url(base_url)}/tools/{tool_name}"
    token = os.environ.get(token_env, "").strip()
    if not token:
        raise ValueError(
            f"Set {token_env} for the remote inference service (never commit it)"
        )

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
            error.close()
            # Status code only: the body may echo the request.
            logger.error(
                "backend=%s request_id=%s category=remote_http_error status=%d",
                tool_name,
                current_request_id.get(),
                error.code,
            )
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
