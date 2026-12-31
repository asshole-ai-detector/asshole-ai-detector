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
import http.client
import json
import logging
import math
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from contextlib import ExitStack, suppress
from enum import Enum, auto
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from asshole_ai_detector.schemas import tools

from .services import BackendError, InputResolver, ServiceTimeout, ServiceUnavailable

logger = logging.getLogger(__name__)

# Set by the server for each tool call; read in worker threads for logs and
# remote request headers (submission copies the context).
current_request_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_request_id", default="-"
)
# Monotonic deadline of the call running in this worker thread (None outside a
# BlockingBackend call); bounds remote socket I/O.
current_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "current_deadline", default=None
)

Call = Callable[[BaseModel], BaseModel]
# A loader returns the blocking call and an optional cleanup function.
Loader = Callable[[], tuple[Call, Callable[[], None] | None]]


class _Expired(Exception):
    """The call's deadline passed before it could start."""


def _notify(waiter: asyncio.Future[None]) -> bool:
    """Schedule a wakeup on the waiter's own loop, unless it has closed."""

    def wake() -> None:
        if not waiter.done():
            waiter.set_result(None)

    loop = waiter.get_loop()
    try:
        loop.call_soon_threadsafe(wake)
    except RuntimeError:
        if not loop.is_closed():
            raise
        return False
    return True


class _Phase(Enum):
    QUEUED = auto()
    SUBMITTED = auto()
    RUNNING = auto()
    ABANDONED = auto()
    COMPLETED = auto()


class _Ticket(asyncio.Future[None]):
    """Loop-local turn notification with ownership guarded by the backend lock."""

    def __init__(self, backend: BlockingBackend, deadline: float) -> None:
        super().__init__()
        self.backend = backend
        self.deadline = deadline
        self.phase = _Phase.QUEUED

    def expired(self) -> bool:
        return self.get_loop().is_closed() or time.monotonic() >= self.deadline

    def cancel(self, msg=None) -> bool:
        # Task.cancel() calls this even during handoff, before the task resumes.
        self.backend._abandon(self)
        return super().cancel(msg)


class _CallResult(asyncio.Future[BaseModel]):
    """Continue synchronous cancellation after the caller stops awaiting its turn."""

    def __init__(self, ticket: _Ticket) -> None:
        super().__init__()
        self.ticket = ticket

    def cancel(self, msg=None) -> bool:
        self.ticket.backend._abandon(self.ticket)
        return super().cancel(msg)


class BlockingBackend:
    """Run a blocking service in worker threads: one call at a time, with a timeout.

    The loader runs once in a background thread (``start``), so the MCP server
    can answer discovery while models load. A call made before loading finishes
    waits for it within the same timeout. A call whose deadline passes while it
    waits for the backend is never started afterwards. A call that is already
    running cannot be stopped inside the model: it finishes in the background
    and its result is discarded; later calls wait behind it within their own
    timeout.

    ``resolve_input`` is not used here: ``registry_for`` passes it to the
    registry, which applies it to the arguments before validation.
    """

    def __init__(
        self,
        name: str,
        loader: Loader,
        *,
        timeout: float,
        resolve_input: InputResolver | None = None,
    ) -> None:
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int | float)
            or not (math.isfinite(timeout) and timeout > 0)
        ):
            raise ValueError("timeout must be a positive number")
        self.name = name
        self.timeout = float(timeout)
        self.resolve_input = resolve_input
        self._loader = loader
        self._call: Call | None = None
        self._cleanup: Callable[[], None] | None = None
        # Cleanup that close() could not run because a call still held the
        # backend; the call runs it when it finishes.
        self._pending_cleanup: Callable[[], None] | None = None
        # The loader signals synchronous close() and callers on any event loop.
        self._ready: Future[None] = Future()
        self._load_waiters: set[asyncio.Future[None]] = set()
        self._state_lock = threading.Lock()  # guards lifecycle and both queues
        self._started = False
        self._closed = False
        # The head owns admission. Futures are only wakeups, never shared awaits.
        self._queue: deque[_Ticket] = deque()
        self._call_lock = threading.Lock()  # worker ownership vs synchronous close()

    def start(self) -> None:
        with self._state_lock:
            if self._started or self._closed:
                return
            # Only a successfully launched loader can signal _ready to close().
            threading.Thread(
                target=self._load, name=f"load-{self.name}", daemon=True
            ).start()
            self._started = True

    def _load(self) -> None:
        try:
            call, cleanup = self._loader()
        except Exception as error:  # noqa: BLE001 -- reported as load_failed
            # Loading never sees request data, so the message is safe to log and
            # is needed to fix the configuration (path, missing GPU, ...).
            logger.error(
                "backend=%s category=load_failed error_type=%s detail=%s",
                self.name,
                type(error).__name__,
                error,
            )
            self._finish_load()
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
        self._finish_load()

    def _finish_load(self) -> None:
        with self._state_lock:
            self._ready.set_result(None)
            waiters, self._load_waiters = self._load_waiters, set()
        for waiter in waiters:
            _notify(waiter)

    async def _wait_ready(self) -> None:
        # A cancelled/expired call drops its own notification immediately.
        # The shared readiness future never holds a reference to a caller's loop.
        with self._state_lock:
            if self._ready.done():
                return
            waiter = asyncio.get_running_loop().create_future()
            self._load_waiters.add(waiter)
        try:
            await waiter
        finally:
            with self._state_lock:
                self._load_waiters.discard(waiter)

    def close(self, *, wait_seconds: float = 30.0) -> None:
        """Release backend resources once; later calls report ``closed``.

        Waits up to ``wait_seconds`` for a load in progress (a load that
        finishes later releases its resources itself) and for a running call.
        Resources are never released under a running call: if the call outlasts
        the wait, it releases them itself when it finishes.
        """
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            started = self._started
        if started:
            with suppress(TimeoutError):
                self._ready.result(timeout=wait_seconds)
        with self._state_lock:
            cleanup, self._cleanup, self._call = self._cleanup, None, None
        if cleanup is None:
            return
        if self._call_lock.acquire(timeout=wait_seconds):
            try:
                _run_cleanup(self.name, cleanup)
            finally:
                self._call_lock.release()
            return
        # Hand the cleanup to the running call. Under the state lock: either the
        # backend became free (clean up now) or its holder will see the pending
        # cleanup when it releases the backend (see ``_release``).
        with self._state_lock:
            acquired = self._call_lock.acquire(blocking=False)
            if not acquired:
                self._pending_cleanup = cleanup
        if acquired:
            try:
                _run_cleanup(self.name, cleanup)
            finally:
                self._call_lock.release()
        else:
            logger.warning(
                "backend=%s status=cleanup_deferred reason=call_still_running",
                self.name,
            )

    def _release(self) -> None:
        """Release the backend, first running a cleanup deferred by ``close``."""
        with self._state_lock:
            cleanup, self._pending_cleanup = self._pending_cleanup, None
            if cleanup is None:
                self._call_lock.release()
                return
        try:
            _run_cleanup(self.name, cleanup)
        finally:
            self._call_lock.release()

    def _advance_locked(self) -> None:
        """Skip dead or expired turns, waking only the next eligible caller."""
        while self._queue:
            head = self._queue[0]
            if head.phase is _Phase.RUNNING:
                return
            if not head.expired() and (head.phase is _Phase.SUBMITTED or _notify(head)):
                return
            head.phase = _Phase.ABANDONED
            self._queue.popleft()

    def _retire_locked(self, ticket: _Ticket, phase: _Phase) -> None:
        """Only the current head can pass its turn to the next request."""
        ticket.phase = phase
        head = self._queue[0] is ticket
        self._queue.remove(ticket)
        if head:
            self._advance_locked()

    def _abandon(self, ticket: _Ticket) -> None:
        """Only unclaimed work can be withdrawn. A running worker releases itself."""
        with self._state_lock:
            if ticket.phase in (_Phase.QUEUED, _Phase.SUBMITTED):
                self._retire_locked(ticket, _Phase.ABANDONED)

    async def _wait_turn(self, ticket: _Ticket) -> None:
        """Watch predecessor deadlines on this caller's loop, even if theirs stop."""
        loop = asyncio.get_running_loop()
        timer: asyncio.TimerHandle | None = None

        def check_deadlines() -> None:
            nonlocal timer
            with self._state_lock:
                if ticket.phase is not _Phase.QUEUED:
                    return
                now = time.monotonic()
                if self._queue[0].expired():
                    self._advance_locked()
                # Only earlier, unclaimed turns can need a wakeup. A running
                # worker always releases itself, including after its deadline.
                wake_at = ticket.deadline
                for prior in self._queue:
                    if prior is ticket:
                        break
                    if (
                        prior.phase is not _Phase.RUNNING
                        and now < prior.deadline < wake_at
                    ):
                        wake_at = prior.deadline
            if wake_at < ticket.deadline:
                timer = loop.call_later(wake_at - time.monotonic(), check_deadlines)

        check_deadlines()
        try:
            await ticket
        finally:
            if timer is not None:
                timer.cancel()

    async def _admit(
        self, call: Call, request: BaseModel, deadline: float
    ) -> _CallResult:
        ticket = _Ticket(self, deadline)
        with self._state_lock:
            if self._closed:
                raise ServiceUnavailable("closed")
            # A stopped loop may never process its timeout or executor callback.
            if self._queue and self._queue[0].expired():
                self._advance_locked()
            queued = bool(self._queue)
            self._queue.append(ticket)
        try:
            if queued:
                await self._wait_turn(ticket)
            return self._submit(call, request, ticket)
        except BaseException:
            self._abandon(ticket)
            raise

    async def __call__(self, request: BaseModel) -> BaseModel:
        deadline = time.monotonic() + self.timeout
        self.start()
        if self._closed:
            raise ServiceUnavailable("closed")
        if not self._ready.done():
            try:
                async with asyncio.timeout(deadline - time.monotonic()):
                    await self._wait_ready()
            except TimeoutError:
                raise ServiceUnavailable("loading") from None
            if time.monotonic() >= deadline:
                raise ServiceUnavailable("loading")
        with self._state_lock:
            call = self._call
            closed = self._closed
        if closed:
            raise ServiceUnavailable("closed")
        if call is None:
            raise ServiceUnavailable("load_failed")
        try:
            async with asyncio.timeout(deadline - time.monotonic()):
                result = await self._admit(call, request, deadline)
                return await result
        except (TimeoutError, _Expired):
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

    def _submit(
        self,
        call: Call,
        request: BaseModel,
        ticket: _Ticket,
    ) -> _CallResult:
        """Commit dispatch before a worker can claim the FIFO head."""
        result = _CallResult(ticket)

        def run() -> BaseModel:
            # A stale job may still be dequeued after cancellation or even
            # after submit() raised. It must neither call nor release anything.
            with self._state_lock:
                if ticket.phase is not _Phase.SUBMITTED or self._queue[0] is not ticket:
                    raise _Expired
                if self._closed:
                    self._retire_locked(ticket, _Phase.ABANDONED)
                    raise ServiceUnavailable("closed")
                if ticket.expired():
                    self._retire_locked(ticket, _Phase.ABANDONED)
                    raise _Expired
                if not self._call_lock.acquire(blocking=False):
                    raise RuntimeError("Backend already in use")
                ticket.phase = _Phase.RUNNING
            try:
                current_deadline.set(ticket.deadline)
                return call(request)
            finally:
                try:
                    self._release()
                finally:
                    with self._state_lock:
                        self._retire_locked(ticket, _Phase.COMPLETED)

        def finished(worker: asyncio.Future[BaseModel]) -> None:
            # An executor can fail during initialization without ever calling
            # run(). For a completed or already withdrawn ticket this is a no-op.
            self._abandon(ticket)
            if worker.cancelled():
                result.cancel()
                return
            error = worker.exception()  # consume failures even after caller timeout
            if result.cancelled():
                return
            if error is not None:
                result.set_exception(error)
            else:
                result.set_result(worker.result())

        loop = asyncio.get_running_loop()
        # A thread pool can enqueue before raising on thread startup. Until
        # submission succeeds the ticket is QUEUED and cannot be claimed.
        with self._state_lock:
            if self._closed:
                raise ServiceUnavailable("closed")
            if ticket.phase is not _Phase.QUEUED or ticket.expired():
                raise _Expired
            worker = loop.run_in_executor(None, contextvars.copy_context().run, run)
            ticket.phase = _Phase.SUBMITTED
        worker.add_done_callback(finished)
        return result


def _run_cleanup(name: str, cleanup: Callable[[], None]) -> None:
    try:
        cleanup()
    except Exception as error:  # noqa: BLE001 -- shutdown must continue
        logger.error(
            "backend=%s category=cleanup_failed error_type=%s",
            name,
            type(error).__name__,
        )


# Device and retrieval settings ------------------------------------------------------

_DEVICE_PATTERN = re.compile(r"cpu|cuda(:\d+)?")


def normalize_device(device: str | None) -> str | None:
    """``auto`` (or nothing) becomes ``None``: each loader then picks CUDA if available.

    The RAG loaders only understand ``None``, ``cpu`` or ``cuda[:N]``; passing
    ``auto`` through would make the retrieval backend fail to load.
    """
    if device is None:
        return None
    value = device.strip().lower()
    if value == "auto":
        return None
    if not _DEVICE_PATTERN.fullmatch(value):
        raise ValueError("device must be auto, cpu, cuda or cuda:N")
    return value


def configured_retrieval_parameters(
    rag: Mapping[str, Any],
) -> tools.RetrievalParameters:
    """The server's retrieval defaults from the ``rag`` section of the config.

    Validated by the shared contract (no silent int/float conversion), so a
    bad config fails at startup; raises KeyError or ValidationError.
    """
    return tools.RetrievalParameters.model_validate(
        {
            "dense_top_k": rag["dense_top_k"],
            "rerank_top_k": rag["rerank_top_k"],
            "evidence_top_k": rag["evidence_cases"],
            "reranker_threshold": rag["rerank_retry_threshold"],
        }
    )


def retrieval_input_resolver(configured: tools.RetrievalParameters) -> InputResolver:
    """Fill the retrieval parameters the caller did not set with the configured values.

    Runs on the raw arguments before validation, so the cross-field check
    ``dense >= rerank >= evidence`` sees the values that will be used: with the
    configured 20/10/5, ``{"dense_top_k": 12}`` is valid (12/10/5) and
    ``{"rerank_top_k": 25}`` is rejected (20/25/5). Explicit values always win,
    and every backend (local or remote) receives the complete parameters.
    """
    defaults = configured.model_dump()

    def resolve(arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        explicit = arguments.get("parameters", {})
        if not isinstance(explicit, Mapping):
            return arguments  # not an object: validation rejects it
        return {**arguments, "parameters": {**defaults, **explicit}}

    return resolve


# Local services -----------------------------------------------------------------


def local_classifier_loader(
    checkpoint_dir: str | Path,
    *,
    device: str | None = None,
    config_path: str | Path | None = None,
) -> Loader:
    """CLF-03 calibrated checkpoint; fails to load if it is not calibrated.

    ``config_path`` is the server's ``--config`` (CLF-03 reads ``max_length``
    from it only for checkpoints that do not record it).
    """
    resolved_device = normalize_device(device)

    def load() -> tuple[Call, None]:
        from asshole_ai_detector.classifier.predict import load_classifier_service

        options: dict[str, Any] = {
            "device": resolved_device,
            "require_calibrated": True,
        }
        if config_path is not None:
            options["config_path"] = Path(config_path)
        service = load_classifier_service(Path(checkpoint_dir), **options)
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

    Requests reach the service with complete parameters (resolved by
    ``retrieval_input_resolver`` before validation).
    """
    resolved_device = normalize_device(device)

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
                    RerankerConfig.from_mapping(rag), device=resolved_device
                ),
                embedder=load_qwen3_embedder(embedding_config, device=resolved_device),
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


class _DeadlineHandler(urllib.request.HTTPSHandler, urllib.request.HTTPHandler):
    """One request's deadline, including incremental headers and body reads."""

    def __init__(self, deadline: float):
        super().__init__()
        self.deadline = deadline
        self.timer: threading.Timer | None = None

    def do_open(self, http_class, req, **kwargs):
        # Keep urllib's proxy and TLS setup. Capture the connected socket before
        # getresponse() transfers its ownership to the response stream.
        handler = self

        class Connection(http_class):
            def connect(self):
                super().connect()
                handler.arm(self.sock)

        return super().do_open(Connection, req, **kwargs)

    def arm(self, sock: socket.socket) -> None:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        sock.settimeout(remaining)

        def interrupt() -> None:
            with suppress(OSError):  # The response may already have closed.
                sock.shutdown(socket.SHUT_RDWR)

        self.timer = threading.Timer(remaining, interrupt)
        self.timer.daemon = True
        self.timer.start()


# Generous for five evidence cases; a larger answer is treated as a backend error.
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


class ResponseTooLarge(Exception):
    """The remote answer exceeded ``MAX_RESPONSE_BYTES``."""


def _post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> bytes:
    deadline = time.monotonic() + timeout
    if (tool_deadline := current_deadline.get()) is not None:
        deadline = min(deadline, tool_deadline)
    handler = _DeadlineHandler(deadline)
    opener = urllib.request.build_opener(_NoRedirect, handler)
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    try:
        with opener.open(request, timeout=remaining) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except (OSError, http.client.HTTPException) as error:
        if time.monotonic() >= deadline:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
            raise TimeoutError from None
        raise
    finally:
        if handler.timer is not None:
            handler.timer.cancel()
    # Shutdown may also surface as EOF rather than a socket exception.
    if time.monotonic() >= deadline:
        raise TimeoutError
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ResponseTooLarge
    return raw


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
    The token comes from the environment only and is never logged. A remote
    that does not answer before the call's deadline is reported as a timeout.
    """
    url = f"{check_remote_url(base_url)}/tools/{tool_name}"
    token = os.environ.get(token_env, "").strip()
    if not token:
        raise ValueError(
            f"Set {token_env} for the remote inference service (never commit it)"
        )
    if any(ord(char) < 33 or ord(char) > 126 for char in token):
        # The value is never echoed; HTTP headers need printable ASCII.
        raise ValueError(f"{token_env} contains spaces or non-printable characters")

    def call(request: BaseModel) -> BaseModel:
        # Include serialization in the tool's remaining budget.
        body = json.dumps(request.model_dump(mode="json")).encode("utf-8")
        deadline = current_deadline.get()
        socket_timeout = (
            timeout if deadline is None else min(timeout, deadline - time.monotonic())
        )
        if socket_timeout <= 0:
            raise ServiceTimeout
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "X-Request-ID": current_request_id.get(),
        }
        try:
            raw = post(url, body, headers, socket_timeout)
        except TimeoutError:
            # socket.timeout is TimeoutError: a slow remote is a timeout, not "unreachable".
            raise ServiceTimeout from None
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
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise ServiceTimeout from None
            raise ServiceUnavailable("remote_unreachable") from None
        except OSError:
            # Includes a dropped connection (RemoteDisconnected is a ConnectionError).
            raise ServiceUnavailable("remote_unreachable") from None
        except (http.client.HTTPException, ResponseTooLarge) as error:
            # Broken or oversized answer from a reachable service.
            logger.error(
                "backend=%s request_id=%s category=remote_bad_response error_type=%s",
                tool_name,
                current_request_id.get(),
                type(error).__name__,
            )
            raise BackendError from None
        try:
            return output_model.model_validate(json.loads(raw.decode("utf-8")))
        except ValueError:
            raise BackendError from None

    def load() -> tuple[Call, None]:
        return call, None

    return load
