"""UI-03 classifier and retrieval adapter. The caller supplies the MCP session."""

import asyncio
import math
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import BaseModel, ValidationError

from asshole_ai_detector.rag.retrieval import RetrievalConfig
from asshole_ai_detector.schemas.tools import (
    ClassifyVerdictOutput,
    RetrieveSimilarCasesOutput,
)
from asshole_ai_detector.ui.baseline_backend import (
    CONFIG_PATH,
    BaselineUIError,
    validate_scenario,
)


class MCPClient(Protocol):
    async def classify_verdict(self, scenario: str, /) -> ClassifyVerdictOutput: ...

    async def retrieve_similar_cases(
        self, scenario: str, /
    ) -> RetrieveSimilarCasesOutput: ...


type ClientFactory = Callable[[], AbstractAsyncContextManager[MCPClient]]


class MCPUnavailable(BaselineUIError):
    """MCP mode is not configured in this runtime. The message is safe to show."""


class MCPAnalysisError(StrEnum):
    """Only these fixed messages may cross the client boundary."""

    STARTUP = "Could not start the analysis service. Check the MCP configuration."
    UNAVAILABLE = "This service is unavailable. Check its configuration or retry."
    TIMEOUT = "The request timed out. Please retry."
    INVALID_OUTPUT = "The service returned an invalid result. Please retry."
    FAILED = "The tool could not complete the request. Please retry."
    CLEANUP = "The analysis session did not close cleanly."


@dataclass(frozen=True)
class MCPAnalysisResult:
    """Each tool has exactly one outcome. Neither depends on the other's success."""

    classifier: ClassifyVerdictOutput | MCPAnalysisError
    retrieval: RetrieveSimilarCasesOutput | MCPAnalysisError
    session_error: MCPAnalysisError | None = None


def _expired(deadline: asyncio.Timeout) -> bool:
    # The client may suppress cancellation or return before the timer callback runs.
    when = deadline.when()
    return deadline.expired() or (
        when is not None and asyncio.get_running_loop().time() >= when
    )


async def _call[T: BaseModel](
    tool: Callable[[str], Awaitable[T]],
    story: str,
    model: type[T],
    timeout: float,
) -> T | MCPAnalysisError:
    try:
        async with asyncio.timeout(timeout) as deadline:
            output = await tool(story)
        if _expired(deadline):
            return MCPAnalysisError.TIMEOUT
    except TimeoutError:
        return MCPAnalysisError.TIMEOUT
    except ValidationError:
        return MCPAnalysisError.INVALID_OUTPUT
    except Exception as error:  # noqa: BLE001 -- isolate untrusted client failures
        # Never pass through provider messages, payloads, or unknown error codes.
        try:
            code = getattr(error, "code", None)
        except Exception:  # noqa: BLE001 -- client exception properties can also fail
            code = None
        if type(code) is not str:
            code = None
        if code in ("timeout", "client_timeout"):
            return MCPAnalysisError.TIMEOUT
        if code in ("service_unavailable", "connection_error") or isinstance(
            error, ConnectionError
        ):
            return MCPAnalysisError.UNAVAILABLE
        if code == "invalid_output":
            return MCPAnalysisError.INVALID_OUTPUT
        return MCPAnalysisError.FAILED

    if not isinstance(output, model):
        return MCPAnalysisError.INVALID_OUTPUT
    try:
        # Revalidate nested and mutated models without logging serialization warnings.
        return model.model_validate(output.model_dump(warnings="error"))
    except (ValueError, TypeError):
        return MCPAnalysisError.INVALID_OUTPUT


class MCPAnalysisBackend:
    """Open one client per submission and call each tool once, sequentially."""

    def __init__(
        self,
        client_factory: ClientFactory,
        *,
        connect_timeout: float = 30,
        tool_timeout: float = 120,
        cleanup_timeout: float = 10,
    ) -> None:
        for limit in (connect_timeout, tool_timeout, cleanup_timeout):
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError("Timeouts must be finite and positive.")
        self._client_factory = client_factory
        self._connect_timeout = connect_timeout
        self._tool_timeout = tool_timeout
        self._cleanup_timeout = cleanup_timeout

    def analyze(self, scenario: str) -> MCPAnalysisResult:
        """Synchronous entry point for the Streamlit submission handler."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "An event loop is running. Use await analyze_async(scenario)."
            )
        return asyncio.run(self.analyze_async(scenario))

    async def analyze_async(self, scenario: str) -> MCPAnalysisResult:
        """Reject invalid scenarios before opening a session. Propagate cancellation."""
        story = validate_scenario(scenario)
        result: MCPAnalysisResult | None = None
        task = asyncio.current_task()
        assert task is not None
        initial_cancellations = task.cancelling()

        def check_cancellation() -> None:
            # Each timeout removes its own cancellation on exit. Any new request
            # still pending belongs to the caller, even if the client suppressed it.
            if task.cancelling() > initial_cancellations:
                raise asyncio.CancelledError

        connection = asyncio.timeout(self._connect_timeout)
        cleanup = asyncio.timeout(None)
        failure: MCPAnalysisError | None = None
        try:
            # Register exit in this task before inspecting a possibly late entry.
            async with cleanup, AsyncExitStack() as session:
                try:
                    async with connection:
                        client = await session.enter_async_context(
                            self._client_factory()
                        )
                    check_cancellation()
                    if _expired(connection):
                        result = MCPAnalysisResult(
                            MCPAnalysisError.TIMEOUT, MCPAnalysisError.TIMEOUT
                        )
                    else:
                        classifier = await _call(
                            client.classify_verdict,
                            story,
                            ClassifyVerdictOutput,
                            self._tool_timeout,
                        )
                        check_cancellation()
                        retrieval = await _call(
                            client.retrieve_similar_cases,
                            story,
                            RetrieveSimilarCasesOutput,
                            self._tool_timeout,
                        )
                        check_cancellation()
                        result = MCPAnalysisResult(classifier, retrieval)
                finally:
                    cleanup.reschedule(
                        asyncio.get_running_loop().time() + self._cleanup_timeout
                    )
        except TimeoutError:
            failure = MCPAnalysisError.TIMEOUT
        except Exception:  # noqa: BLE001 -- redact SDK and nested transport errors
            failure = MCPAnalysisError.STARTUP

        # A failing __aexit__ may have replaced the original cancellation.
        check_cancellation()
        if _expired(cleanup) or (result is None and _expired(connection)):
            failure = MCPAnalysisError.TIMEOUT
        if failure is not None:
            if result is not None:
                return MCPAnalysisResult(
                    result.classifier, result.retrieval, MCPAnalysisError.CLEANUP
                )
            return MCPAnalysisResult(failure, failure)
        # A session manager could suppress a transport exception during exit.
        return result or MCPAnalysisResult(
            MCPAnalysisError.FAILED, MCPAnalysisError.FAILED
        )


def weak_evidence_threshold(config_path: Path = CONFIG_PATH) -> float:
    """Read the configured retrieval threshold, never a default.

    ``RetrievalConfig.from_yaml`` fills a missing key with its own default, so the
    key is required here and only the range check is reused.
    """
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        threshold = config["rag"]["rerank_retry_threshold"]
        return RetrievalConfig(rerank_retry_threshold=threshold).rerank_retry_threshold
    except (
        OSError,
        KeyError,
        OverflowError,  # an integer too large for a float
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        raise MCPUnavailable(
            "The retrieval threshold is missing or invalid in the configuration, "
            "so low relevance scores cannot be flagged as weak evidence."
        ) from error


def build_local_mcp_backend() -> MCPAnalysisBackend:
    """Build the backend for the local MCP server. Tests replace this factory.

    The live client arrives with MCP-02 (PR #69). Until then MCP mode reports
    that it is unavailable and never substitutes synthetic results.
    """
    raise MCPUnavailable(
        "The MCP analysis tools are not available in this version of the app. "
        "Mock mode is still available."
    )
