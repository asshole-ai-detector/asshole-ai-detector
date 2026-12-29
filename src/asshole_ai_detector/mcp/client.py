"""MCP stdio clients: the MCP-01 smoke test and typed helpers for the live tools.

``LiveToolsClient`` (MCP-02) discovers the tools and calls ``classify_verdict``
and ``retrieve_similar_cases`` with client-side input validation, per-call
timeouts and structured ``ToolCallError`` failures.
"""

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Mapping, Sequence
from types import TracebackType
from typing import Any, Self

from mcp import Client, StdioServerParameters
from mcp.shared.exceptions import MCPError
from mcp.types import REQUEST_TIMEOUT
from pydantic import BaseModel, ValidationError

from asshole_ai_detector.schemas.tools import (
    ClassifyVerdictInput,
    ClassifyVerdictOutput,
    RetrieveSimilarCasesInput,
    RetrieveSimilarCasesOutput,
)

from .contracts import PRODUCTION_TOOLS
from .demo import DEMO_TOOL, DemoEchoOutput


class SmokeTestError(RuntimeError):
    """The server did not meet the MCP-01 smoke-test expectations."""


DEFAULT_FORWARDED_ENV = ("MCP_REMOTE_TOKEN",)


def server_parameters(
    *,
    demo: bool = False,
    server_args: Sequence[str] = (),
    forward_env: Sequence[str] = DEFAULT_FORWARDED_ENV,
) -> StdioServerParameters:
    """Use the same installed interpreter; no shell or uv nesting.

    ``server_args`` passes backend options, e.g.
    ``["--classifier-checkpoint", "artifacts/classifier/.../best"]``. The SDK
    starts the server with a minimal environment; the variables named in
    ``forward_env`` (by default the remote token) are added when they are set,
    so a server with a remote backend can authenticate. Use the same name as
    the server's ``--remote-token-env``. Values are never logged.
    """
    env = {name: os.environ[name] for name in forward_env if os.environ.get(name)}
    return StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "asshole_ai_detector.mcp.server",
            *(["--demo"] if demo else []),
            *server_args,
        ],
        env=env or None,
    )


class ToolCallError(RuntimeError):
    """A tool call failed; ``code`` is the server's error category.

    Server categories: invalid_input, service_unavailable, timeout,
    backend_error, internal_error. Client-side: client_timeout, protocol_error,
    connection_error, invalid_output.
    """

    def __init__(self, code: str, message: str, request_id: str | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.request_id = request_id


class LiveToolsClient:
    """Typed helpers for ``classify_verdict`` and ``retrieve_similar_cases`` over stdio.

    Use as ``async with LiveToolsClient(server_parameters(server_args=[...])) as tools:``.
    Inputs are validated before sending and outputs are validated against the
    shared contracts, so callers only ever get contract models or a
    ``ToolCallError``.
    """

    def __init__(
        self,
        parameters: StdioServerParameters,
        *,
        timeout: float = 120.0,
        connect_timeout: float = 30.0,
    ) -> None:
        if timeout <= 0 or connect_timeout <= 0:
            raise ValueError("Timeouts must be positive")
        self.timeout = timeout
        self._client = Client(
            parameters, mode="legacy", read_timeout_seconds=connect_timeout
        )

    async def __aenter__(self) -> Self:
        try:
            await self._client.__aenter__()
        except Exception:  # noqa: BLE001 -- e.g. the server exited on a configuration error
            raise ToolCallError(
                "connection_error", "Could not start or initialize the MCP server."
            ) from None
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._client.__aexit__(exc_type, exc, traceback)

    async def available_tools(self) -> dict[str, bool]:
        """Every discovered tool and whether the server advertises it as bound."""
        tools = (await self._client.list_tools()).tools
        return {
            tool.name: (tool.description or "").endswith("Implementation bound.")
            for tool in tools
        }

    async def classify_verdict(
        self, neutralized_scenario: str
    ) -> ClassifyVerdictOutput:
        request = self._validated(
            ClassifyVerdictInput, {"neutralized_scenario": neutralized_scenario}
        )
        return await self._call("classify_verdict", request, ClassifyVerdictOutput)

    async def retrieve_similar_cases(
        self, request: RetrieveSimilarCasesInput | Mapping[str, Any] | str
    ) -> RetrieveSimilarCasesOutput:
        if isinstance(request, str):
            request = {"neutralized_scenario": request}
        elif isinstance(request, RetrieveSimilarCasesInput):
            # Only the fields the caller set: unset parameters must take the
            # server's configured values, not the schema defaults.
            request = request.model_dump(exclude_unset=True)
        validated = self._validated(RetrieveSimilarCasesInput, request)
        return await self._call(
            "retrieve_similar_cases", validated, RetrieveSimilarCasesOutput
        )

    @staticmethod
    def _validated[M: BaseModel](model: type[M], data: Mapping[str, Any]) -> M:
        try:
            return model.model_validate(data)
        except ValidationError:
            # Like the server, never echo the input back in the error.
            raise ToolCallError(
                "invalid_input", "Arguments do not satisfy the tool input contract."
            ) from None

    async def _call[M: BaseModel](
        self, name: str, request: BaseModel, output_model: type[M]
    ) -> M:
        try:
            result = await self._client.call_tool(
                name,
                request.model_dump(mode="json", exclude_unset=True),
                read_timeout_seconds=self.timeout,
            )
        except MCPError as error:
            if error.code == REQUEST_TIMEOUT:
                raise ToolCallError(
                    "client_timeout", "No response within the timeout."
                ) from None
            raise ToolCallError("protocol_error", "The MCP request failed.") from None
        except Exception:  # noqa: BLE001 -- e.g. the server process exited
            raise ToolCallError(
                "connection_error", "The MCP server connection failed."
            ) from None
        if result.is_error:
            try:
                payload = json.loads(result.content[0].text)
                code, message = str(payload["code"]), str(payload["message"])
                request_id = payload.get("request_id")
            except (IndexError, AttributeError, KeyError, TypeError, ValueError):
                raise ToolCallError(
                    "protocol_error", "Unreadable tool error."
                ) from None
            raise ToolCallError(
                code, message, None if request_id is None else str(request_id)
            )
        try:
            return output_model.model_validate(result.structured_content)
        except ValidationError:
            raise ToolCallError(
                "invalid_output", "The server returned an invalid tool result."
            ) from None


async def smoke_test(
    parameters: StdioServerParameters | None = None, *, timeout: float = 10.0
) -> dict[str, object]:
    """Initialize, discover, invoke and close; SDK owns child process cleanup.

    Exceptions propagate to library callers. The CLI reports a sanitized failure
    and exits nonzero. No startup sleeps or retries hide failed sessions.
    """
    async with Client(
        parameters if parameters is not None else server_parameters(demo=True),
        mode="legacy",
        read_timeout_seconds=timeout,
    ) as client:
        if client.server_info.name != "asshole-ai-detector":
            raise SmokeTestError("Unexpected server identity")
        discovered = (await client.list_tools()).tools
        by_name = {tool.name: tool for tool in discovered}
        expected = (*PRODUCTION_TOOLS, DEMO_TOOL)
        if len(discovered) != len(expected) or set(by_name) != {
            t.name for t in expected
        }:
            raise SmokeTestError("Unexpected tool discovery")
        for contract in expected:
            tool = by_name[contract.name]
            if (
                not tool.description
                or tool.input_schema
                != contract.input_model.model_json_schema(mode="validation")
                or tool.output_schema
                != contract.output_model.model_json_schema(mode="serialization")
            ):
                raise SmokeTestError("Tool metadata or schema mismatch")
        result = await client.call_tool(
            "demo_echo", {"message": "MCP-01 synthetic smoke"}
        )
        if result.is_error:
            raise SmokeTestError("Demo invocation failed")
        demo = DemoEchoOutput.model_validate(result.structured_content)
        if demo != DemoEchoOutput(message="MCP-01 synthetic smoke", character_count=22):
            raise SmokeTestError("Unexpected demo result")
        unavailable = await client.call_tool(
            "classify_verdict", {"neutralized_scenario": "Synthetic transport check."}
        )
        if (
            not unavailable.is_error
            or unavailable.structured_content is not None
            or json.loads(unavailable.content[0].text).get("code")
            != "service_unavailable"
        ):
            raise SmokeTestError("Expected an explicit unavailable production tool")
    return {
        "status": "PASS",
        "production_tools": sorted(tool.name for tool in PRODUCTION_TOOLS),
        "demo": demo.model_dump(),
        "unavailable": "service_unavailable",
        "session_closed": True,
    }


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        report = asyncio.run(smoke_test())
    except KeyboardInterrupt:
        return 130
    except Exception:  # noqa: BLE001 -- sanitize failures at the public boundary
        print(
            "MCP smoke test failed; check dependencies, server startup and protocol responses.",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
