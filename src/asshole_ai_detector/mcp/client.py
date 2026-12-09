"""Reproducible subprocess smoke test using the official MCP SDK."""

import argparse
import asyncio
import json
import sys

from mcp import Client, StdioServerParameters

from .contracts import PRODUCTION_TOOLS
from .demo import DEMO_TOOL, DemoEchoOutput


class SmokeTestError(RuntimeError):
    """The server did not meet the MCP-01 smoke-test expectations."""


def server_parameters(*, demo: bool = False) -> StdioServerParameters:
    """Use the same installed interpreter; no shell, uv nesting or credentials."""
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "asshole_ai_detector.mcp.server", *(["--demo"] if demo else [])],
    )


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
