"""Local stdio MCP server. Run with python -m asshole_ai_detector.mcp.server."""

import argparse
import asyncio
import json
import logging
import sys

from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError
from mcp.types import (
    INVALID_PARAMS,
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
    TextContent,
    Tool,
)
from pydantic import ValidationError

from .contracts import PRODUCTION_TOOLS
from .demo import DEMO_TOOL, echo
from .services import ServiceRegistry, ServiceUnavailable

logger = logging.getLogger(__name__)


def tool_error(code: str, message: str) -> CallToolResult:
    """Errors live only in MCP error content, never in the success schema."""
    return CallToolResult(
        is_error=True,
        content=[
            TextContent(
                type="text", text=json.dumps({"code": code, "message": message})
            )
        ],
    )


def create_server(
    *, demo: bool = False, services: ServiceRegistry | None = None
) -> Server:
    """Construct an isolated server without opening streams or loading services."""
    registry = services.copy() if services is not None else ServiceRegistry()
    contracts = {tool.name: tool for tool in PRODUCTION_TOOLS}
    if demo:
        contracts[DEMO_TOOL.name] = DEMO_TOOL
        registry.bind(DEMO_TOOL, echo)

    async def list_tools(
        ctx: ServerRequestContext, params: PaginatedRequestParams | None
    ) -> ListToolsResult:
        return ListToolsResult(
            tools=[
                Tool(
                    name=contract.name,
                    description=contract.purpose
                    + (
                        " Implementation bound."
                        if registry.available(contract.name)
                        else " Unavailable in MCP-01: no service implementation is bound."
                    ),
                    input_schema=contract.input_model.model_json_schema(
                        mode="validation"
                    ),
                    output_schema=contract.output_model.model_json_schema(
                        mode="serialization"
                    ),
                )
                for contract in contracts.values()
            ]
        )

    async def call_tool(
        ctx: ServerRequestContext, params: CallToolRequestParams
    ) -> CallToolResult:
        contract = contracts.get(params.name)
        if contract is None:
            raise MCPError(INVALID_PARAMS, "Unknown tool")
        try:
            request = contract.input_model.model_validate(
                {} if params.arguments is None else params.arguments
            )
        except ValidationError:
            # Do not expose Pydantic's input_value, custom messages or locations:
            # even an unexpected field name could contain user/private data.
            return tool_error(
                "invalid_input", "Arguments do not satisfy the tool input contract."
            )
        try:
            response = await registry.invoke(contract.name, request)
            data = response.model_dump(mode="json")
            return CallToolResult(
                content=[TextContent(type="text", text=json.dumps(data))],
                structured_content=data,
            )
        except ServiceUnavailable:
            return tool_error(
                "service_unavailable", "No available implementation for this tool."
            )
        except Exception:  # noqa: BLE001 -- sanitize failures at the public boundary
            # Log only controlled metadata. Cancellation/BaseException propagates.
            logger.error(
                "Tool execution failed: tool=%s category=internal_error", contract.name
            )
            return tool_error("internal_error", "Tool execution failed.")

    return Server(
        "asshole-ai-detector",
        version="0.1.0",
        instructions="MCP-01 foundation. Production services are unavailable by default.",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def serve(*, demo: bool = False) -> None:
    server = create_server(demo=demo)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo", action="store_true", help="Enable the synthetic demo_echo tool"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
    try:
        asyncio.run(serve(demo=args.demo))
    except KeyboardInterrupt:
        return 0
    except Exception:  # noqa: BLE001 -- sanitize failures at the public boundary
        print(
            "MCP server failed to start or serve; check installation and stdio transport.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
