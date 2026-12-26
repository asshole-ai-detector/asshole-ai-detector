"""Local stdio MCP server. Run with python -m asshole_ai_detector.mcp.server.

MCP-02: ``classify_verdict`` and ``retrieve_similar_cases`` can be bound to local
or remote backends with command-line options; the other four tools stay
unavailable until Week 11. No option binds an index-ingestion tool.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid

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

from .backends import (
    BlockingBackend,
    current_request_id,
    local_classifier_loader,
    local_retrieval_loader,
    remote_loader,
)
from .contracts import LIVE_TOOLS, PRODUCTION_BY_NAME, PRODUCTION_TOOLS
from .demo import DEMO_TOOL, echo
from .services import (
    UNAVAILABLE_MESSAGES,
    BackendError,
    ServiceRegistry,
    ServiceTimeout,
    ServiceUnavailable,
)

logger = logging.getLogger(__name__)


def tool_error(
    code: str, message: str, request_id: str | None = None
) -> CallToolResult:
    """Errors live only in MCP error content, never in the success schema."""
    error = {"code": code, "message": message}
    if request_id is not None:
        error["request_id"] = request_id
    return CallToolResult(
        is_error=True,
        content=[TextContent(type="text", text=json.dumps(error))],
    )


def _description(contract, available: bool) -> str:
    if available:
        return contract.purpose + " Implementation bound."
    if contract.name in LIVE_TOOLS:
        return contract.purpose + (
            " Unavailable: no backend configured (see the server options in docs/mcp)."
        )
    return (
        contract.purpose
        + " Unavailable: planned for Week 11; no implementation is bound."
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
                    description=_description(
                        contract, registry.available(contract.name)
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
        request_id = uuid.uuid4().hex
        token = current_request_id.set(request_id)
        started = time.perf_counter()
        status = "ok"
        try:
            try:
                request = contract.input_model.model_validate(
                    {} if params.arguments is None else params.arguments
                )
            except ValidationError:
                # Do not expose Pydantic's input_value, custom messages or locations:
                # even an unexpected field name could contain user/private data.
                status = "invalid_input"
                return tool_error(
                    status,
                    "Arguments do not satisfy the tool input contract.",
                    request_id,
                )
            try:
                response = await registry.invoke(contract.name, request)
                data = response.model_dump(mode="json")
                return CallToolResult(
                    # The request ID travels in _meta, outside the success schema.
                    meta={"request_id": request_id},
                    content=[TextContent(type="text", text=json.dumps(data))],
                    structured_content=data,
                )
            except ServiceUnavailable as error:
                status = "service_unavailable"
                return tool_error(
                    status, UNAVAILABLE_MESSAGES[error.reason], request_id
                )
            except ServiceTimeout:
                status = "timeout"
                return tool_error(
                    status, "The backend did not answer in time.", request_id
                )
            except BackendError:
                status = "backend_error"
                return tool_error(
                    status, "The backend failed to process the request.", request_id
                )
            except Exception:  # noqa: BLE001 -- sanitize failures at the public boundary
                # Log only controlled metadata. Cancellation/BaseException propagates.
                status = "internal_error"
                return tool_error(status, "Tool execution failed.", request_id)
        finally:
            current_request_id.reset(token)
            # Metadata only: never arguments, scenario text or exception messages.
            logger.log(
                logging.INFO if status == "ok" else logging.WARNING,
                "tool=%s request_id=%s status=%s latency_ms=%.1f",
                contract.name,
                request_id,
                status,
                (time.perf_counter() - started) * 1000,
            )

    return Server(
        "asshole-ai-detector",
        version="0.2.0",
        instructions=(
            "MCP-02: classify_verdict and retrieve_similar_cases are available when a "
            "backend is configured; the other four tools are unavailable until Week 11."
        ),
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


def build_backends(args: argparse.Namespace) -> dict[str, BlockingBackend]:
    """Backends from the command line; only the two live tools can be bound."""
    backends: dict[str, BlockingBackend] = {}
    if args.classifier_checkpoint and args.classifier_remote:
        raise ValueError(
            "Choose a local checkpoint or a remote URL for classify_verdict"
        )
    if args.prepared_dir and args.retrieval_remote:
        raise ValueError(
            "Choose a local index or a remote URL for retrieve_similar_cases"
        )
    if bool(args.prepared_dir) != bool(args.index_root):
        raise ValueError("--prepared-dir and --index-root are needed together")
    if args.semantic_audit and not args.prepared_dir:
        raise ValueError("--semantic-audit applies to a local index")
    if args.classifier_checkpoint:
        loader = local_classifier_loader(args.classifier_checkpoint, device=args.device)
    elif args.classifier_remote:
        loader = remote_loader(
            args.classifier_remote,
            "classify_verdict",
            PRODUCTION_BY_NAME["classify_verdict"].output_model,
            token_env=args.remote_token_env,
            timeout=args.tool_timeout,
        )
    else:
        loader = None
    if loader is not None:
        backends["classify_verdict"] = BlockingBackend(
            "classify_verdict", loader, timeout=args.tool_timeout
        )
    if args.prepared_dir:
        loader = local_retrieval_loader(
            args.prepared_dir,
            args.index_root,
            semantic_audit=args.semantic_audit,
            config_path=args.config,
            device=args.device,
        )
    elif args.retrieval_remote:
        loader = remote_loader(
            args.retrieval_remote,
            "retrieve_similar_cases",
            PRODUCTION_BY_NAME["retrieve_similar_cases"].output_model,
            token_env=args.remote_token_env,
            timeout=args.tool_timeout,
        )
    else:
        loader = None
    if loader is not None:
        backends["retrieve_similar_cases"] = BlockingBackend(
            "retrieve_similar_cases", loader, timeout=args.tool_timeout
        )
    return backends


def registry_for(backends: dict[str, BlockingBackend]) -> ServiceRegistry:
    registry = ServiceRegistry()
    for name, backend in backends.items():
        if name not in LIVE_TOOLS:
            raise ValueError(f"{name} cannot be bound in MCP-02")
        registry.bind(PRODUCTION_BY_NAME[name], backend)
    return registry


async def serve(*, demo: bool = False, services: ServiceRegistry | None = None) -> None:
    server = create_server(demo=demo, services=services)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo", action="store_true", help="Enable the synthetic demo_echo tool"
    )
    live = parser.add_argument_group("classify_verdict backend (CLF-03)")
    live.add_argument(
        "--classifier-checkpoint", help="Calibrated checkpoint folder (best/)"
    )
    live.add_argument(
        "--classifier-remote", help="HTTPS base URL of a remote inference service"
    )
    retrieval = parser.add_argument_group("retrieve_similar_cases backend (RAG-06)")
    retrieval.add_argument(
        "--prepared-dir", help="DATA-05 export the index was built from"
    )
    retrieval.add_argument(
        "--index-root", help="RAG-02 index root, e.g. artifacts/rag-02"
    )
    retrieval.add_argument("--semantic-audit", help="RAG-04 audit of a guarded index")
    retrieval.add_argument(
        "--retrieval-remote", help="HTTPS base URL of a remote service"
    )
    parser.add_argument(
        "--config", help="Configuration YAML (default configs/default.yaml)"
    )
    parser.add_argument(
        "--device", help="cuda, cpu or auto (default: cuda if available)"
    )
    parser.add_argument(
        "--remote-token-env",
        default="MCP_REMOTE_TOKEN",
        help="Environment variable with the remote bearer token",
    )
    parser.add_argument(
        "--tool-timeout", type=float, default=120.0, help="Seconds per tool call"
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="INFO adds per-call request IDs and latency (never scenario text)",
    )
    args = parser.parse_args(argv)
    if args.tool_timeout <= 0:
        parser.error("--tool-timeout must be positive")
    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=args.log_level, stream=sys.stderr)
    try:
        backends = build_backends(args)
        services = registry_for(backends)
    except ValueError as error:
        # Configuration messages contain option names only, never secrets.
        print(f"MCP server configuration error: {error}", file=sys.stderr)
        return 2
    for backend in backends.values():
        backend.start()  # load models in the background; discovery works meanwhile
    try:
        asyncio.run(serve(demo=args.demo, services=services))
    except KeyboardInterrupt:
        return 0
    except Exception:  # noqa: BLE001 -- sanitize failures at the public boundary
        print(
            "MCP server failed to start or serve; check installation and stdio transport.",
            file=sys.stderr,
        )
        return 1
    finally:
        for backend in backends.values():
            backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
