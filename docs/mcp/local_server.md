# MCP-01: local server and typed tool interfaces

This implements the Week 9 foundation in [Issue #43](https://github.com/asshole-ai-detector/asshole-ai-detector/issues/43), following [Milestone 2 §§4.3–4.4 and 6](../asshole-ai-detector-milestone-2.md), [ARCH-01](https://github.com/asshole-ai-detector/asshole-ai-detector/issues/3), and [ARCH-02](../architecture/technical-specifications.md). It provides working discovery, validation and a synthetic smoke operation. **None of the six production services is connected.** Existing classifier/retrieval code elsewhere does not make these MCP tools operational.

## Setup and execution

From the repository root, with the project's Python 3.12 and `uv`:

```bash
# Runtime only: core dependencies plus the optional MCP group.
uv sync --locked --no-dev --group mcp

# Exactly six discoverable production tools, all explicitly unavailable.
uv run --locked --no-dev --group mcp python -m asshole_ai_detector.mcp.server

# Optional seventh tool, demo_echo, for synthetic transport checks only.
uv run --locked --no-dev --group mcp python -m asshole_ai_detector.mcp.server --demo
```

The server waits for MCP messages on stdin; silence is normal. Stop a manually launched server with Ctrl-C or stdin EOF. Do not type ordinary prose into the protocol stream.

The smoke client launches its own server with `--demo`; no separately running server is needed:

```bash
uv run --locked --no-dev --group mcp python -m asshole_ai_detector.mcp.client
```

Successful stdout is one JSON report (key order may vary):

```json
{"demo": {"character_count": 22, "kind": "synthetic_demo", "message": "MCP-01 synthetic smoke"}, "production_tools": ["assess_verdict_uncertainty", "check_sycophancy_and_bias", "classify_verdict", "generate_counter_perspective", "neutralize_narrative", "retrieve_similar_cases"], "session_closed": true, "status": "PASS", "unavailable": "service_unavailable"}
```

`demo_echo` accepts `DemoEchoInput(message: str)`, strips surrounding whitespace, requires 1–200 characters, and rejects extra fields. `DemoEchoOutput` contains the literal `kind="synthetic_demo"`, normalized `message`, and its Unicode character count. It does not interpret the message or produce any assessment. The demo flag never replaces a production handler with fake behavior.

### Dependency decision

The official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) is in the `mcp` dependency group, consistent with the existing `rag`, `classifier`, `llm` and `ui` groups. Core schema/data consumers need not install the transport. The `dev` group includes `mcp`, so ordinary `uv run pytest` runs these tests without skipping them. The lockfile pins MCP 2.3.0; the declared range stays within stable SDK v2. The SDK supports Python 3.11+, compatible with this project's >=3.12 requirement. No CLI extra, agent framework, model runtime or model weights are added. HTTP-related packages are SDK transitive dependencies; this implementation opens no HTTP listener.

Dependencies and `uv.lock` were updated with `uv`, not by editing generated package records. After intentional dependency changes, use `uv lock` and rerun the MCP tests.

## Architecture and contracts

```text
future UI / workflow controller
    -> SDK MCP client
        -> local child process (stdin/stdout JSON-RPC)
            -> server.py: discovery, protocol and error translation
                -> shared Pydantic input validation
                -> services.py: explicitly bound typed async service
                -> shared Pydantic output validation
```

- `contracts.py` maps names directly to shared models; it contains no MCP SDK or service imports.
- `services.py` provides explicit typed async bindings. Its default registry is empty. The server snapshots bindings at construction. Future adapters own their resources and must be bound explicitly; configuration never silently loads a model or selects a fake implementation.
- `server.py` uses the SDK's documented [low-level Server](https://py.sdk.modelcontextprotocol.io/advanced/low-level-server/) API to advertise exact Pydantic schemas without an extra nested argument wrapper. The SDK owns the protocol, serialization and transport.
- `demo.py` implements the isolated opt-in echo.
- `client.py` verifies identity, names, descriptions, complete input/output schemas, demo results and unavailable behavior. It is a smoke client, not the agent/controller.

All models below come from `src/asshole_ai_detector/schemas/tools.py`. Inputs are top-level tool arguments, e.g. `{"neutralized_scenario": "Synthetic text"}`, not `{"input": {...}}`.

| Tool | Purpose | Input model | Output model | Current availability |
|---|---|---|---|---|
| `classify_verdict` | Calibrated five-class classifier | `ClassifyVerdictInput` | `ClassifyVerdictOutput` | Unavailable |
| `neutralize_narrative` | Reduce loaded language, preserve facts | `NeutralizeNarrativeInput` | `NeutralizeNarrativeOutput` | Unavailable |
| `retrieve_similar_cases` | Retrieve/rerank precedents and statistics | `RetrieveSimilarCasesInput` | `RetrieveSimilarCasesOutput` | Unavailable |
| `generate_counter_perspective` | Grounded perspectives and preliminary explanation | `GenerateCounterPerspectiveInput` | `GenerateCounterPerspectiveOutput` | Unavailable |
| `check_sycophancy_and_bias` | Role swap, grounding and agreement checks | `CheckSycophancyAndBiasInput` | `CheckSycophancyAndBiasOutput` | Unavailable |
| `assess_verdict_uncertainty` | Uncertainty tier and clarification metadata | `AssessVerdictUncertaintyInput` | `AssessVerdictUncertaintyOutput` | Unavailable |

Every unavailable tool first validates its input, then returns `service_unavailable`. This includes the deterministic uncertainty tool: its rules and thresholds have not been implemented here.

### Validation and structured outputs

Discovery publishes `inputSchema` from `model_json_schema(mode="validation")` and `outputSchema` from `model_json_schema(mode="serialization")`. Pydantic performs runtime validation: required fields, types, enum/literal values, numeric limits, nested models, whitespace normalization, forbidden extra fields and cross-field checks. Existing coercions (such as a numeric string for an integer field) remain supported; no stricter or weaker replacement contract is introduced.

JSON Schema cannot express every custom validator, such as entropy consistency or retrieval top-k ordering. Therefore `model_validate` runs before service execution and on service output. Existing model instances are dumped and revalidated, including mutated or `model_construct` instances. Successful output uses the exact contract in MCP `structuredContent`, with equivalent JSON text content for compatible clients. Errors never occupy `structuredContent` or masquerade as an empty successful retrieval/assessment.

## Process and transport lifecycle

1. `server_parameters()` selects the client's `sys.executable` and `-m asshole_ai_detector.mcp.server`; it uses no shell. The SDK passes its minimal allow-listed environment; no credentials or dotenv file are required.
2. Entering the SDK `Client` context starts the process, opens pipes, and initializes the session. The smoke client explicitly uses the supported `mode="legacy"` to exercise the initialization handshake (the newer SDK protocol mode uses discovery without that handshake). The server also supports the SDK's default negotiated mode.
3. `tools/list` advertises the six contracts and, only with `--demo`, the seventh synthetic tool. `tools/call` sends arguments, which the server validates and dispatches.
4. Requests, including initialization, have a 10-second read timeout in the smoke client. Library callers may supply a different `timeout`. There are no automatic retries or timing sleeps. Service-specific timeouts/retries belong to later integrations.
5. Leaving the context closes the session and stdin, waits for the child, then terminates/kills it if necessary using the SDK's bounded, cancellation-shielded cleanup. Success is reported only after context exit. Tests observe actual child process exit on normal completion, exceptions, initialization timeout, cancellation and forced termination.

The server reserves stdout exclusively for SDK protocol messages. Diagnostics go to stderr. Imports and construction do not start a server, initialize remote clients, load models or access data. Future services must also keep stdout clean.

## Errors and troubleshooting

Tool execution failures return MCP `isError=true`, no `structuredContent`, and a single text block containing JSON:

```json
{"code": "service_unavailable", "message": "No available implementation for this tool."}
```

| Category | Representation | Meaning / action |
|---|---|---|
| `invalid_input` | Tool error | Compare arguments with the advertised input schema; cross-field validators also apply. |
| `service_unavailable` | Tool error | No implementation is bound, or a bound adapter explicitly raises `ServiceUnavailable`. Expected for all six tools in MCP-01. |
| `internal_error` | Tool error | Unexpected service exception, wrong output model or invalid output; investigate the adapter. No fake fallback. |
| Unknown tool | JSON-RPC `-32602` (`INVALID_PARAMS`) | Rediscover tools; `demo_echo` requires `--demo`. |
| Malformed invocation envelope | SDK JSON-RPC error | E.g. `arguments` is a list/string instead of an object; rejected before the tool handler. |
| Startup / initialization / transport failure | SDK exception, possibly nested in `ExceptionGroup` | Library callers receive the failure. The smoke CLI prints a sanitized message to stderr and exits 1. |

Tool errors intentionally omit raw inputs, arbitrary field names, environment values and exception text. Internal service logs contain only the known tool name and a controlled category. Cancellation propagates for cleanup. CLI interruptions exit cleanly (client exit 130; server exit 0); other server runtime failures exit 1.

- **Missing `mcp` module or wrong API:** run the locked setup command with the `mcp` group. A manually selected system interpreter may not be the project interpreter.
- **Server appears stuck:** a standalone stdio server waits for a client. Run the smoke client to perform the session.
- **Protocol parse errors:** remove stdout prints from service adapters; use stderr logging. Do not merge stderr into stdout.
- **Discovery lacks `demo_echo`:** normal server mode intentionally lists only six tools. The smoke client enables its own demo process.
- **Timeout or early process exit:** verify the module startup command and interpreter, inspect stderr, and run the focused tests. Do not compensate with arbitrary sleeps.
- **Unavailable classifier/retrieval:** expected; Week 10 integration is separate work. There is no model download or private-data prerequisite for MCP-01.

## Local versus Colab boundary

**Local stdio connects processes on the same machine. It does not directly connect a local computer to a remote Google Colab runtime.** Remote model serving would need a separate, validated adapter, potentially authenticated HTTPS, plus feasibility checks for network access, authentication, session lifetime and resource limits. No remote endpoint or Colab serving is implemented or assumed here.

MCP-02 / Week 10 will connect actual classifier and retrieval services. Week 11 covers the remaining services and controlled agent workflow. Model downloads, inference, threshold tuning, final assessments and UI/controller integration remain outside MCP-01.

## Verification

```bash
uv sync --locked
uv run pytest tests/unit/test_mcp_contracts.py tests/integration/test_mcp_stdio.py
uv run pytest
uv run ruff check .
uv run ruff format --check src/asshole_ai_detector/mcp tests/unit/test_mcp_contracts.py tests/integration/test_mcp_stdio.py
git diff --check
```

Tests use the official SDK's in-memory protocol and real stdio subprocesses. Synthetic service implementations exist only inside tests and cannot be selected by the production CLI. They cover all six identities and schemas, valid/unavailable calls, missing/extra/invalid/nested inputs, numeric and cross-field constraints, malformed envelopes, unknown names, invalid service outputs, sanitized exceptions, startup failures, initialization timeout, cancellation and shutdown. Tests require no network, models, GPU, private dataset, HTTP server or credentials.
